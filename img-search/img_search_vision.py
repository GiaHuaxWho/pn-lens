"""Phần thị giác của img-search.py: tách nền túi và chấm % giống hình. Không gọi mạng.

img-search.py gọi file này bằng venv có onnxruntime + rembg (tools\\rembg-venv-may2, chạy GPU DirectML).
Vào: 1 object JSON trên stdin. Ra: 1 dòng JSON trên stdout.
  {"op": "clean", "image": "...", "out": "...", "cut": true}
  {"op": "score", "query": "<ảnh sạch>", "items": [{"id": "0", "files": ["a.jpg", ...]}]}
  {"op": "attributes", "query": "<ảnh sạch>", "text_npz": "<cache vector câu mô tả>"}

Model: isnet-general-use (tách nền), DINOv2-small (nhận đúng mẫu túi) và CLIP ViT-B/32 mà fidx đang dùng.
DINOv2 nằm ở ~/.cache/vpc-models/dinov2-small/model.onnx (88 MB, Apache-2.0). Máy mới thì tải lại file onnx/model.onnx của
huggingface.co/onnx-community/dinov2-small, sha256 f22797eabf810a75e41de68d378541ebea372122b25c4ce3ef25ff618250c20a.
Thiếu file này tool vẫn chạy bằng công thức cũ (CLIP + dáng + màu) và trả "dino": false.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HOME = Path(os.environ.get("USERPROFILE") or Path.home())
os.environ.setdefault("REMBG_HOME", str(HOME / ".rembg"))
os.environ.setdefault("U2NET_HOME", str(HOME / ".rembg"))
SEG_MODEL = "isnet-general-use"
CLIP_DIR = HOME / ".cache" / "fidx" / "models" / "models--Qdrant--clip-ViT-B-32-vision" / "snapshots"
CANVAS = 800
PAD = 0.07

DINO_FILE = HOME / ".cache" / "vpc-models" / "dinov2-small" / "model.onnx"
DINO_SIZE = 336  # bội số của 14; 336 tách mẫu tốt hơn 224, vẫn chỉ ~0,05 giây mỗi ảnh

# Trọng số điểm thô. Đo 19/12/2026 trên 37 ảnh truy vấn, 13 mẫu túi, ~230 ảnh lẫn lộn: khả năng xếp đúng mẫu trên túi khác mẫu
# (AUC) của nhóm Polène Cyme tăng từ 0,80 (công thức cũ) lên 0,97. CLIP giữ lại vì giúp các mẫu khác.
W_CLS, W_PATCH, W_CLIP, W_SHAPE, W_COLOR = 0.35, 0.4, 0.15, 0.05, 0.05
LOC_TOP = 0.05  # nới thêm phía trên để giữ quai; đã thử 0,3 thì dính nền, điểm kém hơn
LOC_MAX = 24    # dò lại khung điểm thấp, ~1 giây mỗi khung: mọi ứng viên trùng tên mẫu (tối đa 24)...
LOC_OTHER = 8   # ...và thêm tối đa 8 ứng viên khác
# Công thức dự phòng khi chưa có DINOv2: CLIP, dáng, màu.
OLD_CLIP, OLD_SHAPE, OLD_COLOR = 0.5, 0.35, 0.15
# Vector CLIP trung bình (đo 19/12/2026): "cut" từ 60 ảnh kho hàng tồn đã tách nền, "frame" từ 172 khung video túi.
# Trừ đi thì điểm mới phân biệt từng mẫu; không trừ thì tote đen nào cũng ra 0,85-0,93.
CLIP_MEAN = Path(__file__).resolve().parents[1] / "data" / "img-search-clip-mean.npz"
DINO_MEAN = Path(__file__).resolve().parents[1] / "data" / "img-search-dino-mean.npz"  # cùng 60 ảnh kho: "cls", "patch"


def np_():
    import numpy as np
    return np


# ------------------------------------------------------------ tách nền

_seg = None


def seg_session():
    global _seg
    if _seg is None:
        from rembg import new_session
        _seg = new_session(SEG_MODEL)
    return _seg


def seg_mask(im):
    """Mặt nạ 0..1 của vật thể chính: bỏ vệt mờ, giữ khối lớn nhất và các khối dính gần nó."""
    np = np_()
    from rembg import remove
    from scipy import ndimage
    a = np.asarray(remove(im, session=seg_session(), only_mask=True).convert("L"), dtype=np.float32) / 255
    a[a < 0.25] = 0
    lab, n = ndimage.label(a > 0.5)
    if not n:
        return a * 0
    sizes = ndimage.sum(np.ones_like(a), lab, range(1, n + 1))
    main = int(np.argmax(sizes)) + 1
    # Nới khối chính 2% để giữ quai mảnh và tua bị đứt nét, bỏ vật khác ở xa.
    near = ndimage.binary_dilation(lab == main, iterations=max(2, int(0.02 * max(a.shape))))
    keep = {main} | {i for i in range(1, n + 1) if (near & (lab == i)).any()}
    core = ndimage.binary_dilation(np.isin(lab, list(keep)), iterations=2)
    return a * core


def bbox_of(mask):
    np = np_()
    ys, xs = np.where(mask > 0.5)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def place_on_white(im, mask, box):
    """Cắt sát túi, đặt giữa nền trắng vuông CANVAS px, chừa lề PAD."""
    from PIL import Image
    np = np_()
    white = Image.new("RGB", im.size, "white")
    white.paste(im, mask=Image.fromarray((mask * 255).astype(np.uint8)))
    crop = white.crop(box)
    inner = int(CANVAS * (1 - 2 * PAD))
    k = inner / max(crop.size)
    crop = crop.resize((max(1, round(crop.width * k)), max(1, round(crop.height * k))), Image.LANCZOS)
    out = Image.new("RGB", (CANVAS, CANVAS), "white")
    out.paste(crop, ((CANVAS - crop.width) // 2, (CANVAS - crop.height) // 2))
    return out


def open_rgb(path, limit=1600):
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max(im.size) > limit:
        im.thumbnail((limit, limit))
    return im


def border_white(im) -> bool:
    """Ảnh đã sẵn nền trắng: viền ngoài 3% gần như trắng hết."""
    np = np_()
    a = np.asarray(im, dtype=np.int16)
    h, w = a.shape[:2]
    b = max(2, int(0.03 * min(h, w)))
    edge = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    return float((edge.min(axis=1) > 235).mean()) > 0.95


def op_clean(req):
    np = np_()
    im = open_rgb(req["image"])
    info = {"ok": True, "white_background": border_white(im)}
    if req.get("cut", True):
        mask = seg_mask(im)
        box = bbox_of(mask)
        cover = float((mask > 0.5).mean())
        if box is None or cover < 0.02:
            return {"ok": False, "reason": "Không tách được túi khỏi nền, dùng ảnh gốc.", "coverage": round(cover, 3)}
        info["coverage"] = round(cover, 3)
        info["method"] = "isnet"
    else:
        mask = np.ones((im.height, im.width), dtype=np.float32)
        box = (0, 0, im.width, im.height)
        info["method"] = "none"
    out = place_on_white(im, mask, box)
    Path(req["out"]).parent.mkdir(parents=True, exist_ok=True)
    out.save(req["out"], quality=94)
    info.update(box=list(box), out=req["out"], size=[CANVAS, CANVAS])
    return info


# ------------------------------------------------------------ CLIP

_clip = None
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def clip_session():
    global _clip
    if _clip is None:
        import onnxruntime as ort
        files = sorted(CLIP_DIR.glob("*/model.onnx"))
        if not files:
            raise RuntimeError("Chưa có model CLIP của fidx trong ~/.cache/fidx. Chạy fidx.cmd search một lần rồi thử lại.")
        want = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        _clip = ort.InferenceSession(str(files[-1]), providers=want)
    return _clip


def embed(images):
    """Vector CLIP chuẩn hóa. Ảnh được đệm trắng thành vuông để không bị cắt mất quai hoặc đáy túi."""
    np = np_()
    from PIL import Image
    s = clip_session()
    name = s.get_inputs()[0].name
    out = []
    for i in range(0, len(images), 16):
        batch = []
        for im in images[i:i + 16]:
            side = max(im.size)
            sq = Image.new("RGB", (side, side), "white")
            sq.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
            x = np.asarray(sq.resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255
            batch.append(((x - MEAN) / STD).transpose(2, 0, 1))
        v = s.run(None, {name: np.stack(batch).astype(np.float32)})[0]
        out.append(v.reshape(len(batch), -1))
    v = np.concatenate(out)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)


# ------------------------------------------------------------ DINOv2

_dino = None


def dino_session():
    """Phiên DINOv2, hoặc None nếu máy chưa có model."""
    global _dino
    if _dino is None and DINO_FILE.exists() and DINO_MEAN.exists():
        import onnxruntime as ort
        want = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        _dino = ort.InferenceSession(str(DINO_FILE), providers=want)
    return _dino


def unit(a):
    np = np_()
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


def dino_features(images):
    """Mỗi ảnh túi trên nền trắng vuông -> (vector tổng thể, vector các mảng 14px nằm trên túi), đã trừ trung bình kho."""
    np = np_()
    from PIL import Image
    s = dino_session()
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    mu = np.load(DINO_MEAN)
    g = DINO_SIZE // 14
    out = []
    for i in range(0, len(images), 8):
        chunk = images[i:i + 8]
        x = np.stack([((np.asarray(im.resize((DINO_SIZE, DINO_SIZE), Image.BICUBIC), dtype=np.float32) / 255 - mean) / std).transpose(2, 0, 1)
                      for im in chunk]).astype(np.float32)
        for im, h in zip(chunk, s.run(None, {"pixel_values": x})[0]):
            on = np.asarray(im.resize((g, g), Image.BOX)).min(axis=2).ravel() < 235
            out.append((unit(h[0] - mu["cls"]), unit(h[1:] - mu["patch"])[on]))
    return out


def dino_sim(qs, b):
    """So một túi với ảnh mẫu (qs gồm ảnh mẫu và bản lật trái phải). Trả (tổng thể, từng mảng).
    Từng mảng: mỗi mảng của túi này tìm mảng giống nhất ở túi kia, lấy trung bình cả hai chiều."""
    cls = max(float(q[0] @ b[0]) for q in qs)
    patch = 0.0
    for q in qs:
        if len(q[1]) < 3 or len(b[1]) < 3:
            continue
        m = q[1] @ b[1].T
        patch = max(patch, float((m.max(axis=1).mean() + m.max(axis=0).mean()) / 2))
    return cls, patch


def locate_bag(im, q_patches):
    """Dò vùng giống túi mẫu trong khung có người cầm hoặc đeo túi: mảng nào của khung giống các mảng của túi mẫu thì giữ,
    lấy cụm lớn nhất. Trả khung cắt (x0, y0, x1, y1), nới rộng phía trên để giữ quai, hoặc None."""
    np = np_()
    from PIL import Image
    from scipy import ndimage
    if len(q_patches) < 3:
        return None
    k = 448 / max(im.size)
    gw, gh = (max(1, round(side * k / 14)) for side in im.size)
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    x = ((np.asarray(im.resize((gw * 14, gh * 14), Image.BICUBIC), dtype=np.float32) / 255 - mean) / std).transpose(2, 0, 1)
    h = dino_session().run(None, {"pixel_values": x[None].astype(np.float32)})[0][0, 1:]
    sim = unit(h - np.load(DINO_MEAN)["patch"]) @ q_patches.T
    heat = ndimage.gaussian_filter(np.sort(sim, axis=1)[:, -3:].mean(axis=1).reshape(gh, gw), 0.7)
    lab, n = ndimage.label(heat > max(0.35, heat.max() * 0.7))
    if not n:
        return None
    ys, xs = np.where(lab == 1 + int(np.argmax(ndimage.sum(heat, lab, range(1, n + 1)))))
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    side = 1 + 0.08 * (x1 - x0)
    cw, ch = im.width / gw, im.height / gh
    box = (max(0, round((x0 - side) * cw)), max(0, round((y0 - 1 - LOC_TOP * (y1 - y0)) * ch)),
           min(im.width, round((x1 + side) * cw)), min(im.height, round((y1 + side) * ch)))
    return box if box[2] - box[0] > 40 and box[3] - box[1] > 40 else None


# ------------------------------------------------------------ dáng và màu

def silhouette(mask, box):
    """Bóng túi đưa về khung 64x64 giữ tỉ lệ, để so IoU."""
    np = np_()
    from PIL import Image
    x0, y0, x1, y1 = box
    m = Image.fromarray(((mask[y0:y1, x0:x1] > 0.5) * 255).astype(np.uint8))
    k = 64 / max(m.size)
    m = m.resize((max(1, round(m.width * k)), max(1, round(m.height * k))))
    out = Image.new("L", (64, 64), 0)
    out.paste(m, ((64 - m.width) // 2, 64 - m.height))
    return np.asarray(out) > 127


def iou(a, b) -> float:
    np = np_()
    best = 0.0
    for c in (b, b[:, ::-1]):  # túi chụp lật trái phải vẫn là một dáng
        u = np.logical_or(a, c).sum()
        best = max(best, float(np.logical_and(a, c).sum() / u) if u else 0.0)
    return best


def lab_median(im, mask):
    np = np_()
    from PIL import ImageCms as C
    t = C.buildTransformFromOpenProfiles(C.createProfile("sRGB"), C.createProfile("LAB"), "RGB", "LAB")
    a = np.asarray(C.applyTransform(im, t)).astype(np.float32)
    a[..., 1:] = ((a[..., 1:] + 128) % 256) - 128
    a[..., 0] *= 100 / 255
    px = a[mask > 0.7]
    return np.median(px, axis=0) if len(px) else None


def color_sim(a, b) -> float:
    np = np_()
    if a is None or b is None:
        return 0.0
    d = np.abs(a - b)
    # Độ sáng dao động theo ánh đèn nên tính nhẹ hơn sắc màu.
    return float(max(0.0, 1 - (0.6 * d[0] + 1.3 * float(np.hypot(d[1], d[2]))) / 60))


def trim_bars(im):
    """Cắt viền đen (video dọc đặt trong khung ngang) trước khi chấm."""
    np = np_()
    a = np.asarray(im.convert("L"))
    r, c = np.where(a.max(axis=1) >= 24)[0], np.where(a.max(axis=0) >= 24)[0]
    if len(r) > 40 and len(c) > 40:
        return im.crop((int(c[0]), int(r[0]), int(c[-1]) + 1, int(r[-1]) + 1))
    return im


def crops_of(im):
    """Vùng con để bắt chiếc túi khi trong khung còn có người hoặc bối cảnh: giữa và 4 góc."""
    w, h = im.size
    side = int(0.62 * max(w, h))
    cw, ch = min(side, w), min(side, h)
    boxes = [(int((w - cw) * fx), int((h - ch) * fy)) for fx, fy in ((.5, .5), (0, 0), (1, 0), (0, 1), (1, 1))]
    return [im.crop((x, y, x + cw, y + ch)) for x, y in dict.fromkeys(boxes)]


def centered(v, kind: str):
    np = np_()
    y = v - np.load(CLIP_MEAN)[kind]
    return y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-8)


def combine(clip: float, shape: float, color: float, cls: float | None = None, patch: float | None = None) -> float:
    if cls is None or patch is None:
        return OLD_CLIP * clip + OLD_SHAPE * shape + OLD_COLOR * color
    return W_CLS * cls + W_PATCH * patch + W_CLIP * clip + W_SHAPE * shape + W_COLOR * color


def to_percent(raw: float, dino: bool = True) -> int:
    """Đổi điểm thô sang % theo mốc đo bằng ảnh thật, nội suy tuyến tính."""
    pts = PCT_POINTS if dino else OLD_PCT_POINTS
    if raw <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if raw <= x1:
            return round(y0 + (y1 - y0) * (raw - x0) / (x1 - x0))
    return pts[-1][1]


# Mốc của công thức có DINOv2 (cùng bộ đo): túi khác mẫu ở giữa bảng 0,26, 95% dưới 0,44, 99% dưới 0,54, cao nhất 0,71;
# đúng mẫu khác góc chụp hoặc khác màu 0,43-0,66; cùng ảnh 1,0. Vùng 0,54-0,71 vẫn lẫn vài túi na ná,
# nên riêng hình chỉ tới "Khá giống"; mức cao nhất cần ảnh gần trùng hoặc trùng thêm tên mẫu.
PCT_POINTS = [(0.1, 0), (0.26, 15), (0.44, 42), (0.5, 52), (0.6, 70), (0.7, 80), (0.8, 90), (0.92, 98), (1.0, 100)]
OLD_PCT_POINTS = [(0.1, 0), (0.3, 25), (0.5, 50), (0.6, 70), (0.7, 79), (0.8, 90), (0.92, 98), (1.0, 100)]


def raw_of(fr: dict) -> float:
    return combine(fr["clip"], fr["shape"], fr["color"], fr.get("cls"), fr.get("patch"))


def op_score(req):
    np = np_()
    q = open_rgb(req["query"])
    qm = 1.0 - (np.asarray(q).min(axis=2) > 246).astype(np.float32)
    qbox = bbox_of(qm) or (0, 0, q.width, q.height)
    qs, qc, qe = silhouette(qm, qbox), lab_median(q, qm), embed([q])
    qv, qf = centered(qe, "cut")[0], centered(qe, "frame")[0]

    frames, errors = [], 0
    for it in req["items"]:
        for f in it["files"]:
            try:
                im = trim_bars(open_rgb(f, 480))
                if min(im.size) < 40:
                    continue
                frames.append({"id": it["id"], "file": f, "im": im})
            except Exception:
                errors += 1
    # Lượt 1: CLIP trên cả khung và các vùng con.
    tiles, owner = [], []
    for i, fr in enumerate(frames):
        for c in [fr["im"], *crops_of(fr["im"])]:
            tiles.append(c)
            owner.append(i)
    if tiles:
        sims = centered(embed(tiles), "frame") @ qf
        for i, s in zip(owner, sims):
            fr = frames[i]
            if s > fr.get("clip", -1):
                fr["clip"] = float(s)
    # Lượt 2: tách nền khung tốt nhất của từng ứng viên (tối đa deep khung) rồi so DINOv2, CLIP, dáng, màu trên túi đã tách.
    # Điểm lượt 1 chỉ để chọn khung, không cộng vào kết quả.
    # Ứng viên có tiêu đề trùng tên mẫu ("first") được xét trước, kẻo hết suất vì nhiều túi na ná.
    first = {it["id"] for it in req["items"] if it.get("first")}
    frames.sort(key=lambda f: (f["id"] not in first, -f.get("clip", 0)))
    deep = int(req.get("deep", 45))
    per: dict = {}
    for fr in frames:
        n = per.get(fr["id"], 0)
        if deep <= 0 or n >= 1:
            continue
        per[fr["id"]] = n + 1
        deep -= 1
        mask = seg_mask(fr["im"])
        box = bbox_of(mask)
        if box is None or (box[2] - box[0]) < 30 or (box[3] - box[1]) < 30:
            continue
        fr["clean"] = place_on_white(fr["im"], mask, box)
        fr["shape"] = iou(qs, silhouette(mask, box))
        fr["color"] = color_sim(qc, lab_median(fr["im"], mask))
    done = [f for f in frames if "clean" in f]
    if done:
        for fr, s in zip(done, centered(embed([f["clean"] for f in done]), "cut") @ qv):
            fr["clip"] = float(s)
    dino = dino_session() is not None
    if done and dino:
        from PIL import Image
        feats = dino_features([q, q.transpose(Image.FLIP_LEFT_RIGHT), *[f["clean"] for f in done]])
        for fr, b in zip(done, feats[2:]):
            fr["cls"], fr["patch"] = dino_sim(feats[:2], b)
        # Lượt 3: khung điểm thấp thường do tách nền giữ luôn người cầm túi. Dò vùng túi, cắt, tách nền lại, lấy điểm cao hơn.
        if req.get("locate", True):
            poor = [f for f in done if to_percent(raw_of(f)) < 50]
            named = [f for f in poor if f["id"] in first][:LOC_MAX]
            for fr in named + [f for f in poor if f["id"] not in first][:LOC_OTHER]:
                box = locate_bag(fr["im"], feats[0][1])
                if box is None:
                    continue
                cut = fr["im"].crop(box)
                mask = seg_mask(cut)
                inner = bbox_of(mask)
                if inner is None or (inner[2] - inner[0]) < 30 or (inner[3] - inner[1]) < 30:
                    continue
                clean = place_on_white(cut, mask, inner)
                new = {"clean": clean, "shape": iou(qs, silhouette(mask, inner)), "color": color_sim(qc, lab_median(cut, mask)),
                       "clip": float((centered(embed([clean]), "cut") @ qv)[0]), "located": True}
                new["cls"], new["patch"] = dino_sim(feats[:2], dino_features([clean])[0])
                if raw_of(new) > raw_of(fr):
                    fr.update(new)
    best: dict = {}
    for fr in frames:
        # Khung chưa tách nền (điểm lượt 1 thấp hoặc không tìm thấy vật thể): chỉ có điểm CLIP thô, coi như khác mẫu.
        raw = raw_of(fr) if "clean" in fr else 0.35 * max(0.0, fr.get("clip", 0))
        cur = best.get(fr["id"])
        if cur is None or raw > cur["raw"]:
            best[fr["id"]] = {"raw": round(raw, 4), "percent": to_percent(raw, dino), "clip": round(fr.get("clip", 0), 3),
                              "shape": round(fr.get("shape", 0), 3), "color": round(fr.get("color", 0), 3),
                              "dino": round((fr["cls"] + fr["patch"]) / 2, 3) if "cls" in fr else None,
                              "located": fr.get("located", False), "file": fr["file"]}
    return {"ok": True, "dino": dino, "scores": best, "frames": len(frames), "unreadable": errors}


def op_attributes(req):
    """So ảnh túi với các câu mô tả (vector tính sẵn bằng fidx) trong từng nhóm, trả câu khớp nhất."""
    np = np_()
    d = np.load(req["text_npz"], allow_pickle=False)
    im = open_rgb(req["query"])
    w, h = im.size
    # Vân da đọc trên mảng thân túi phóng gần, các đặc điểm khác đọc trên cả túi.
    whole, close = embed([im, im.crop((int(.32 * w), int(.45 * h), int(.68 * w), int(.81 * h)))])
    sims = d["vec"] @ whole
    near = d["vec"] @ close
    out: dict = {}
    for g, k, s, c in zip(d["group"].tolist(), d["key"].tolist(), sims.tolist(), near.tolist()):
        s = c if g == "texture" else s
        out.setdefault(g, {}).setdefault(k, []).append(s)
    res = {}
    for g, ks in out.items():
        keys = list(ks)
        v = np.array([float(np.mean(ks[k])) for k in keys]) * 100
        p = np.exp(v - v.max())
        p /= p.sum()
        o = np.argsort(-p)
        res[g] = [{"key": keys[i], "prob": round(float(p[i]), 2)} for i in o[:3]]
    return {"ok": True, "attributes": res}


def main() -> int:
    req = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    fn = {"clean": op_clean, "score": op_score, "attributes": op_attributes}[req["op"]]
    try:
        res = fn(req)
    except Exception as e:  # noqa: BLE001
        res = {"ok": False, "reason": f"{type(e).__name__}: {e}"}
    sys.stdout.buffer.write((json.dumps(res, ensure_ascii=False) + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
