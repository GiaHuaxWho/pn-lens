"""Tìm đúng mẫu túi (video + trang bán hàng) từ HÌNH ẢNH, v2: tách nền, chấm % giống hình, nhiều nguồn.

Chạy:
  python -X utf8 D:\\Work\\Gemini\\video-edit\\_shared\\tools\\img-search.py --product-code TX021
  python -X utf8 ...\\img-search.py --image "D:\\anh\\tui.jpg" --hint "tote da hạt đen, mềm, nhún hai bên" --json
  python -X utf8 ...\\img-search.py --product-code TX021 --download --max 2      (tải các video giống nhất)
  python -X utf8 ...\\img-search.py --from-cache <key> --download-url "<url>" --json
  python -X utf8 ...\\img-search.py --from-cache <key> --create-muse-task --json
  python -X utf8 ...\\img-search.py --login taobao|1688|rednote|douyin|lens       (mở Chrome để TỰ TAY đăng nhập / xác minh)
  python -X utf8 ...\\img-search.py --status                                      (xem phiên từng nguồn)

Các bước: tách nền túi -> quét ảnh (Lens, Taobao, 1688, Bing, Yandex) -> chấm % từng kết quả -> rút từ khóa và tên mẫu
từ các kết quả giống nhất -> tìm video (Douyin, RedNote, YouTube, Bing Video gồm TikTok) -> chấm %, tìm thêm 1 vòng theo tên mẫu.
Tool KHÔNG giải và không lách CAPTCHA. Nguồn bị chặn hoặc chưa đăng nhập được bỏ qua và báo rõ trạng thái.

Ảnh (gốc và bản tách nền) được tải lên Yandex để có URL công khai cho Bing/Lens/1688. --json in 1 object JSON trên stdout, log ra stderr.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import img_search_sites as sites  # noqa: E402
from queue_lock import file_lock  # noqa: E402
from img_search_sites import Blocked, is_captcha, log, page_blocked, settle  # noqa: E402

VE = Path(os.environ.get("VPC_VIDEO_EDIT_ROOT", r"D:\Work\Gemini\video-edit"))
HUB = Path(r"D:\Work\Gemini\vpc-knowledge-hub")
TOOLS = Path(__file__).resolve().parent
OUT_ROOT = VE / "source-goc" / "_img-search"
CACHE_DIR = OUT_ROOT / "_cache"
IMG_DIR = OUT_ROOT / "_images"
CLEAN_DIR = OUT_ROOT / "_clean"
THUMB_DIR = OUT_ROOT / "_thumbs"
XLSX = VE / "source-goc" / "hang-ton" / "kho-anh-video-san-pham-vpc.xlsx"
INBOX = VE / "muse-inbox"
QUEUE = VE / "queue.jsonl"
DONE_LIST = VE / "DANH_SACH_VIDEO_DA_LAM.md"
CHECK_DONE = HUB / ".claude" / "skills" / "vpc-video-editor" / "scripts" / "check-done.mjs"
LIST_DISMISSED = HUB / "scripts" / "list-dismissed-videos.mjs"
PROFILES = VE / "_shared" / "data"
IG_COOKIES = Path(r"D:\Work\Gemini\vpc-crawl-footage\batch-7\cookies.txt")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36"
CACHE_VERSION = 4
VISION = TOOLS / "img_search_vision.py"
ATTRS_NPZ = VE / "_shared" / "data" / "img-search-attrs.npz"
VISION_PY = [Path(r"D:\Work\Gemini\tools\rembg-venv-may2\Scripts\python.exe"), Path(r"D:\Work\Gemini\tools\rembg-venv\Scripts\python.exe")]
DYDL = Path(r"D:\Work\Gemini\Terrible Mouse\douyin-guest-dl\dydl.py")
REDNOTE_WORKER = HUB / "scripts" / "rednote-worker.mjs"
MAX_VIDEO_S = 240
# Mốc nhãn theo % giống hình. Dưới LOW thì ẩn khỏi danh sách chính.
HIGH, MID, LOW = 85, 70, 50
NAME_BONUS = 15  # chỉ dùng để xếp hạng khi tiêu đề trùng tên mẫu, không cộng vào % hiển thị

JSON_MODE = False


# ---------------------------------------------------------------- phân loại link

VIDEO_HOSTS = [
    ("tiktok", re.compile(r"(^|\.)tiktok\.com$")),
    ("youtube", re.compile(r"(^|\.)(youtube\.com|youtu\.be)$")),
    ("douyin", re.compile(r"(^|\.)(douyin\.com|iesdouyin\.com)$")),
    ("xiaohongshu", re.compile(r"(^|\.)(xiaohongshu\.com|rednote\.com|xhslink\.com)$")),
    ("bilibili", re.compile(r"(^|\.)(bilibili\.com|b23\.tv)$")),
    ("pinterest", re.compile(r"(^|\.)pinterest\.[a-z.]+$|(^|\.)pin\.it$")),
    ("instagram", re.compile(r"(^|\.)instagram\.com$")),
    ("facebook", re.compile(r"(^|\.)(facebook\.com|fb\.watch)$")),
]
SHOP_HOSTS = {
    "shopee": "Shopee", "lazada": "Lazada", "tiki.vn": "Tiki", "sendo.vn": "Sendo", "taobao": "Taobao",
    "tmall": "Tmall", "1688.com": "1688", "jd.com": "JD", "pinduoduo": "Pinduoduo", "yangkeduo": "Pinduoduo",
    "aliexpress": "AliExpress", "alibaba.com": "Alibaba", "amazon.": "Amazon", "etsy.com": "Etsy", "ebay.": "eBay",
    "shein.com": "Shein", "temu.com": "Temu", "ozon.": "Ozon", "wildberries": "Wildberries", "rakuten": "Rakuten",
    "creema.jp": "Creema", "zalora": "Zalora", "dhgate": "DHgate", "made-in-china": "Made-in-China",
    "imall.com": "iMall", "revolve.com": "Revolve", "modesens": "ModeSens", "farfetch": "Farfetch",
    "mercari": "Mercari", "poshmark": "Poshmark", "vinted": "Vinted", "dewu": "Dewu", "vip.com": "Vipshop",
}
SHOP_PATH = re.compile(r"/(product|products|item|items|listing|dp|offer|goods|p|shop)/|\.html?$|[?&](id|itemid|item_id)=", re.I)
NOISE_HOSTS = re.compile(r"(google\.|gstatic\.|bing\.com|microsoft\.com|yandex\.|ya\.ru|freepik|dreamstime|shutterstock|istockphoto|alamy|depositphotos|123rf|adobe\.com|llamagen|pngtree|vecteezy)", re.I)
PRICE_RE = re.compile(r"(?:(?:₫|đ|VND|VNĐ)\s?\d[\d.,]*|\d[\d.,]*\s?(?:₫|đ|VND|VNĐ|vnđ)|[¥￥]\s?\d[\d.,]*|\d[\d.,]*\s?元|(?:US\s?)?\$\s?\d[\d.,]*|\d[\d.,]*\s?(?:₽|руб))")


def host_of(url: str) -> str:
    try:
        return urllib.parse.urlsplit(url).hostname.lower().removeprefix("www.").removeprefix("m.")
    except Exception:
        return ""


def video_platform(url: str) -> str | None:
    h = host_of(url)
    for name, rx in VIDEO_HOSTS:
        if rx.search(h):
            p = urllib.parse.urlsplit(url).path
            if name == "youtube" and not re.search(r"/(watch|shorts|embed|live)\b|^/[\w-]{11}$", p) and "youtu.be" not in h:
                return None
            if name == "instagram" and not re.search(r"/(reel|reels|p|tv)/", p):
                return None
            if name == "facebook" and not re.search(r"/(reel|videos|watch)\b|fb\.watch", url):
                return None
            if name == "tiktok" and "/video/" not in p and "vm.tiktok" not in h and "vt.tiktok" not in h:
                return None
            if name == "pinterest" and "/pin/" not in p and "pin.it" not in h:
                return None
            return name
    return None


def marketplace(url: str) -> str | None:
    h = host_of(url)
    for key, name in SHOP_HOSTS.items():
        if key in h:
            return name
    return None


def clean_url(url: str) -> str:
    """Bỏ tham số theo dõi (utm_, spm, fbclid...) để so trùng và hiển thị gọn."""
    try:
        u = urllib.parse.urlsplit(url.strip())
        q = [(k, v) for k, v in urllib.parse.parse_qsl(u.query, keep_blank_values=True)
             if not re.match(r"^(utm_|spm|fbclid|gclid|igshid|si$|sh$|from|share|scm|ref)", k, re.I)]
        return urllib.parse.urlunsplit((u.scheme, u.netloc, u.path, urllib.parse.urlencode(q), ""))
    except ValueError:
        return url.strip()


def thumbs_of(r: dict) -> list[str]:
    return [t for t in [r.get("thumb") or "", *(r.get("thumbs") or [])] if t]


def classify(raw: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Tách link thô thành (video_links, product_info, other_pages), bỏ trùng theo URL."""
    videos, products, others, seen = [], [], [], set()
    for r in raw:
        url = clean_url(r.get("url") or "")
        if not url.startswith("http") or url in seen:
            continue
        seen.add(url)
        h = host_of(url)
        title = re.sub(r"\s+", " ", html.unescape(r.get("title") or "")).strip()
        if not h or NOISE_HOSTS.search(h):
            continue
        plat = video_platform(url)
        if plat:
            videos.append({"url": url, "platform": plat, "title": title, "source": r.get("source", ""),
                           "kind": "pin" if plat == "pinterest" else "video", "duration": r.get("duration"),
                           "thumbs": thumbs_of(r)})
            continue
        shop = marketplace(url)
        if shop or SHOP_PATH.search(urllib.parse.urlsplit(url).path + ("?" + urllib.parse.urlsplit(url).query)):
            price = PRICE_RE.search(f"{title} {r.get('snippet', '')}")
            products.append({"title": title, "url": url, "domain": h, "marketplace": shop or "Web bán hàng",
                             "price": price.group(0).strip() if price else "", "lang": guess_lang(title),
                             "source": r.get("source", ""), "thumbs": thumbs_of(r)})
            continue
        others.append({"title": title, "url": url, "domain": h, "source": r.get("source", "")})
    # Pin Pinterest xếp sau video thật.
    videos.sort(key=lambda v: v["kind"] == "pin")
    products.sort(key=lambda p: (p["marketplace"] == "Web bán hàng", p["source"] != "yandex"))
    return videos, products, others


def guess_lang(s: str) -> str:
    if re.search(r"[\u4e00-\u9fff]", s) and not re.search(r"[\u3040-\u30ff]", s):
        return "zh"
    if re.search(r"[\u3040-\u30ff]", s):
        return "ja"
    if re.search(r"[\u0400-\u04ff]", s):
        return "ru"
    if re.search(r"[àáâãèéêìíòóôõùúýăđĩũơư\u1ea0-\u1ef9]", s, re.I):
        return "vi"
    return "en"


# ---------------------------------------------------------------- từ khóa Trung / Anh / Việt

# (khóa, nhóm, [mẫu nhận diện trong tiêu đề mọi ngôn ngữ], en, zh, vi)
GLOSSARY = [
    ("tote", "type", r"\btote\b|托特|tote bag|túi tote|шоппер|トート", "tote bag", "托特包", "túi tote"),
    ("crossbody", "type", r"cross-?body|斜挎|đeo chéo|кросс-боди|через плечо|ショルダー", "crossbody bag", "斜挎包", "túi đeo chéo"),
    ("shoulder", "type", r"shoulder bag|单肩|túi đeo vai|на плечо", "shoulder bag", "单肩包", "túi đeo vai"),
    ("handbag", "type", r"handbag|hand bag|top.?handle|手提|túi xách tay|túi xách|ハンドバッグ|сумочк|сумка", "handbag", "手提包", "túi xách tay"),
    ("bucket", "type", r"bucket|水桶|túi bucket", "bucket bag", "水桶包", "túi bucket"),
    ("saddle", "type", r"saddle|马鞍", "saddle bag", "马鞍包", "túi yên ngựa"),
    ("baguette", "type", r"baguette|法棍|túi bánh mì", "baguette bag", "法棍包", "túi baguette"),
    ("hobo", "type", r"\bhobo\b|流浪包|月牙包|bán nguyệt", "hobo bag", "流浪包", "túi hobo"),
    ("pebbled", "texture", r"pebbled|grain(ed|y)?\b|lychee|litchi|荔枝纹|荔枝紋|荔枝皮|vân hạt|da hạt|\bhạt\b|зернист", "pebbled", "荔枝纹", "da hạt"),
    ("croc", "texture", r"croc|鳄鱼纹|vân cá sấu|крокодил", "crocodile embossed", "鳄鱼纹", "vân cá sấu"),
    ("woven", "texture", r"woven|intrecciato|编织|đan|плетен", "woven", "编织", "da đan"),
    ("suede", "texture", r"suede|麂皮|磨砂|da lộn|замш", "suede", "麂皮", "da lộn"),
    ("soft", "softness", r"\bsoft\b|slouchy|软皮|軟皮|柔软|mềm|мягк", "soft", "软皮", "mềm"),
    ("structured", "softness", r"structured|stiff|定型|硬挺|đứng form|cứng cáp", "structured", "定型", "đứng form"),
    ("pleated", "feature", r"pleat|gathered|ruched|褶皱|抓褶|nhún|xếp ly|складк", "pleated", "褶皱", "nhún"),
    ("drawstring", "feature", r"drawstring|抽绳|抽带|dây rút", "drawstring", "抽绳", "dây rút"),
    ("trapeze", "shape", r"trapez|梯形|hình thang|трапец", "trapeze bag", "梯形包", "túi hình thang"),
    ("boxy", "shape", r"\bbox(y)?\b|方包|hộp|квадрат|прямоугольн", "structured box bag", "方包", "túi hộp đứng form"),
    ("cowhide", "material", r"cowhide|cow leather|牛皮|da bò|кожа|телячья|本革|genuine leather|real leather|真皮|da thật", "genuine cowhide leather", "真皮牛皮", "da bò thật"),
    ("leather", "material", r"leather|皮|\bda\b|кож|レザー", "leather", "皮革", "da"),
    ("clasp", "feature", r"clasp|lock|buckle|锁扣|搭扣|khóa|khoá|замок|застежк|金具", "metal clasp", "金属锁扣", "khóa kim loại"),
    ("flap", "feature", r"\bflap\b|翻盖|nắp|клапан", "flap", "翻盖", "nắp gập"),
    ("vintage", "style", r"vintage|retro|复古|cổ điển|винтаж|ретро", "vintage", "复古", "cổ điển"),
    ("minimal", "style", r"minimal|simple|简约|tối giản|минимал", "minimalist", "简约", "tối giản"),
    ("handmade", "style", r"handmade|hand-?made|手工|thủ công|ручной работы|手作り", "handmade", "手工", "thủ công"),
    ("beige", "color", r"beige|cream|米色|kem|бежев|ベージュ", "beige", "米色", "màu kem"),
    ("grey", "color", r"\bgr[ae]y\b|灰色|xám|сер(ый|ая)|グレー", "grey", "灰色", "màu xám"),
    ("brown", "color", r"brown|camel|caramel|棕色|焦糖|nâu|коричнев|ブラウン", "brown", "棕色", "màu nâu"),
    ("black", "color", r"\bblack\b|黑色|màu đen|\bđen\b|черн|ブラック", "black", "黑色", "màu đen"),
    ("burgundy", "color", r"burgundy|wine red|酒红|đỏ đô|бордов", "burgundy", "酒红色", "màu đỏ đô"),
]


def attr_keys(attrs: dict | None) -> list[str]:
    """Đặc điểm CLIP đọc từ ảnh sạch, chỉ lấy khi đủ chắc. Kiểu túi và vân da CLIP đọc hay sai
    (đo trên TX021, TX043) nên chỉ lấy từ tiêu đề hoặc mô tả của người dùng."""
    need = {"color": 0.55, "softness": 0.7}
    out = []
    for g, lim in need.items():
        top = (attrs or {}).get(g) or []
        if top and top[0]["prob"] >= lim and top[0]["key"] in {x[0] for x in GLOSSARY}:
            out.append(top[0]["key"])
    return out


def build_keywords(titles: list, attrs: dict | None = None, hint: str = "", names: list[str] | None = None) -> dict:
    """Ghép từ khóa 3 ngôn ngữ. titles: chuỗi hoặc (chuỗi, trọng số theo % giống hình).
    Ưu tiên: mô tả của người dùng > đặc điểm đọc từ ảnh > thuật ngữ trong tiêu đề các kết quả giống hình.
    Màu chỉ lấy từ ảnh hoặc mô tả, không lấy từ tiêu đề trang khác (hay là biến thể màu)."""
    by = {g[0]: g for g in GLOSSARY}
    hits: Counter = Counter()
    # Ảnh cho thấy túi trơn thì không gán khóa/nắp lấy từ tiêu đề túi khác.
    detail_img = ((attrs or {}).get("detail") or [{"key": "", "prob": 0}])[0]
    plain = detail_img["key"] == "plain" and detail_img["prob"] >= 0.5
    for t in titles:
        text, w = t if isinstance(t, tuple) else (t, 1)
        for key, g, pat, *_ in GLOSSARY:
            if g != "color" and not (plain and key in ("clasp", "flap", "drawstring")) and re.search(pat, text, re.I):
                hits[key] += w
    seen_img = attr_keys(attrs)
    for k in seen_img:
        hits[k] += 1000
    for key, _g, pat, *_ in GLOSSARY:
        if hint and re.search(pat, hint, re.I):
            hits[key] += 100000

    def top(group: str, n: int = 1) -> list[tuple]:
        return [by[k] for k, _ in hits.most_common() if by[k][1] == group][:n]

    types = top("type", 2) or [by["handbag"]]
    material = top("material") or [by["leather"]]
    if material[0][0] == "leather" and hits.get("cowhide"):
        material = [by["cowhide"]]
    color, tex, soft, feat = top("color"), top("texture"), top("softness"), top("feature") or top("shape")
    mat = material[0]
    # Da hạt/mềm đã nói rõ chất liệu thì không lặp "da bò thật" để cụm từ khóa không quá dài.
    detail = [*color, *tex, *soft]
    out: dict = {"en": [], "zh": [], "vi": []}
    names = [n for n in (names or []) if n]
    for n in names[:2]:
        for lang in out:
            out[lang].append(" ".join([n, *(c[{"en": 3, "zh": 4, "vi": 5}[lang]] for c in color)]))
    for t in types:
        out["en"].append(" ".join([*(d[3] for d in detail), mat[3] if not tex else "leather", *(f[3] for f in feat), t[3]]))
        out["zh"].append("".join([*(d[4] for d in detail), *([] if soft or tex else [mat[4]]), *(f[4] for f in feat), t[4]]))
        # "da hạt" đã có chữ da
        vi_mat = [] if tex and tex[0][5].startswith("da ") else [mat[5]]
        out["vi"].append(" ".join([t[5], *vi_mat, *(d[5] for d in [*tex, *soft]), *(f[5] for f in feat), *(c[5] for c in color)]))
    t0 = types[0]
    out["en"].append(f"{mat[3]} {t0[3]} making")
    out["zh"].append(f"{mat[4]}{t0[4]} 制作")
    out["vi"].append(f"{t0[5]} {mat[5]} làm thủ công")
    for lang in ("en", "zh", "vi"):
        out[lang] = list(dict.fromkeys(re.sub(r"\s+", " ", w).strip() for w in out[lang]))[:6]
    i = min(2, len(names))
    out["detail_zh"], out["detail_en"] = out["zh"][i], out["en"][i]
    out["video_query"] = out["en"][0]
    out["model_names"] = names
    out["from_image"] = seen_img
    out["terms"] = [{"key": k, "count": min(c, 999), "en": by[k][3], "zh": by[k][4], "vi": by[k][5]} for k, c in hits.most_common(8)]
    return out


# Thương hiệu có mẫu hay bị nhái: thấy trong tiêu đề giống hình thì dùng làm tên mẫu để tìm đúng dáng.
BRANDS = ("polene", "hermes", "celine", "loewe", "bottega veneta", "the row", "chloe", "gucci", "prada", "coach", "michael kors",
          "longchamp", "tods", "marc jacobs", "tory burch", "mulberry", "strathberry", "demellier", "songmont", "cuyana",
          "louis vuitton", "dior", "fendi", "balenciaga", "jacquemus", "savette", "toteme", "khaite", "delvaux", "valextra",
          "miu miu", "ysl", "saint laurent", "givenchy", "mansur gavriel", "senreve", "charles keith", "pedro", "zara")
NAME_STOP = set("""bag bags handbag handbags tote purse satchel shoulder crossbody leather real genuine cowhide women womens woman ladies new
 mini small medium large nano micro big size the a an and in of for with my your is are it to on this from vs review reviews unboxing unbox
 first impressions impression look black white brown beige grey gray red green blue pink tan camel ebony cherry burgundy cognac chalk taupe
 textured smooth soft edition style shape color colour vintage luxury designer fashion best after years year wear tear what fits video shorts
 price sale cheap replica original official shop online buy collection bucket backpack belt wallet comparison comparing worth pros cons
 totes handle handles satchels purses shopper hobo outlet store tour prices tiktokshop making icons timeless realreal calfskin
 deep dive everything need know love want got get have been worn still more than these this that your bought buying mod shot
 wildberries ozon avito amazon etsy ebay shopee lazada taobao poshmark vestiaire rakuten mercari aliexpress imall temu shein
 tiktok youtube instagram luxurybag bagtok handbagreview
 pre loved spring summer fall winter day every everyday perfect newest closer close up trying perfume shoes paris haul i s""".split())


def ascii_fold(s: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower().replace("'", "").replace("’", "")


def model_names(scored: list[tuple[str, int]], limit: int = 3) -> list[str]:
    """Rút tên mẫu (hãng + tên) từ tiêu đề kết quả đã chấm. scored: [(tiêu đề, %)].
    Hãng và tên mẫu đều xếp theo trung bình 3 kết quả giống nhất, không theo số lần xuất hiện: hãng phổ biến hay chiếm số đông."""
    brand: dict[str, list[int]] = {}
    model: dict[tuple[str, str], list[int]] = {}
    for title, pct in scored:
        t = re.sub(r"[^a-z0-9 ]+", " ", ascii_fold(title))
        for b in BRANDS:
            m = re.search(rf"\b{b}\b", t)
            if not m:
                continue
            brand.setdefault(b, []).append(pct)
            # Mỗi tiêu đề chỉ tính 1 lần cho từng chữ đứng trong 4 chữ sau tên hãng.
            for x in dict.fromkeys(t[m.end():].split()[:4]):
                if len(x) >= 3 and x not in NAME_STOP and not any(c.isdigit() for c in x) and x not in b.split():
                    model.setdefault((b, x), []).append(pct)

    def strength(v: list[int]) -> float:
        top = sorted(v, reverse=True)[:3]
        return sum(top) / len(top) - 4 * (3 - len(top))  # mới thấy 1-2 lần thì kém chắc hơn

    found = []
    for b, pcts in brand.items():
        if max(pcts) < LOW:
            continue
        # Tên mẫu phải lặp lại ở ít nhất 2 tiêu đề (chặn chữ ngẫu nhiên).
        named = {x: v for (bb, x), v in model.items() if bb == b and len(v) >= 2}
        if named:
            x = max(named, key=lambda k: strength(named[k]))
            found.append((1, strength(named[x]), f"{b} {x}"))
        else:
            found.append((0, strength(pcts), b))  # mới biết hãng, chưa biết mẫu: để dò thêm, xếp sau
    return [n for *_, n in sorted(found, key=lambda t: (-t[0], -t[1]))[:limit]]


def sure_name(names: list[str], scored: list[tuple[str, int]]) -> list[str]:
    """Tên mẫu đủ chắc để ưu tiên xếp hạng và hiển thị: có hãng + tên, và 3 kết quả giống nhất mang tên đó trung bình >= 55%."""
    for n in names:
        top = sorted((p for t, p in scored if has_name(t, [n])), reverse=True)[:3]
        if " " in n and n not in BRANDS and len(top) >= 2 and sum(top) / len(top) >= 55:
            return [n]
    return []


# ---------------------------------------------------------------- ảnh đầu vào

def xlsx_lookup(code: str) -> tuple[str, str] | None:
    """Tìm (tên sản phẩm, URL ảnh) theo mã ở cột B trong bảng kho ảnh (sheet1, sheet2)."""
    if not XLSX.exists():
        return None
    z = zipfile.ZipFile(XLSX)
    ss_xml = z.read("xl/sharedStrings.xml").decode("utf-8") if "xl/sharedStrings.xml" in z.namelist() else ""
    ss = [html.unescape("".join(re.findall(r"<t[^>]*>(.*?)</t>", m, re.S))).strip() for m in re.findall(r"<si>(.*?)</si>", ss_xml, re.S)]
    want = code.strip().upper()
    for sheet in ("sheet1", "sheet2"):
        name = f"xl/worksheets/{sheet}.xml"
        if name not in z.namelist():
            continue
        body = z.read(name).decode("utf-8")
        for _r, row in re.findall(r'<row [^>]*?r="(\d+)"[^>]*>(.*?)</row>', body, re.S):
            b = re.search(r'<c r="B\d+"[^>]*t="s"[^>]*><v>(\d+)</v>', row)
            if not b or ss[int(b.group(1))].strip().upper() != want:
                continue
            c = re.search(r'<c r="C\d+"[^>]*t="s"[^>]*><v>(\d+)</v>', row)
            f = re.search(r'<c r="A\d+"[^>]*><f>(.*?)</f>', row, re.S)
            url = re.search(r'"(https://[^"]+)"', html.unescape(f.group(1))) if f else None
            if url:
                u = url.group(1)
                if "drive.google.com/thumbnail" in u:
                    u = re.sub(r"sz=w\d+", "sz=w800", u)
                return (ss[int(c.group(1))] if c else "", u)
    return None


def fetch(url: str, timeout: int = 30) -> bytes:
    import requests
    r = requests.get(url, headers={"User-Agent": UA}, timeout=timeout)
    r.raise_for_status()
    return r.content


def resolve_image(args) -> dict:
    """Trả {path, sha1, public_url, product_code, product_name}."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    info = {"product_code": "", "product_name": "", "public_url": ""}
    if args.product_code:
        code = args.product_code.strip().upper()
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9_-]{1,39}", code):
            raise ValueError("Mã sản phẩm không hợp lệ.")
        hit = xlsx_lookup(code)
        if not hit:
            raise ValueError(f"Không tìm thấy ảnh của mã {code} trong kho-anh-video-san-pham-vpc.xlsx.")
        info.update(product_code=code, product_name=hit[0], public_url=hit[1])
        path = IMG_DIR / f"{code}.jpg"
        if not path.exists() or args.refresh:
            path.write_bytes(fetch(hit[1]))
    elif args.image:
        path = Path(args.image).resolve()
        if not path.is_file():
            raise ValueError(f"Không thấy tệp ảnh: {path}")
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            raise ValueError("Chỉ nhận ảnh .jpg, .png hoặc .webp.")
    elif args.image_url:
        data = fetch(args.image_url)
        sha = hashlib.sha1(data).hexdigest()
        path = IMG_DIR / f"url-{sha[:16]}.jpg"
        path.write_bytes(data)
        info["public_url"] = args.image_url
    else:
        raise ValueError("Cần --image, --image-url hoặc --product-code.")
    data = path.read_bytes()
    if len(data) > 15_000_000:
        raise ValueError("Ảnh quá lớn (tối đa 15 MB).")
    info.update(path=str(path), sha1=hashlib.sha1(data).hexdigest())
    return info


def yandex_upload(path: str) -> dict:
    """Tải ảnh lên Yandex (tìm bằng ảnh). Trả {cbir_id, public_url}. Yandex cũng là nơi lưu URL công khai cho ảnh cục bộ."""
    import requests
    with open(path, "rb") as fh:
        r = requests.post(
            "https://yandex.com/images/search",
            params={"rpt": "imageview", "format": "json",
                    "request": json.dumps({"blocks": [{"block": "b-page_type_search-by-image__link"}]})},
            files={"upfile": ("image.jpg", fh, "image/jpeg")},
            headers={"User-Agent": UA}, timeout=40,
        )
    if r.status_code != 200 or "captcha" in r.text[:2000].lower():
        raise Blocked("captcha_blocked", "Yandex yêu cầu xác minh người thật khi tải ảnh lên.")
    p = r.json()["blocks"][0]["params"]
    return {"cbir_id": p.get("cbirId", ""), "public_url": p.get("originalImageUrl", "")}


# ---------------------------------------------------------------- trình duyệt

class Browser:
    """Một Chromium dùng chung cho cả lượt quét. Hồ sơ riêng theo nguồn khi cần cookie đăng nhập."""

    def __init__(self):
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        self._headless = None
        self._ctx = {}

    def headless(self):
        if self._headless is None:
            self._headless = self._pw.chromium.launch(channel="chrome", headless=True)
        return self._headless

    def profile(self, name: str, visible: bool = False):
        if name not in self._ctx:
            pos = "--window-position=60,60" if visible else "--window-position=-2400,0"
            self._ctx[name] = self._pw.chromium.launch_persistent_context(
                str(PROFILES / f"img-search-{name}-profile"), channel="chrome", headless=False,
                locale="vi-VN", viewport={"width": 1280, "height": 880}, args=[pos])
            if not visible:
                sites.import_cookies(self._ctx[name], name)
        return self._ctx[name]

    def page(self, profile: str | None = None, locale: str = "en-US"):
        if profile:
            ctx = self.profile(profile)
            return ctx.pages[0] if ctx.pages else ctx.new_page()
        return self.headless().new_page(locale=locale, viewport={"width": 1366, "height": 900})

    def close(self):
        for c in self._ctx.values():
            try:
                c.close()
            except Exception:
                pass
        if self._headless:
            self._headless.close()
        self._pw.stop()


# ---------------------------------------------------------------- các nguồn

def parse_bing(content: str, source: str) -> list[dict]:
    out = []
    for m in re.finditer(r'\bm="(\{[^"]*?purl[^"]*?\})"', content):
        try:
            d = json.loads(html.unescape(m.group(1)))
        except ValueError:
            continue
        if d.get("purl"):
            out.append({"url": d["purl"], "title": d.get("t", ""), "snippet": d.get("t", ""),
                        "thumb": d.get("turl", ""), "source": source})
    return out


def engine_bing(br: Browser, public_url: str) -> list[dict]:
    """Bing Visual Search. Với một số ảnh Bing nhảy thẳng sang trang tìm chữ: khi đó lấy câu Bing mô tả ảnh rồi tìm ảnh theo câu đó."""
    rows = []
    for mkt in ("en-US", "vi-VN"):
        pg = br.page(locale=mkt)
        try:
            pg.goto(f"https://www.bing.com/images/search?view=detailv2&iss=sbi&FORM=SBIIRP&sbisrc=UrlPaste&setmkt={mkt}&setlang={mkt}"
                    f"&q=imgurl:{urllib.parse.quote(public_url, safe='')}", wait_until="domcontentloaded", timeout=45000)
            got: list[dict] = []
            for _ in range(12):
                time.sleep(1)
                try:
                    got = parse_bing(pg.content(), "bing")
                except Exception:
                    continue  # trang đang chuyển
                if len(got) > 5 or "/search?" in pg.url and "images" not in pg.url:
                    break
            if page_blocked(pg):
                raise Blocked("captcha_blocked", "Bing yêu cầu xác minh người thật.")
            if not got:
                q = urllib.parse.parse_qs(urllib.parse.urlsplit(pg.url).query).get("q", [""])[0]
                if q and "imgurl:" not in q:
                    got = bing_images(pg, q, mkt)
            rows += got
        finally:
            pg.close()
    return rows


def bing_images(pg, keyword: str, mkt: str = "en-US") -> list[dict]:
    pg.goto(f"https://www.bing.com/images/search?setmkt={mkt}&q=" + urllib.parse.quote_plus(keyword), wait_until="domcontentloaded", timeout=30000)
    settle(pg, 5)
    return parse_bing(pg.content(), "bing-images")[:35]


def engine_bing_images(br: Browser, keyword: str) -> list[dict]:
    pg = br.page(locale="en-US")
    try:
        return bing_images(pg, keyword)
    finally:
        pg.close()


def clock_s(s: str) -> int:
    """'01:28' -> 88"""
    n = 0
    for part in (s or "").split(":"):
        n = n * 60 + int(part) if part.isdigit() else n
    return n


def parse_bing_videos(rows: list[str]) -> list[dict]:
    out = []
    for s in rows:
        try:
            d = json.loads(s)
        except ValueError:
            continue
        dur = clock_s(d.get("du") or "")
        if d.get("murl") and d.get("vt") and dur <= MAX_VIDEO_S:
            m = re.search(r"youtube\.com/watch\?v=([\w-]{11})", d["murl"])
            out.append({"url": d["murl"], "title": d["vt"], "duration": dur, "source": "bing-video",
                        "thumb": d.get("turl") or d.get("smturl") or "", "thumbs": yt_thumbs(m.group(1)) if m else []})
    return out


def engine_bing_video(br: Browser, keywords: list[str]) -> list[dict]:
    """Bing Video gom cả TikTok lẫn YouTube. Phải vào trang chủ trước, nếu không Bing trả video thịnh hành không liên quan."""
    pg = br.page(locale="en-US")
    out = []
    try:
        pg.goto("https://www.bing.com/?setmkt=en-US", wait_until="domcontentloaded", timeout=30000)
        time.sleep(1.5)
        for kw in keywords:
            pg.goto("https://www.bing.com/videos/search?setmkt=en-US&setlang=en-US&cc=US&FORM=HDRSC3&q=" + urllib.parse.quote_plus(kw),
                    wait_until="domcontentloaded", timeout=30000)
            settle(pg, 4)
            time.sleep(1)
            if page_blocked(pg):
                raise Blocked("captcha_blocked", "Bing yêu cầu xác minh người thật.")
            out += parse_bing_videos(pg.evaluate("""() => [...document.querySelectorAll('[vrhm]')].map(e => {
                const d = JSON.parse(e.getAttribute('vrhm')); const i = e.querySelector('img');
                if (!d.turl && i) d.turl = i.src || i.dataset.srcHq || i.dataset.src || ''; return JSON.stringify(d); })"""))
    finally:
        pg.close()
    return out


def engine_yandex(br: Browser, cbir_id: str) -> list[dict]:
    pg = br.page(locale="en-US")
    try:
        pg.goto("https://yandex.com/images/search?rpt=imageview&cbir_page=sites&cbir_id=" + urllib.parse.quote(cbir_id, safe=""),
                wait_until="domcontentloaded", timeout=45000)
        settle(pg, 8)
        time.sleep(2)
        if page_blocked(pg):
            raise Blocked("captcha_blocked", "Yandex yêu cầu xác minh người thật.")
        # Ảnh nhỏ chỉ nạp khi cuộn tới; không cuộn thì kết quả phía dưới không có ảnh để chấm.
        # Cuộn lại vài lượt vì trang nạp thêm kết quả trong lúc cuộn.
        for _ in range(4):
            left = pg.evaluate("""async () => {
                const bare = () => [...document.querySelectorAll('.CbirSites-Item')].slice(0, 60).filter(it => !it.querySelector('.CbirSites-ItemThumb img')?.src);
                for (const it of bare()) { it.scrollIntoView({block: 'center'}); await new Promise(r => setTimeout(r, 200)); }
                await new Promise(r => setTimeout(r, 800));
                return bare().length; }""")
            if not left:
                break
        rows = pg.evaluate("""() => [...document.querySelectorAll('.CbirSites-Item')].map(it => {
            const a = it.querySelector('a.CbirSites-ItemDomain') || it.querySelector('.CbirSites-ItemTitle a');
            const t = it.querySelector('.CbirSites-ItemTitle');
            const d = it.querySelector('.CbirSites-ItemDescription');
            const i = it.querySelector('.CbirSites-ItemThumb img');
            return {url: a ? a.href : '', title: (t ? t.innerText : '').trim(), snippet: (d ? d.innerText : '').trim(),
                    thumb: i ? i.src : ''};
        })""")
        rows = [r | {"source": "yandex"} for r in rows[:60] if r["url"] and r["title"]]
        return rows
    finally:
        pg.close()


def yt_thumbs(vid: str) -> list[str]:
    """Ảnh bìa và 3 khung YouTube tự trích ở 25/50/75% video: chấm được nội dung thật, không chỉ ảnh bìa."""
    return [f"https://i.ytimg.com/vi/{vid}/{n}.jpg" for n in ("hqdefault", "hq1", "hq2", "hq3")]


def youtube_search(keyword: str, n: int = 8) -> list[dict]:
    """Tìm YouTube bằng yt-dlp (không cần trình duyệt). Chỉ giữ clip tới 4 phút cho dễ cắt b-roll."""
    try:
        # sp=EgIYAQ== là bộ lọc "dưới 4 phút" của chính trang tìm YouTube.
        q = "https://www.youtube.com/results?sp=EgIYAQ%253D%253D&search_query=" + urllib.parse.quote_plus(keyword)
        r = subprocess.run(["yt-dlp", "--flat-playlist", "--no-warnings", "--playlist-end", str(n), "-J", q],
                           capture_output=True, text=True, encoding="utf-8", timeout=60)
        data = json.loads(r.stdout or "{}")
    except Exception as e:
        log(f"  YouTube search lỗi: {e}")
        return []
    out = []
    for e in data.get("entries") or []:
        dur = e.get("duration") or 0
        if dur and dur > MAX_VIDEO_S:
            continue
        url = e.get("url") or f"https://www.youtube.com/watch?v={e.get('id')}"
        if "/shorts/" not in url and dur and dur <= 60:
            url = f"https://www.youtube.com/shorts/{e.get('id')}"
        out.append({"url": url, "title": e.get("title", ""), "source": "youtube-search", "duration": dur,
                    "thumbs": yt_thumbs(e.get("id") or "")})
    return out


# ---------------------------------------------------------------- tìm kiếm

def cache_path(sha1: str) -> Path:
    return CACHE_DIR / f"{sha1}.json"


def load_cache(sha1: str) -> dict | None:
    p = cache_path(sha1)
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("cache_version") == CACHE_VERSION:
                return d
        except ValueError:
            pass
    return None


def run_vision(req: dict, timeout: int = 240) -> dict:
    """Gọi img_search_vision.py bằng venv có rembg + onnxruntime. Venv nào hỏng thì thử cái kế."""
    payload = json.dumps(req).encode("utf-8")
    why = "không thấy rembg-venv"
    for py in VISION_PY:
        if not py.exists():
            continue
        try:
            r = subprocess.run([str(py), "-I", str(VISION)], input=payload, capture_output=True, timeout=timeout)
            lines = [x for x in r.stdout.decode("utf-8", "replace").splitlines() if x.startswith("{")]
            if lines:
                return json.loads(lines[-1])
            why = (r.stderr.decode("utf-8", "replace").strip().splitlines() or ["không có đầu ra"])[-1][:200]
        except subprocess.TimeoutExpired:
            return {"ok": False, "reason": f"quá {timeout} giây"}
        except OSError as e:
            why = str(e)[:200]
    return {"ok": False, "reason": why}


def variant_key(sha1: str, cut: bool, hint: str, engine: str) -> str:
    """Khóa cache. Mặc định là sha1 của ảnh; có tùy chọn thì băm thêm (giữ giống hệt variantKey bên web)."""
    if cut and not hint and engine == "auto":
        return sha1
    return hashlib.sha1(f"{sha1}|{1 if cut else 0}|{hint}|{engine}".encode()).hexdigest()


def public_host(url: str) -> bool:
    """Ảnh bìa lấy từ trang lạ: không cho trỏ về máy trong mạng nội bộ."""
    import ipaddress
    import socket
    try:
        infos = socket.getaddrinfo(urllib.parse.urlsplit(url).hostname, None)
        return bool(infos) and all(ipaddress.ip_address(i[4][0].split("%")[0]).is_global for i in infos)
    except (OSError, ValueError, TypeError):
        return False


def fetch_thumb(url: str, folder: Path) -> str | None:
    import base64
    import io

    import requests
    from PIL import Image
    p = folder / f"{hashlib.sha1(url.encode()).hexdigest()[:16]}.jpg"
    if p.exists():
        return str(p)
    try:
        if url.startswith("data:image/"):
            data = base64.b64decode(url.split(",", 1)[1])
        else:
            if url.startswith("//"):
                url = "https:" + url
            if not re.match(r"https?://", url) or not public_host(url):
                return None
            with requests.get(url, headers={"User-Agent": UA}, timeout=12, stream=True, allow_redirects=False) as r:
                if r.status_code != 200:
                    return None
                data = r.raw.read(4_000_001, decode_content=True)
        if len(data) > 4_000_000:
            return None
        im = Image.open(io.BytesIO(data)).convert("RGB")
        if min(im.size) < 60 or im.size == (120, 90):  # ảnh xám mặc định của YouTube khi thiếu khung
            return None
        im.thumbnail((640, 640))
        im.save(p, quality=88)
        return str(p)
    except Exception:
        return None


def score_links(query: str, links: list[dict], folder: Path, deep: int = 40, names: list[str] | None = None) -> str | None:
    """Tải ảnh bìa của các link chưa chấm rồi gắn percent/thumb. Trả lời nhắn lỗi nếu không chấm được."""
    todo = [x for x in links if "percent" not in x]
    if not todo:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(i, u) for i, x in enumerate(todo) for u in (x.get("thumbs") or [])[:4]]
    files: dict[int, list[str]] = {}
    with ThreadPoolExecutor(12) as ex:
        for (i, _u), f in zip(jobs, ex.map(lambda j: fetch_thumb(j[1], folder), jobs)):
            if f:
                files.setdefault(i, []).append(f)
    res: dict = {"ok": True, "scores": {}}
    if files:
        res = run_vision({"op": "score", "query": query, "deep": deep, 
                          "items": [{"id": str(i), "files": f, "first": has_name(todo[i].get("title", ""), names or [])} for i, f in files.items()]})
    for i, x in enumerate(todo):
        sc = (res.get("scores") or {}).get(str(i))
        x["percent"] = sc["percent"] if sc else None
        x["thumb"] = sc["file"] if sc else (files.get(i) or [None])[0]
        if sc:
            x["score"] = {k: sc[k] for k in ("dino", "clip", "shape", "color")}
    if res.get("dino") is False:
        return "Máy chưa có model DINOv2 nên % giống hình đang tính theo công thức cũ, dễ nhầm các túi na ná. Cách tải ghi ở đầu file img_search_vision.py."
    return None if res.get("ok") else f"Không chấm được % giống hình: {res.get('reason')}"


def score_shop_videos(videos: list[dict], clean: str):
    """Chấm % bằng khung hình của chính video. Shop hay gắn video quay kho xưởng vào trang túi, nên không dùng % ảnh sản phẩm."""
    import tempfile
    import requests

    def pull(job):
        v, mp4 = job
        t = time.time()
        try:
            with requests.get(v["direct_url"], headers={"User-Agent": UA, "Referer": "https://item.taobao.com/"}, timeout=20, stream=True) as r, mp4.open("wb") as fh:
                if r.status_code != 200:
                    return None
                total = int(r.headers.get("content-length") or 0)
                for part in r.iter_content(1 << 16):
                    fh.write(part)
                    if time.time() - t > 60 or fh.tell() > 80_000_000:
                        break
                got = fh.tell()
            d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp4)],
                               capture_output=True, text=True, timeout=30).stdout
            # Mạng chậm: chấm trên phần đầu đã tải được (mp4 để mục lục ở đầu tệp thì đọc được).
            return float(d), min(1.0, got / total * 0.9) if total and got < total else 1.0
        except Exception:
            return None

    with tempfile.TemporaryDirectory() as td:
        jobs = [(v, Path(td) / f"{i}.mp4") for i, v in enumerate(videos)]
        with ThreadPoolExecutor(4) as ex:
            lengths = list(ex.map(pull, jobs))
        for (v, mp4), res in zip(jobs, lengths):
            v["percent"] = None
            if res:
                v["duration"] = round(res[0])
                try:
                    v["percent"] = verify_clip(mp4, res[0] * res[1], clean)
                except Exception as e:
                    log(f"  không chấm được video {v['url']}: {e}")
            log(f"  {v['platform']} {v['url'][-22:]}: {v['percent']}%")


def has_name(title: str, names: list[str]) -> bool:
    t = ascii_fold(title)
    return any(len(n.split()) > 1 and all(w in t for w in n.split()) for n in names)


def rank_links(links: list[dict], names: list[str]) -> tuple[list[dict], list[dict]]:
    """Gắn nhãn, xếp theo % giống hình (trùng tên mẫu được ưu tiên khi xếp). Trả (hiện, ẩn)."""
    for x in links:
        p = x.get("percent")
        x["name_match"] = has_name(x.get("title", ""), names)
        eff = None if p is None else p + (NAME_BONUS if x["name_match"] else 0)
        x["match"] = ("unscored" if eff is None else "high" if eff >= HIGH else "mid" if eff >= MID else "low" if eff >= LOW else "hidden")
        # Video trùng tên mẫu luôn hiện: khung có người cầm hoặc đeo túi hay bị chấm thấp dù đúng mẫu.
        # Video sản phẩm đã chấm trên 6 khung mà vẫn thấp thì đúng là không quay túi (thường là kho xưởng): ẩn.
        framed = bool(x.get("direct_url")) and p is not None
        x["name_only"] = x["name_match"] and "platform" in x and not framed and x["match"] in ("hidden", "unscored")
        if x["name_only"] or (x.get("direct_url") and p is None):  # trang sản phẩm đã giống mẫu, video chưa chấm được: vẫn cho xem
            x["match"] = "low"
        x["_rank"] = -1 if eff is None else eff
        x.pop("thumbs", None)
    links.sort(key=lambda x: -x["_rank"])
    for x in links:
        x.pop("_rank")
    return [x for x in links if x["match"] in ("high", "mid", "low")], [x for x in links if x["match"] in ("hidden", "unscored")]


def summary(v_show: list[dict], p_show: list[dict]) -> str:
    """Câu tổng kết. Video chỉ trùng tên có thể chưa có % nên đếm riêng."""
    seen = [v for v in v_show if not v.get("name_only")]
    only = len(v_show) - len(seen)
    nh = sum(v["match"] == "high" for v in seen)
    best = max((v["percent"] for v in seen if v["percent"] is not None), default=None)
    tail = (f"{nh} video khớp rất cao, giống nhất {best}%." if nh else
            f"Chưa có video khớp rất cao, gần nhất {best}%." if best is not None else "Chưa có video nào giống mẫu.")
    more = f" Thêm {only} video trùng tên mẫu nhưng hình bị chấm thấp, thường do có người cầm túi." if only else ""
    return f"{len(seen)} video và {len(p_show)} trang bán hàng đủ giống. {tail}{more}"


def pick_top(shown: list[dict], n: int = 2) -> list[str]:
    """1-2 ứng viên đầu bảng, từ mức Khá giống. Có kết quả trùng tên mẫu thì lấy trước vì chắc hơn hình na ná."""
    good = [x for x in shown if x["match"] in ("high", "mid")]
    return [x["url"] for x in sorted(good, key=lambda x: not x["name_match"])][:n]


def merge_links(old: list[dict], new: list[dict]) -> list[dict]:
    """Gộp, bỏ trùng theo mã video (link watch và shorts của cùng 1 video YouTube là một)."""
    def k(x):
        return video_id(x["url"]) or x["url"]
    seen = {k(x) for x in old}
    for x in new:
        if k(x) not in seen:
            seen.add(k(x))
            old.append(x)
    return old


def step(msg: str):
    log(f"STEP {msg}")


def norm_hint(s: str | None) -> str:
    return re.sub(r"\s+", " ", s or "").strip()[:160]


SOURCE_NAME = {"lens": "Google Lens", "bing": "Bing", "yandex": "Yandex", "taobao": "Taobao", "1688": "1688", "rednote": "RedNote",
               "douyin": "Douyin", "youtube-search": "YouTube", "bing-video": "Bing Video (TikTok, YouTube)", "bing-images": "Bing Ảnh"}


def save_cache(result: dict):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = cache_path(result["cache_key"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def prune_thumbs(folder: Path, links: list[dict]):
    """Chỉ giữ ảnh bìa đang dùng cho kết quả, xóa các khung phụ tool vừa tải để chấm."""
    keep = {Path(x["thumb"]).name for x in links if x.get("thumb")}
    for f in folder.glob("*.jpg") if folder.exists() else []:
        if f.name not in keep:
            f.unlink(missing_ok=True)


def search(args) -> dict:
    t0 = time.time()
    img = resolve_image(args)
    hint = norm_hint(args.hint)
    cut = not args.no_cut
    e = args.engine
    key = variant_key(img["sha1"], cut, hint, e)
    if not args.refresh:
        cached = load_cache(key)
        if cached:
            cached["from_cache"] = True
            return cached

    result = {
        "ok": True, "status": "ok", "message": "", "cache_version": CACHE_VERSION, "from_cache": False,
        "cache_key": key, "engine_requested": e, "engines_used": [], "engine_status": {},
        "image": {"path": img["path"], "sha1": img["sha1"], "public_url": img["public_url"], "clean_preview": None, "cut": cut},
        "product_code": img["product_code"], "product_name": img["product_name"], "hint": hint,
        "slug": img["product_code"] or f"img-{img['sha1'][:10]}",
        "video_links": [], "product_info": [], "hidden_links": [], "top": {"videos": [], "products": []},
        "other_pages": [], "keywords": {}, "warnings": [],
        "searched_at": datetime.now().isoformat(timespec="seconds"),
    }

    def warn(msg: str):
        if msg not in result["warnings"]:
            result["warnings"].append(msg)

    step("Tách nền túi")
    clean = str(CLEAN_DIR / f"{key}.jpg")
    c = run_vision({"op": "clean", "image": img["path"], "out": clean, "cut": cut})
    if not c.get("ok") and cut:
        warn(f"Tách nền: {c.get('reason')}")
        c = run_vision({"op": "clean", "image": img["path"], "out": clean, "cut": False})
    if c.get("ok"):
        result["image"].update(clean_preview=clean, method=c.get("method"), white_background=c.get("white_background"))
    else:
        warn(f"Không xử lý được ảnh: {c.get('reason')}. Kết quả lần này có thể thiếu % giống hình.")
        clean = img["path"]
    attrs = run_vision({"op": "attributes", "query": clean, "text_npz": str(ATTRS_NPZ)}).get("attributes") if ATTRS_NPZ.exists() else None

    folder = THUMB_DIR / key
    products: list[dict] = []
    videos: list[dict] = []
    others: list[dict] = []
    br = Browser()

    def note(name: str, rows: list[dict]):
        if name not in result["engines_used"]:
            result["engines_used"].append(name)
        old = re.match(r"ok \((\d+)", result["engine_status"].get(name, ""))
        result["engine_status"][name] = f"ok ({len(rows) + (int(old.group(1)) if old else 0)} link)"
        log(f"  {name}: {len(rows)} link")
        v, p, o = classify(rows)
        merge_links(videos, v)
        have = {x["url"] for x in products}
        products.extend(x for x in p if x["url"] not in have)
        others.extend(o)

    def run(name: str, fn, *a):
        """Chạy 1 nguồn. Nguồn cần phiên đang khóa thì bỏ qua (trừ khi người dùng chọn đúng nguồn đó)."""
        if name in sites.SITES and e == "auto" and (why := sites.skip_reason(name)):
            result["engine_status"][name] = why.status
            warn(why.message)
            return why
        step(f"Quét {SOURCE_NAME.get(name, name)}")
        try:
            note(name, fn(*a))
            return True
        except Blocked as ex:
            result["engine_status"].setdefault(name, ex.status)
            warn(ex.message)
            log(f"  {name}: {ex.status}")
            return ex
        except Exception as ex:
            result["engine_status"].setdefault(name, "error")
            warn(f"{SOURCE_NAME.get(name, name)} lỗi: {str(ex).splitlines()[0][:200] if str(ex) else type(ex).__name__}")
            log(f"  {name} lỗi: {ex}")
            return False

    def stop(b: Blocked) -> dict:
        result.update(ok=False, status=b.status, message=b.message, platforms=sites.platform_states())
        return result

    def score(names: list[str] | None = None, deep: int = 60):
        step("Chấm % giống hình")
        if msg := score_links(clean, products[:200] + videos, folder, deep, names):
            warn(msg)

    def titles() -> list:
        rows = [(x["title"], x["percent"]) for x in [*products, *videos] if x.get("percent")]
        good = sorted(rows, key=lambda t: -t[1])[:14]
        return [t for t in good if t[1] >= LOW] or good[:6]

    def all_titles() -> list:
        return [(x["title"], x["percent"]) for x in [*products, *videos] if x.get("percent")]

    done_q: set[str] = set()

    def web_videos(kw: dict, names: list[str]):
        """YouTube (yt-dlp) và Bing Video (có TikTok) theo tên mẫu, mô tả tiếng Anh, từ khóa chi tiết."""
        own = [hint] if hint and guess_lang(hint) == "en" else []
        en = [q for q in dict.fromkeys([*[f"{n} bag" for n in names], *own, kw["detail_en"]]) if q not in done_q][:4]
        done_q.update(en)
        if not en:
            return
        if not args.no_yt_search:
            step("Tìm YouTube: " + ", ".join(en))
            with ThreadPoolExecutor(3) as ex:
                for rows in ex.map(lambda q: youtube_search(q, 14), en):
                    note("youtube-search", rows)
        run("bing-video", engine_bing_video, br, en)

    try:
        # 1. URL công khai cho ảnh sạch và ảnh gốc (Yandex/Bing đôi khi khớp tốt hơn với ảnh đủ bối cảnh).
        step("Tải ảnh sạch lên Yandex")
        ups = []
        for path in dict.fromkeys([clean, img["path"]]):
            try:
                ups.append(yandex_upload(path))
            except Blocked as ex:
                result["engine_status"]["yandex"] = ex.status
                warn(ex.message)
                break
            except Exception as ex:
                warn(f"Không tải được ảnh lên Yandex: {str(ex)[:160]}")
                break
        clean_url = ups[0]["public_url"] if ups else img["public_url"]
        raw_url = img["public_url"] or (ups[-1]["public_url"] if ups else "")
        result["image"]["public_url"] = raw_url
        if not clean_url and e in ("auto", "lens", "web"):
            raise ValueError("Không có URL công khai cho ảnh nên không quét được. Thử lại sau vài phút.")

        # 2. Quét bằng ảnh
        for name, fn, arg in (("lens", sites.engine_lens, clean_url), ("taobao", sites.engine_taobao, clean), ("1688", sites.engine_1688, clean)):
            if e in ("auto", name):
                got = run(name, fn, br, arg)
                if e == name and isinstance(got, Blocked):
                    return stop(got)
        if e in ("auto", "web"):
            for u in dict.fromkeys([raw_url, clean_url]):
                run("bing", engine_bing, br, u)
            for u in ups:
                if u.get("cbir_id") and run("yandex", engine_yandex, br, u["cbir_id"]) is not True:
                    break

        # 3. Chấm vòng đầu, rút tên mẫu + từ khóa từ các kết quả giống nhất
        score()
        names = model_names(all_titles())
        kw = build_keywords(titles(), attrs, hint, names)
        log(f"  tên mẫu: {names} | {kw['detail_zh']} | {kw['detail_en']}")

        # 4. Video theo từ khóa chi tiết
        zh = args.keyword or kw["detail_zh"]
        for name, fn in (("douyin", sites.engine_douyin), ("rednote", sites.engine_rednote)):
            if e in ("auto", name):
                got = run(name, fn, br, zh)
                if e == name and isinstance(got, Blocked):
                    return stop(got)
        if e in ("auto", "web"):
            web_videos(kw, names)
        score(names)

        # 5. Sau khi chấm, tên mẫu rõ hơn thì tìm thêm 1 vòng theo tên đó
        names2 = model_names(all_titles())
        more_web = e in ("auto", "web") and any(n not in names for n in names2)
        # Douyin/RedNote: mô tả chung hay ra túi khác dáng, nên tìm thêm theo tên hãng + mẫu khi đã biết.
        model = next((n for n in names2 if " " in n), "")
        if model and not args.keyword:
            asked = [run(name, fn, br, f"{model} 包") for name, fn in (("douyin", sites.engine_douyin), ("rednote", sites.engine_rednote))
                     if e in ("auto", name)]
            if True in asked and not more_web:
                score(names2)
        if more_web:
            log(f"  tên mẫu sau vòng 1: {names2}")
            names = names2
            kw = build_keywords(titles(), attrs, hint, names)
            color = next((g[3] for g in GLOSSARY if g[1] == "color" and g[0] in kw["from_image"]), "")
            web_videos(kw, [f"{n} {color}".strip() for n in names if " " in n][:2] or [names[0]])
            if " " in names[0]:
                run("bing-images", engine_bing_images, br, f"{names[0]} bag {color}".strip())
            score(names)
            names = model_names(all_titles()) or names
        # Kết quả cuối chỉ giữ tên mẫu đủ chắc; tên hãng dò dở không đưa vào từ khóa gợi ý.
        names = sure_name(names, all_titles())
        result["keywords"] = build_keywords(titles(), attrs, hint, names)
        result["attributes"] = attrs

        # 6. Video giới thiệu trên trang Taobao/1688 của các sản phẩm giống nhất. % chấm ở bước dưới bằng khung hình video.
        for shop in ("taobao", "1688"):
            near = sorted((p for p in products if p["source"] == shop and (p.get("percent") or 0) >= MID), key=lambda p: -p["percent"])[:8]
            if near:
                step(f"Lấy video sản phẩm {SOURCE_NAME[shop]}")
            found: set[str] = set()
            for p in near:
                if len(found) >= 5:
                    break
                try:
                    mp4 = sites.item_video(br, shop, p["url"])
                    if mp4 and mp4 not in found:
                        found.add(mp4)
                        videos.append({"url": p["url"], "platform": shop, "title": p["title"], "source": shop, "kind": "video",
                                       "duration": None, "direct_url": mp4, "percent": None, "thumb": p.get("thumb")})
                except Blocked as ex:
                    warn(ex.message)
                    break
                except Exception as ex:
                    warn(f"Trang {SOURCE_NAME[shop]} không đọc được video: {str(ex).splitlines()[0][:120]}")
            if near:
                log(f"  {shop}: {len(found)} video sản phẩm")
    finally:
        br.close()

    if shop_videos := [v for v in videos if v.get("direct_url")]:
        step("Chấm khung hình video sản phẩm")
        score_shop_videos(shop_videos, clean)
        if any(v["percent"] is None for v in shop_videos):
            warn("Có video sản phẩm tải quá chậm nên chưa chấm được khung hình, xem trước khi dùng.")
    v_show, v_hide = rank_links(videos, names)
    p_show, p_hide = rank_links(products, names)
    result.update(video_links=v_show[:60], product_info=p_show[:40], hidden_links=[*v_hide[:40], *p_hide[:40]], other_pages=others[:30])
    result["top"] = {"videos": pick_top([v for v in v_show if v["kind"] == "video"]), "products": pick_top(p_show)}
    prune_thumbs(folder, [*result["video_links"], *result["product_info"], *result["hidden_links"]])

    result["platforms"] = sites.platform_states()
    if not result["engines_used"]:
        result.update(ok=False, status="error", message="Không nguồn nào quét được ảnh này. Xem mục warnings.")
    else:
        result["message"] = summary(v_show, p_show)
    result["elapsed_s"] = round(time.time() - t0, 1)
    if result["ok"]:
        save_cache(result)
    return result


# ---------------------------------------------------------------- tải clip

def load_pull_module():
    spec = importlib.util.spec_from_file_location("pull_muse_sources", TOOLS / "pull-muse-sources.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def video_id(url: str) -> str:
    m = re.search(r"(?:/video/|/shorts/|v=|youtu\.be/|/reel/|/explore/|/pin/|/offer/)([A-Za-z0-9_-]{6,})", url)
    return m.group(1) if m else ""


def dedupe_check(url: str, title: str = "") -> dict:
    """Chống trùng 3 lớp: danh sách video đã làm, check-done.mjs, video đã loại. Trả {ok, reasons[], notes[]}."""
    reasons, notes = [], []
    vid = video_id(url)
    if DONE_LIST.exists():
        txt = DONE_LIST.read_text(encoding="utf-8", errors="replace")
        if url in txt or (vid and len(vid) >= 8 and vid in txt):
            reasons.append("Có trong DANH_SACH_VIDEO_DA_LAM.md")
    if CHECK_DONE.exists():
        try:
            r = subprocess.run(["node", str(CHECK_DONE), "--url", url, "--title", title or vid],
                               capture_output=True, text=True, encoding="utf-8", timeout=60)
            out = r.stdout or ""
            if "TRÙNG CHÍNH XÁC" in out:
                reasons.append("check-done: trùng chính xác video đã đánh dấu")
            elif "NGHI TRÙNG" in out:
                notes.append("check-done: nghi trùng chéo nền tảng, soi khung hình trước khi dùng")
        except Exception as e:
            notes.append(f"check-done không chạy được: {e}")
    if LIST_DISMISSED.exists():
        try:
            r = subprocess.run(["node", str(LIST_DISMISSED)], capture_output=True, text=True, encoding="utf-8", timeout=60)
            rows = json.loads(r.stdout or "[]")
            for d in rows:
                if url == d.get("url") or (vid and vid in f"{d.get('url', '')} {d.get('video_key', '')}"):
                    reasons.append(f"Đã bị loại trước đó: {d.get('reason') or 'không ghi lý do'}")
                    break
        except Exception as e:
            notes.append(f"list-dismissed-videos không chạy được: {e}")
    return {"ok": not reasons, "reasons": reasons, "notes": notes}


def probe_remote(url: str) -> dict:
    cmd = ["yt-dlp", "-J", "--no-playlist", "--no-warnings", url]
    if "instagram.com" in url and IG_COOKIES.exists():
        cmd[1:1] = ["--cookies", str(IG_COOKIES)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=90)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or "yt-dlp không đọc được link").strip().splitlines()[-1][:200])
    d = json.loads(r.stdout)
    w, h = d.get("width") or 0, d.get("height") or 0
    if not (w and h):
        fmts = [f for f in d.get("formats") or [] if f.get("height") and f.get("vcodec") not in (None, "none")]
        if fmts:
            best = max(fmts, key=lambda f: f["height"])
            w, h = best.get("width") or 0, best["height"]
    return {"width": w, "height": h, "duration": d.get("duration") or 0, "title": d.get("title") or "",
            "uploader": d.get("uploader") or d.get("channel") or ""}


def quality_gate(url: str, meta: dict) -> str | None:
    w, h = meta["width"], meta["height"]
    if "instagram.com" in url and not IG_COOKIES.exists():
        return "Instagram không có cookie chỉ tải được 360p, bỏ."
    if not (w and h):
        return None  # Không đọc được kích thước trước khi tải: kiểm lại sau khi tải.
    if h > w or min(w, h) >= 720:
        return None
    return f"Video ngang {w}x{h} dưới 720p, bỏ."


def fetch_video(url: str, mp4: Path, direct: str, pull) -> tuple[bool, str]:
    """Chọn đúng công cụ tải sẵn có theo nền tảng."""
    import shutil
    import tempfile
    if direct:
        if not sites.allowed_video_host(direct):
            return False, "Link video sản phẩm không thuộc tên miền cho phép."
        import requests
        size = 0
        with requests.get(direct, headers={"User-Agent": UA, "Referer": "https://item.taobao.com/"}, timeout=60, stream=True) as r:
            if r.status_code != 200:
                return False, f"Máy chủ video trả mã {r.status_code}"
            with mp4.open("wb") as fh:
                for part in r.iter_content(1 << 20):
                    size += len(part)
                    if size > 300_000_000:
                        break
                    fh.write(part)
        if size > 300_000_000:
            mp4.unlink(missing_ok=True)
            return False, "Video lớn hơn 300 MB."
        return True, ""
    if video_platform(url) == "douyin" and DYDL.exists():
        with tempfile.TemporaryDirectory(dir=mp4.parent) as td:
            r = subprocess.run([sys.executable, "-X", "utf8", str(DYDL), url, "-o", td, "--no-json"],
                               capture_output=True, text=True, encoding="utf-8", timeout=180)
            got = list(Path(td).glob("*.mp4"))
            if got and got[0].stat().st_size > 10_000:
                shutil.move(str(got[0]), mp4)
                return True, ""
            return False, ((r.stdout or r.stderr or "").strip().splitlines() or ["dydl không tải được"])[-1][:160]
    if host_of(url).endswith("rednote.com") and REDNOTE_WORKER.exists():
        with tempfile.TemporaryDirectory(dir=mp4.parent) as td:
            st = Path(td) / "status.json"
            subprocess.run(["node", str(REDNOTE_WORKER), "--mode", "download", "--url", url, "--out-dir", td, "--status", str(st)],
                           cwd=str(HUB), capture_output=True, timeout=240)
            got = Path(td) / "result.mp4"
            if got.exists():
                shutil.move(str(got), mp4)
                return True, ""
            try:
                return False, json.loads(st.read_text(encoding="utf-8")).get("message", "")[:160]
            except (OSError, ValueError):
                return False, "RedNote không tải được."
    return pull.download_video(url, mp4)


def verify_clip(mp4: Path, duration: float, clean: str | None) -> int | None:
    """Trích 6 khung của clip đã tải rồi chấm lại với ảnh túi sạch: % này tin cậy hơn % theo ảnh bìa."""
    import tempfile
    if not clean or not Path(clean).exists():
        return None
    with tempfile.TemporaryDirectory() as td:
        for i in range(6):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0.1, duration * (i + 0.5) / 6):.2f}", "-i", str(mp4),
                            "-frames:v", "1", "-vf", "scale=640:-2", f"{td}/{i}.jpg"], capture_output=True, timeout=40)
        items = [{"id": f.stem, "files": [str(f)]} for f in sorted(Path(td).glob("*.jpg"))]
        sc = (run_vision({"op": "score", "query": clean, "items": items}).get("scores") or {}) if items else {}
    return max((s["percent"] for s in sc.values()), default=None)


def download_one(url: str, slug: str, title: str = "", link: dict | None = None, clean: str | None = None) -> dict:
    link = link or {}
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", slug).strip("-")[:60] or "img"
    dest = OUT_ROOT / slug
    dest.mkdir(parents=True, exist_ok=True)
    ledger_p = dest / "_downloaded.json"
    ledger = json.loads(ledger_p.read_text(encoding="utf-8")) if ledger_p.exists() else {}
    if url in ledger and ledger[url].get("status") == "downloaded" and Path(ledger[url]["file"]).exists():
        return ledger[url] | {"url": url, "skipped": "Đã tải trước đó."}

    entry = {"url": url, "status": "rejected", "date": f"{datetime.now():%Y-%m-%d %H:%M}", "percent": link.get("percent")}
    dup = dedupe_check(url, title)
    entry["dedupe"] = dup
    plat = video_platform(url) or link.get("platform") or ""
    if not dup["ok"]:
        entry["reason"] = "; ".join(dup["reasons"])
    else:
        try:
            # Douyin, RedNote, Taobao: yt-dlp không đọc trước được, kiểm kích thước sau khi tải.
            own = plat in ("douyin", "taobao", "1688") or host_of(url).endswith("rednote.com")
            meta = {"width": 0, "height": 0, "title": title, "uploader": plat} if own else probe_remote(url)
            entry["remote"] = meta
            if bad := quality_gate(url, meta):
                entry["reason"] = bad
            else:
                pull = load_pull_module()
                m = re.search(r"(?:[?&]id=|/offer/)(\d+)", url)
                base = f"{plat}_{m.group(1)}" if link.get("direct_url") and m else pull.safe_slug(url.split("?xsec")[0], meta.get("uploader", ""))
                mp4 = dest / f"{base}.mp4"
                ok, err = fetch_video(url, mp4, link.get("direct_url") or "", pull)
                p = pull.probe_video(mp4) if ok else {}
                w, h = p.get("width", 0), p.get("height", 0)
                if not ok:
                    entry.update(status="error", reason=f"Tải lỗi: {err}")
                elif not (w and h):
                    mp4.unlink(missing_ok=True)
                    entry.update(status="error", reason="File tải về không phải video đọc được, đã xóa.")
                elif not (h > w or min(w, h) >= 720):
                    mp4.unlink(missing_ok=True)
                    entry["reason"] = f"File tải về {w}x{h} ngang dưới 720p, đã xóa."
                else:
                    jpg = dest / f"{base}_contact.jpg"
                    pull.make_contact_sheet(mp4, jpg, p.get("duration", 0.0))
                    entry.update(status="downloaded", file=str(mp4), contact=str(jpg) if jpg.exists() else None,
                                 width=w, height=h, duration=p.get("duration", 0.0), title=title or meta.get("title", ""),
                                 clip_percent=verify_clip(mp4, p.get("duration", 0.0), clean))
                    orient = "doc" if h >= w else "NGANG"
                    with (dest / "_INDEX.md").open("a", encoding="utf-8") as fh:
                        fh.write(f"- **{mp4.name}** ({w}x{h} {orient}, {entry['duration']}s) — {entry['title']}\n"
                                 f"  - Góc khai thác: tìm theo ảnh {slug}, giống hình {entry['clip_percent']}% (chấm trên 6 khung)\n"
                                 f"  - Contact sheet: `{jpg.name}` | Nguồn: {url} (từ `img-search.py`)\n")
        except Exception as e:
            entry.update(status="error", reason=str(e)[:200])
    ledger[url] = entry
    ledger_p.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    return entry


# ---------------------------------------------------------------- task Muse

def create_muse_task(res: dict, channel: str) -> dict:
    kw = res.get("keywords") or {}
    slug = res["slug"]
    stamp = datetime.now()
    tid = f"{stamp:%Y%m%d}-imgsearch-crawler-{slug.lower()}"
    path = INBOX / f"{tid}.md"
    if path.exists():
        raise FileExistsError(f"Đã có task {path.name} hôm nay cho ảnh này.")
    name = res.get("product_name") or "mẫu túi tìm theo ảnh"
    refs = [p for p in res.get("product_info", []) if p.get("title")][:6]
    title = f"Tìm clip dọc theo ảnh — {(res.get('product_code') + ' ') if res.get('product_code') else ''}{name}"[:140]
    lines = [
        "---", f"id: {tid}", "role: crawler", f"channel: {channel}", f"title: {title}", "status: ready", "---",
        f"Tìm tối đa **3 link video dọc** cho mẫu túi giống ảnh {res.get('product_code') or slug} "
        "(tạo tự động bởi `img-search.py` từ kết quả quét ngược ảnh).",
        "",
        "## Từ khóa gợi ý (rút từ tiêu đề trang bán hàng khớp ảnh)",
        *([f"- Tên mẫu nhận ra: {', '.join(kw['model_names'])}"] if kw.get("model_names") else []),
        *([f"- Mô tả dáng: {res['hint']}"] if res.get("hint") else []),
        f"- Tiếng Trung (Douyin, RedNote): {' · '.join(kw.get('zh', []))}",
        f"- Tiếng Anh (TikTok, YouTube Shorts): {' · '.join(kw.get('en', []))}",
        f"- Tiếng Việt (TikTok VN): {' · '.join(kw.get('vi', []))}",
        "",
        "## Mẫu tham khảo (trang bán hàng có ảnh gần giống)",
        *[f"- {p['marketplace']} ({p.get('percent') or '?'}% giống hình): {p['title'][:120]} — {p['url']}" for p in refs],
        *[f"- Video {v['platform']} ({v.get('percent') or '?'}%): {v['title'][:100]} — {v['url']}" for v in res.get("video_links", [])[:3]],
        "",
        "## Yêu cầu kỹ thuật",
        "- Khung **dọc 9:16**, nét **≥ 720p**, dài **≥ 10 s**. **Cấm Instagram.**",
        "- Ưu tiên Douyin, TikTok, YouTube Shorts. Cận da, tay thợ, xoay túi, mở túi, phối đồ.",
        "- Loại: logo hãng lớn trên túi, watermark giữa khung, video ngang, túi khác dáng rõ ràng.",
        "",
        "Bảng trả về theo vai crawler; cột cuối là \"Giữ\" hoặc \"Bỏ\".",
    ]
    INBOX.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    now = stamp.strftime("%Y-%m-%dT%H:%M:%S+07:00")
    row = {"id": tid, "channel": channel, "task": "muse_crawler", "title": title, "assigned_to": "muse",
           "status": "pending", "result_file": "", "created_at": now,
           "note": f"Tạo từ Tìm theo ảnh ({res['cache_key'][:10]}). Chạy: muse-batch.cmd run {path.name}",
           "source_ref": f"img-search:{res['cache_key']}"}
    with file_lock(QUEUE):
        cur = QUEUE.read_text(encoding="utf-8") if QUEUE.exists() else ""
        with QUEUE.open("a", encoding="utf-8") as fh:
            fh.write(("\n" if cur and not cur.endswith("\n") else "") + json.dumps(row, ensure_ascii=False) + "\n")
    return {"task_id": tid, "task_file": str(path), "run": f"muse-batch.cmd run {path.name}"}


# ---------------------------------------------------------------- main

def emit(obj: dict, code: int = 0) -> int:
    if JSON_MODE:
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    else:
        print_human(obj)
    return code


def pct(x: dict) -> str:
    p = x.get("percent")
    label = {"high": "Khớp rất cao", "mid": "Khá giống", "low": "Tham khảo"}.get(x.get("match", ""), "")
    return f"{'--' if p is None else p:>3}% {label:12}"


def print_human(r: dict):
    if r.get("message"):
        print(r["message"])
    for w in r.get("warnings", []):
        print(f"  ! {w}")
    kw = r.get("keywords") or {}
    for lang in ("zh", "en", "vi"):
        if kw.get(lang):
            print(f"  Từ khóa {lang}: {' | '.join(kw[lang])}")
    for v in r.get("video_links", [])[:15]:
        print(f"  {pct(v)} [{v['platform']}] {v['title'][:70]} — {v['url']}")
    for p in r.get("product_info", [])[:15]:
        print(f"  {pct(p)} [{p['marketplace']}] {p['title'][:70]} {p['price']} — {p['url']}")
    for d in r.get("downloads", []):
        print(f"  [tải] {d['status']}: {d.get('file') or d.get('reason') or ''} — {d['url']}")
        if d.get("clip_percent") is not None:
            print(f"        giống hình {d['clip_percent']}% (chấm trên 6 khung) | contact: {d.get('contact')}")
    if r.get("status_only"):
        for name, st in r["platforms"].items():
            print(f"  {sites.SITE_NAME[name]:12} {st['state']:16} {st['checked_at'] or 'chưa thử':20} {st['message']}")
    if r.get("muse_task"):
        print(f"  Task Muse: {r['muse_task']['task_file']} -> {r['muse_task']['run']}")


def main() -> int:
    global JSON_MODE
    ap = argparse.ArgumentParser(description="Tìm video & thông tin sản phẩm từ hình ảnh")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--image")
    src.add_argument("--image-url")
    src.add_argument("--product-code")
    src.add_argument("--from-cache", help="sha1 ảnh đã quét (cache_key)")
    ap.add_argument("--engine", choices=["auto", "lens", "taobao", "1688", "rednote", "xhs", "douyin", "web"], default="auto",
                    help="auto = mọi nguồn đang dùng được; xhs = rednote")
    ap.add_argument("--keyword", help="Từ khóa tiếng Trung cho Douyin/RedNote (mặc định tự rút)")
    ap.add_argument("--hint", default="", help='Mô tả dáng túi, vd "tote da hạt đen, mềm, nhún miệng"')
    ap.add_argument("--no-cut", action="store_true", help="Không tách nền (ảnh đã sẵn nền trắng)")
    ap.add_argument("--status", action="store_true", help="Xem phiên đăng nhập từng nguồn")
    ap.add_argument("--no-yt-search", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="Bỏ qua cache, quét lại")
    ap.add_argument("--download", action="store_true", help="Tải các link video tìm được (tối đa --max)")
    ap.add_argument("--download-url", action="append", default=[], help="Tải đúng link này (lặp được)")
    ap.add_argument("--max", type=int, default=2)
    ap.add_argument("--create-muse-task", action="store_true")
    ap.add_argument("--channel", default="kenh-xuong")
    ap.add_argument("--login", choices=[*sites.SITES, "xhs"])
    ap.add_argument("--login-minutes", type=int, default=10)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    JSON_MODE = args.json

    try:
        if args.engine == "xhs":
            args.engine = "rednote"
        if args.status:
            return emit({"ok": True, "status": "ok", "message": "Phiên từng nguồn:", "status_only": True, "platforms": sites.platform_states()})
        if args.login:
            br = Browser()
            try:
                return emit(sites.manual_login(br, "rednote" if args.login == "xhs" else args.login, args.login_minutes))
            finally:
                try:
                    br.close()
                except Exception:
                    pass
        if args.from_cache:
            if not re.fullmatch(r"[0-9a-f]{40}", args.from_cache):
                raise ValueError("cache_key không hợp lệ.")
            res = load_cache(args.from_cache)
            if not res:
                raise ValueError("Chưa có kết quả quét cho ảnh này. Quét ảnh trước.")
        else:
            res = search(args)
        if not res.get("ok") and not (args.download_url or args.download or args.create_muse_task):
            return emit(res, 2 if res.get("status") in ("captcha_blocked", "needs_login") else 1)

        if args.download or args.download_url:
            urls = list(args.download_url)
            if args.download and not urls:
                urls = [v["url"] for v in res.get("video_links", []) if v.get("kind") == "video"][: max(1, args.max)]
            links = {v["url"]: v for v in [*res.get("hidden_links", []), *res.get("video_links", [])]}
            res["downloads"] = []
            for u in urls:
                log(f"  Tải: {u}")
                res["downloads"].append(download_one(u, res["slug"], links.get(u, {}).get("title", ""), links.get(u), (res.get("image") or {}).get("clean_preview")))
        if args.create_muse_task:
            res["muse_task"] = create_muse_task(res, args.channel)
        return emit(res)
    except Blocked as e:
        return emit({"ok": False, "status": e.status, "message": e.message}, 2)
    except (ValueError, FileExistsError) as e:
        return emit({"ok": False, "status": "error", "message": str(e)}, 1)
    except Exception as e:  # noqa: BLE001
        return emit({"ok": False, "status": "error", "message": f"Lỗi không mong đợi: {e}"}, 1)


if __name__ == "__main__":
    sys.exit(main())
