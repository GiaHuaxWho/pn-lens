"""Per-shot frames + local quality metrics (no API).

Fast path: `detect_and_sample` decodes each video ONCE — one branch finds cuts, the other samples
frames at a few fps. Each shot then takes its 25/50/75 % frames from those samples: the 50 % frame is
the keyframe (CLIP input, gallery, rerank grids), the 25/75 % pair measures motion.
`extract_shot_frames` (keyframe-seeking, one ffmpeg per shot) is the fallback for shots with no sample.
"""

from __future__ import annotations

import io
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

POSITIONS = (0.25, 0.50, 0.75)
METRIC_SIDE = 512  # metrics are computed at a fixed size so scores are comparable across resolutions


@dataclass
class ShotFrames:
    keyframe: Image.Image
    early: Image.Image
    late: Image.Image


@dataclass
class ShotMetrics:
    sharpness_score: float  # Laplacian variance of the keyframe (higher = sharper)
    is_blurry: bool
    brightness_value: float  # mean luma 0..255
    brightness: str          # dark | normal | bright
    motion_score: float      # mean abs pixel change 25% -> 75% of the shot, 0..1


def _grab_strip(video: str, times: list[float], ffmpeg: str, max_side: int) -> Image.Image:
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    for t in times:
        cmd += ["-ss", f"{max(t, 0):.3f}", "-i", video]
    scale = (f"scale='min({max_side},iw)':'min({max_side},ih)':force_original_aspect_ratio=decrease,"
             f"scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1")
    chains = [f"[{i}:v:0]trim=end_frame=1,{scale}[f{i}]" for i in range(len(times))]
    chains.append("".join(f"[f{i}]" for i in range(len(times))) + f"hstack=inputs={len(times)}[out]")
    cmd += ["-filter_complex", ";".join(chains), "-map", "[out]", "-frames:v", "1", "-an", "-sn",
            "-f", "image2pipe", "-vcodec", "png", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip()[-300:] or "no frame decoded")
    img = Image.open(io.BytesIO(proc.stdout))
    img.load()
    return img.convert("RGB")


def extract_shot_frames(video: str, start: float, end: float, ffmpeg: str = "ffmpeg",
                        max_side: int = 512) -> ShotFrames:
    dur = max(end - start, 0.04)
    times = [start + p * dur for p in POSITIONS]
    last = ""
    # near EOF a seek can land past the last decodable frame: retry slightly earlier
    for back in (0.0, 0.3, 1.0):
        try:
            strip = _grab_strip(video, [max(start, t - back) for t in times], ffmpeg, max_side)
            break
        except RuntimeError as exc:
            last = str(exc)
    else:
        raise RuntimeError(f"frame extraction failed for {start:.2f}-{end:.2f}s: {last}")
    w = strip.width // 3
    parts = [strip.crop((i * w, 0, (i + 1) * w, strip.height)) for i in range(3)]
    return ShotFrames(keyframe=parts[1], early=parts[0], late=parts[2])


def _gray(img: Image.Image, side: int) -> np.ndarray:
    a = np.asarray(img.convert("L"), dtype=np.uint8)
    h, w = a.shape
    s = side / max(h, w)
    if s != 1:
        a = cv2.resize(a, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return a


def compute_metrics(frames: ShotFrames, blur_threshold: float = 60.0) -> ShotMetrics:
    key = _gray(frames.keyframe, METRIC_SIDE)
    sharp = float(cv2.Laplacian(key, cv2.CV_64F).var())
    bright = float(key.mean())
    label = "dark" if bright < 60 else "bright" if bright > 185 else "normal"
    a = _gray(frames.early, 96).astype(np.float32)
    b = _gray(frames.late, 96).astype(np.float32)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    motion = float(np.abs(a - b).mean() / 255.0)
    return ShotMetrics(round(sharp, 2), sharp < blur_threshold, round(bright, 2), label, round(motion, 4))


def save_keyframe(img: Image.Image, path: str | Path, quality: int = 85) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "JPEG", quality=quality, optimize=True)
    return path


# ---------------------------------------------------------------- one decode per video (fast path)

def _fit(width: int, height: int, max_side: int) -> tuple[int, int]:
    s = min(1.0, max_side / max(width, height))
    return max(2, int(width * s) // 2 * 2), max(2, int(height * s) // 2 * 2)


def sample_fps_for(duration: float) -> float:
    """Frame-sample density for keyframes: dense for short clips, lighter for long ones."""
    return 4.0 if duration <= 180 else 2.0 if duration <= 900 else 1.0


def detect_and_sample(video: str, width: int, height: int, threshold: float, out_dir: str | Path,
                      ffmpeg: str = "ffmpeg", detect_width: int = 320, sample_fps: float = 4.0,
                      max_side: int = 512) -> tuple[list[float], list[tuple[float, Path]]]:
    """ONE decode of the video, two branches:
      [a] downscaled scene score -> frame-exact cut times (showinfo on stderr)
      [b] fps=sample_fps, <= max_side px JPEGs in out_dir -> keyframe / motion candidates
    Returns (cut_times, [(time, jpeg_path), ...]). Times are relative to the first frame."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = _fit(width, height, max_side)
    graph = (f"[0:v]split=2[a][b];"
             f"[a]scale={detect_width}:-2,select='gt(scene,{threshold})',showinfo,nullsink;"
             f"[b]fps={sample_fps}:round=near,scale={w}:{h}:flags=area,setsar=1[s]")
    cmd = [ffmpeg, "-hide_banner", "-nostats", "-y", "-i", video, "-an", "-sn", "-dn",
           "-filter_complex", graph, "-map", "[s]", "-q:v", "3", "-start_number", "0",
           str(out_dir / "%06d.jpg")]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"scene detection failed: {proc.stderr.strip()[-300:]}")
    from .scenes import parse_scene_times

    cuts = parse_scene_times(proc.stderr)  # absolute pts: callers subtract ProbeInfo.start_time
    grid = [(int(p.stem) / sample_fps, p) for p in sorted(out_dir.glob("*.jpg"))]
    return cuts, grid


def frames_from_samples(grid: list[tuple[float, Path]], start: float, end: float) -> Optional[ShotFrames]:
    """Pick 25/50/75 % frames of [start, end) from the sampled grid (nearest sample inside the shot)."""
    inside = [(t, p) for t, p in grid if start - 1e-3 <= t < end]
    if not inside:
        return None
    dur = end - start

    def nearest(frac: float) -> Image.Image:
        target = start + frac * dur
        _, p = min(inside, key=lambda tp: abs(tp[0] - target))
        with Image.open(p) as im:
            return im.convert("RGB")

    return ShotFrames(keyframe=nearest(0.50), early=nearest(0.25), late=nearest(0.75))
