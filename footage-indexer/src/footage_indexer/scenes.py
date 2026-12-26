"""Probing (ffprobe) and shot segmentation (ffmpeg scene score + merge/split rules)."""

from __future__ import annotations

import json
import math
import re
import subprocess
from dataclasses import dataclass
from typing import Optional


@dataclass
class ProbeInfo:
    duration_sec: float
    width: int
    height: int
    fps: float
    orientation: str
    has_audio: bool
    start_time: float = 0.0  # container start offset; scene pts are shifted by it


def _parse_rate(rate: Optional[str]) -> float:
    if not rate or rate in ("0/0", "N/A"):
        return 0.0
    if "/" in rate:
        num, den = rate.split("/", 1)
        try:
            return float(num) / float(den) if float(den) else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate)
    except ValueError:
        return 0.0


def orientation_of(width: int, height: int) -> str:
    if not width or not height:
        return "horizontal"
    ratio = width / height
    if ratio > 1.05:
        return "horizontal"
    if ratio < 0.95:
        return "vertical"
    return "square"


def _rotation(stream: dict) -> int:
    rot = stream.get("tags", {}).get("rotate")
    for sd in stream.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = sd["rotation"]
    try:
        return int(float(rot or 0)) % 360
    except (TypeError, ValueError):
        return 0


def probe(path: str, ffprobe: str = "ffprobe") -> ProbeInfo:
    cmd = [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {proc.stderr.strip()[:300]}")
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not (s.get("disposition") or {}).get("attached_pic")), None)
    if video is None:
        raise RuntimeError("no video stream")
    width, height = int(video.get("width") or 0), int(video.get("height") or 0)
    if _rotation(video) in (90, 270):
        width, height = height, width
    fps = _parse_rate(video.get("avg_frame_rate")) or _parse_rate(video.get("r_frame_rate"))
    duration = float(data.get("format", {}).get("duration") or video.get("duration") or 0)
    if duration <= 0:
        raise RuntimeError("could not determine duration")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    try:
        start = float(data.get("format", {}).get("start_time") or 0)
    except ValueError:
        start = 0.0
    return ProbeInfo(round(duration, 3), width, height, round(fps, 3), orientation_of(width, height), has_audio,
                     max(0.0, start))


SCENE_TIME_RE = re.compile(r"pts_time:\s*([0-9]+(?:\.[0-9]+)?)")


def parse_scene_times(stderr: str) -> list[float]:
    """Parse `pts_time` values printed by ffmpeg's showinfo filter."""
    return [float(m) for m in SCENE_TIME_RE.findall(stderr)]


def scene_detect_cmd(path: str, threshold: float, ffmpeg: str = "ffmpeg", width: int = 320) -> list[str]:
    """Downscaled scene detection. All frames are kept (no fps filter): decoding dominates the cost,
    so sampling saves almost nothing, while full rate keeps cut points frame-exact."""
    return [ffmpeg, "-hide_banner", "-nostats", "-i", path, "-an", "-sn", "-dn",
            "-vf", f"scale={width}:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"]


def detect_cuts(path: str, threshold: float = 0.3, ffmpeg: str = "ffmpeg", width: int = 320) -> list[float]:
    """Return interior cut timestamps (seconds) using ffmpeg's scene score."""
    proc = subprocess.run(scene_detect_cmd(path, threshold, ffmpeg, width), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"scene detection failed: {proc.stderr.strip()[-300:]}")
    return parse_scene_times(proc.stderr)


def normalize_segments(cuts: list[float], duration: float, min_shot: float, max_shot: float) -> list[tuple[float, float]]:
    """Turn cut points into usable shots.

    1. Build [start, end) segments from the cut points.
    2. Merge segments shorter than ``min_shot`` into a neighbour (the shorter neighbour,
       so merged shots stay compact). A video shorter than min_shot stays one shot.
    3. Split segments longer than ``max_shot`` into equal parts no longer than max_shot.
    """
    if duration <= 0:
        return []
    points = sorted({round(c, 3) for c in cuts if 0 < c < duration})
    bounds = [0.0, *points, round(duration, 3)]
    segs = [[bounds[i], bounds[i + 1]] for i in range(len(bounds) - 1) if bounds[i + 1] > bounds[i]]

    while len(segs) > 1:
        lengths = [e - s for s, e in segs]
        i = min(range(len(segs)), key=lambda k: lengths[k])
        if lengths[i] >= min_shot:
            break
        if i == 0:
            j = 1
        elif i == len(segs) - 1:
            j = i - 1
        else:
            j = i - 1 if lengths[i - 1] <= lengths[i + 1] else i + 1
        lo, hi = min(i, j), max(i, j)
        segs[lo] = [segs[lo][0], segs[hi][1]]
        del segs[hi]

    out: list[tuple[float, float]] = []
    for s, e in segs:
        length = e - s
        n = max(1, math.ceil(length / max_shot - 1e-9))
        step = length / n
        for k in range(n):
            a = s + k * step
            b = e if k == n - 1 else s + (k + 1) * step
            out.append((round(a, 3), round(b, 3)))
    return out
