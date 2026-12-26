"""On-demand physical clip extraction (`fidx cut`)."""

from __future__ import annotations

import functools
import subprocess
from pathlib import Path


@functools.lru_cache(maxsize=4)
def has_encoder(ffmpeg: str, name: str) -> bool:
    proc = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    return f" {name} " in proc.stdout


def build_cut_cmd(ffmpeg: str, src: str, out: str, start: float, duration: float,
                  mode: str = "fast", has_audio: bool = True, keep_audio: bool = True) -> list[str]:
    """mode: fast (libx264 ultrafast, frame accurate) | quality (libx264 slow) | nvenc | copy."""
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", src,
           "-t", f"{duration:.3f}", "-map", "0:v:0"]
    if has_audio and keep_audio:
        cmd += ["-map", "0:a:0?"]
    if mode == "copy":
        cmd += ["-c", "copy", "-avoid_negative_ts", "make_zero"]
    else:
        if mode == "nvenc":
            cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "19", "-b:v", "0"]
        elif mode == "quality":
            cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "16"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "18"]
        cmd += ["-pix_fmt", "yuv420p"]
        if has_audio and keep_audio:
            cmd += ["-c:a", "aac", "-b:a", "128k"]  # 192k hangs this ffmpeg build on leading digital silence
    if not (has_audio and keep_audio):
        cmd += ["-an"]
    cmd += ["-movflags", "+faststart", out]
    return cmd


def cut_clip(ffmpeg: str, src: str, out: str, start: float, end: float, *, pad: float = 0.0,
             video_duration: float | None = None, mode: str = "fast", has_audio: bool = True,
             keep_audio: bool = True) -> dict:
    if not Path(src).is_file():
        raise FileNotFoundError(f"source video missing: {src}")
    s = max(0.0, start - pad)
    e = end + pad
    if video_duration:
        e = min(e, video_duration)
    if mode == "nvenc" and not has_encoder(ffmpeg, "h264_nvenc"):
        mode = "fast"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cmd = build_cut_cmd(ffmpeg, src, out, s, e - s, mode, has_audio, keep_audio)
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 and mode == "nvenc":  # driver/GPU missing at runtime
        mode = "fast"
        cmd = build_cut_cmd(ffmpeg, src, out, s, e - s, mode, has_audio, keep_audio)
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg cut failed: {proc.stderr.strip()[-400:]}")
    return {"out": str(Path(out).resolve()), "start_sec": round(s, 3), "end_sec": round(e, 3),
            "duration_sec": round(e - s, 3), "mode": mode}
