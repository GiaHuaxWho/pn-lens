import json
import shutil
import subprocess
from pathlib import Path

import pytest

from footage_indexer.db import bump_clip_version, connect, vec_to_blob
from footage_indexer.text_utils import build_search_text

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not on PATH")


def make_color_video(path: Path, colors=("red", "blue", "green"), seg=2.0, size="320x240", audio=True):
    """Solid color segments with hard cuts (+ optional sine audio)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for c in colors:
        cmd += ["-f", "lavfi", "-i", f"color=c={c}:s={size}:d={seg}:r=25"]
    total = seg * len(colors)
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={total}"]
    inputs = "".join(f"[{i}:v]" for i in range(len(colors)))
    cmd += ["-filter_complex", f"{inputs}concat=n={len(colors)}:v=1:a=0[v]", "-map", "[v]"]
    if audio:
        cmd += ["-map", f"{len(colors)}:a", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "25", str(path)]
    subprocess.run(cmd, check=True)
    return path


def make_testsrc_video(path: Path, duration=4, size="320x180"):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=size={size}:rate=25:duration={duration}", "-c:v", "libx264", "-pix_fmt",
                    "yuv420p", "-g", "50", str(path)], check=True)
    return path


def ffprobe_duration(path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(path)], capture_output=True, text=True, check=True).stdout
    return float(out.strip())


@pytest.fixture(scope="session")
def color_video(tmp_path_factory):
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg missing")
    return make_color_video(tmp_path_factory.mktemp("vid") / "colors.mp4")


@pytest.fixture(scope="session")
def testsrc_video(tmp_path_factory):
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg missing")
    return make_testsrc_video(tmp_path_factory.mktemp("vid") / "testsrc2.mp4")


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "footage.db")
    yield c
    c.close()


def make_scenes_video(path: Path, seg=2.0, size="320x240"):
    """Multi-scene synthetic clip: red, testsrc2 (busy, moving), blue, mandelbrot, green — hard cuts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size.split("x")
    srcs = [f"color=c=red:s={size}:d={seg}:r=25", f"testsrc2=s={size}:d={seg}:r=25",
            f"color=c=blue:s={size}:d={seg}:r=25", f"mandelbrot=s={size}:r=25,trim=duration={seg}",
            f"color=c=green:s={size}:d={seg}:r=25"]
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for s_ in srcs:
        cmd += ["-f", "lavfi", "-i", s_]
    inputs = "".join(f"[{i}:v]setsar=1,format=yuv420p[v{i}];" for i in range(len(srcs)))
    cmd += ["-filter_complex", inputs + "".join(f"[v{i}]" for i in range(len(srcs))) +
            f"concat=n={len(srcs)}:v=1:a=0[v]", "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-g", "25", str(path)]
    subprocess.run(cmd, check=True)
    return path


@pytest.fixture(scope="session")
def scenes_video(tmp_path_factory):
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg missing")
    return make_scenes_video(tmp_path_factory.mktemp("vid") / "scenes.mp4")


def add_video(conn, path="D:/fake/a.mp4", orientation="vertical", duration=30.0):
    cur = conn.execute(
        "INSERT INTO videos(file_path, file_hash, duration_sec, width, height, fps, orientation, has_audio, status)"
        " VALUES (?,?,?,?,?,?,?,1,'indexed')",
        (path, "h-" + path, duration, 1080, 1920, 30.0, orientation))
    return cur.lastrowid


def add_shot(conn, video_id, idx, *, desc_vi=None, desc_en=None, action="", subject="", tags_vi=(), tags_en=(),
             start=0.0, dur=4.0, shot_type=None, quality=None, text=False, watermark=False,
             embedding=None, model="mock:clip", status="indexed", sharpness=500.0, blurry=False,
             brightness="normal", motion=0.1, keyframe=None):
    cur = conn.execute(
        """INSERT INTO shots(video_id, shot_index, start_sec, end_sec, duration_sec, keyframe_path, sharpness_score,
           is_blurry, brightness, motion_score, description_vi, description_en, action, subject, shot_type,
           quality_score, has_text_overlay, has_watermark, tags_vi, tags_en, search_text_norm, clip_embedding,
           clip_model, status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (video_id, idx, start, start + dur, dur, keyframe, sharpness, int(blurry), brightness, motion,
         desc_vi, desc_en, action, subject, shot_type, quality, int(text), int(watermark),
         json.dumps(list(tags_vi), ensure_ascii=False) if desc_vi else None,
         json.dumps(list(tags_en)) if desc_vi else None,
         build_search_text(desc_vi, desc_en, action, subject, tags_vi, tags_en) if desc_vi else None,
         vec_to_blob(embedding) if embedding is not None else None, model if embedding is not None else None,
         status))
    bump_clip_version(conn)
    conn.commit()
    return cur.lastrowid
