"""Keyframes + local OpenCV metrics (sharpness / brightness / motion) + single-decode sampling."""

import numpy as np
import pytest
from conftest import needs_ffmpeg
from PIL import Image, ImageDraw, ImageFilter

from footage_indexer.frames import (ShotFrames, compute_metrics, detect_and_sample, extract_shot_frames,
                                    frames_from_samples)
from footage_indexer.scenes import normalize_segments, probe


def _checker(size=256, cell=16, shift=0):
    im = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(im)
    for y in range(0, size, cell):
        for x in range(0, size, cell):
            if ((x + shift) // cell + y // cell) % 2:
                d.rectangle([x, y, x + cell - 1, y + cell - 1], fill="black")
    return im


def test_sharpness_separates_sharp_from_blurry():
    sharp = _checker()
    blurry = sharp.filter(ImageFilter.GaussianBlur(8))
    m_sharp = compute_metrics(ShotFrames(sharp, sharp, sharp), blur_threshold=60)
    m_blur = compute_metrics(ShotFrames(blurry, blurry, blurry), blur_threshold=60)
    assert m_sharp.sharpness_score > 10 * m_blur.sharpness_score
    assert not m_sharp.is_blurry and m_blur.is_blurry


def test_brightness_labels():
    def label(v):
        im = Image.new("RGB", (64, 64), (v, v, v))
        return compute_metrics(ShotFrames(im, im, im)).brightness

    assert (label(20), label(128), label(240)) == ("dark", "normal", "bright")


def test_motion_static_vs_moving():
    a = _checker()
    static = compute_metrics(ShotFrames(a, a, a)).motion_score
    moving = compute_metrics(ShotFrames(a, a, _checker(shift=16))).motion_score
    assert static == pytest.approx(0, abs=1e-3) and moving > 0.2


@needs_ffmpeg
def test_detect_and_sample_single_decode(scenes_video, tmp_path):
    info = probe(str(scenes_video))
    cuts, grid = detect_and_sample(str(scenes_video), info.width, info.height, 0.3, tmp_path, sample_fps=4)
    assert len(cuts) >= 4
    assert len(grid) == pytest.approx(40, abs=2)  # 10 s at 4 fps
    segs = normalize_segments(cuts, info.duration_sec, 1.5, 12)
    assert len(segs) == 5
    colors = []
    for s, e in segs:
        fr = frames_from_samples(grid, s, e)
        assert fr is not None
        colors.append(np.asarray(fr.keyframe.convert("RGB"), float).reshape(-1, 3).mean(0))
    assert colors[0][0] > 180 and colors[0][1] < 60        # red
    assert colors[2][2] > 180 and colors[2][0] < 60        # blue
    assert colors[4][1] > 100 and colors[4][0] < 60        # green


@needs_ffmpeg
def test_seek_fallback_frames(scenes_video):
    fr = extract_shot_frames(str(scenes_video), 4.0, 6.0, max_side=128)
    assert max(fr.keyframe.size) <= 128
    r, g, b = np.asarray(fr.keyframe, float).reshape(-1, 3).mean(0)
    assert b > 180 and r < 60
