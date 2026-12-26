import pytest
from conftest import ffprobe_duration, needs_ffmpeg

from footage_indexer.exporter import build_cut_cmd, cut_clip
from footage_indexer.scenes import probe

pytestmark = needs_ffmpeg


def test_probe_testsrc(testsrc_video):
    info = probe(str(testsrc_video))
    assert info.duration_sec == pytest.approx(4.0, abs=0.05)
    assert (info.width, info.height, info.orientation, info.has_audio) == (320, 180, "horizontal", False)
    assert info.fps == pytest.approx(25)


def test_cut_is_frame_accurate(testsrc_video, tmp_path):
    res = cut_clip("ffmpeg", str(testsrc_video), str(tmp_path / "c.mp4"), 1.0, 2.6, video_duration=4.0,
                   has_audio=False)
    assert res["mode"] == "fast"
    assert ffprobe_duration(tmp_path / "c.mp4") == pytest.approx(1.6, abs=0.05)


def test_cut_pad_clamped_to_video(testsrc_video, tmp_path):
    res = cut_clip("ffmpeg", str(testsrc_video), str(tmp_path / "c.mp4"), 0.2, 3.9, pad=0.5,
                   video_duration=4.0, has_audio=False)
    assert res["start_sec"] == 0.0 and res["end_sec"] == 4.0


def test_cut_with_audio_and_copy_mode(color_video, tmp_path):
    cut_clip("ffmpeg", str(color_video), str(tmp_path / "a.mp4"), 2.0, 4.0, video_duration=6.0)
    assert ffprobe_duration(tmp_path / "a.mp4") == pytest.approx(2.0, abs=0.1)
    res = cut_clip("ffmpeg", str(color_video), str(tmp_path / "b.mp4"), 2.0, 4.0, mode="copy")
    assert res["mode"] == "copy" and (tmp_path / "b.mp4").stat().st_size > 0


def test_cut_cmd_variants():
    cmd = build_cut_cmd("ffmpeg", "in.mp4", "o.mp4", 1, 2, "quality", has_audio=True)
    assert "slow" in cmd and "aac" in cmd
    cmd = build_cut_cmd("ffmpeg", "in.mp4", "o.mp4", 1, 2, "fast", has_audio=True, keep_audio=False)
    assert "-an" in cmd and "aac" not in cmd


def test_cut_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        cut_clip("ffmpeg", str(tmp_path / "nope.mp4"), str(tmp_path / "o.mp4"), 0, 1)
