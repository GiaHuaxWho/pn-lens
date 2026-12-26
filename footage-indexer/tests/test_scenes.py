from footage_indexer.scenes import normalize_segments, orientation_of


def durs(segs):
    return [round(e - s, 3) for s, e in segs]


def test_no_cuts_single_shot():
    assert normalize_segments([], 8.0, 1.2, 15) == [(0.0, 8.0)]


def test_segments_cover_whole_video_contiguously():
    segs = normalize_segments([2.0, 2.3, 5.0, 9.7, 9.9], 12.0, 1.2, 15)
    assert segs[0][0] == 0.0 and segs[-1][1] == 12.0
    for (a, b), (c, d) in zip(segs, segs[1:]):
        assert b == c
    assert min(durs(segs)) >= 1.2


def test_flicker_merged_into_shorter_neighbour():
    # 0-3 | 3-3.3 (flicker) | 3.3-10  -> flicker joins the shorter neighbour (0-3)
    segs = normalize_segments([3.0, 3.3], 10.0, 1.2, 15)
    assert segs == [(0.0, 3.3), (3.3, 10.0)]


def test_leading_and_trailing_flicker():
    segs = normalize_segments([0.5, 9.6], 10.0, 1.2, 15)
    assert segs == [(0.0, 10.0)]


def test_long_shot_split_into_equal_parts():
    segs = normalize_segments([], 40.0, 1.2, 15)
    assert len(segs) == 3
    assert all(abs(d - 40 / 3) < 0.01 for d in durs(segs))
    assert segs[-1][1] == 40.0


def test_exact_multiple_not_oversplit():
    assert len(normalize_segments([], 30.0, 1.2, 15)) == 2


def test_video_shorter_than_min_kept():
    assert normalize_segments([], 0.8, 1.2, 15) == [(0.0, 0.8)]
    assert normalize_segments([], 0, 1.2, 15) == []


def test_out_of_range_cuts_ignored():
    assert normalize_segments([-1, 0, 5, 20], 10.0, 1.2, 15) == [(0.0, 5.0), (5.0, 10.0)]


def test_orientation():
    assert orientation_of(1080, 1920) == "vertical"
    assert orientation_of(1920, 1080) == "horizontal"
    assert orientation_of(1080, 1080) == "square"


# ---------------------------------------------------------------- ffmpeg select/showinfo parsing

SHOWINFO = """[Parsed_showinfo_2 @ 000001] config in time_base: 1/12800, frame_rate: 25/1
[Parsed_showinfo_2 @ 000001] n:   0 pts:  25600 pts_time:2       duration:    512 duration_time:0.04 fmt:yuv420p
[Parsed_showinfo_2 @ 000001] n:   1 pts:  51712 pts_time:4.04    duration:    512 duration_time:0.04 fmt:yuv420p
[Parsed_showinfo_2 @ 000001] n:   2 pts: 128000 pts_time:10.0000 duration:    512 duration_time:0.04 fmt:yuv420p
frame=    3 fps=0.0 q=-0.0 Lsize=N/A time=00:00:10.00"""


def test_parse_scene_times_from_showinfo():
    from footage_indexer.scenes import parse_scene_times

    assert parse_scene_times(SHOWINFO) == [2.0, 4.04, 10.0]
    assert parse_scene_times("no frames selected") == []


def test_scene_detect_cmd_is_downscaled_select():
    from footage_indexer.scenes import scene_detect_cmd

    cmd = scene_detect_cmd("in.mp4", 0.3, width=320)
    vf = cmd[cmd.index("-vf") + 1]
    assert vf.startswith("scale=320:-2") and "select='gt(scene,0.3)'" in vf and vf.endswith("showinfo")
    assert cmd[-3:] == ["-f", "null", "-"]


def test_detect_cuts_on_real_multiscene_video(scenes_video):
    from footage_indexer.scenes import detect_cuts

    cuts = detect_cuts(str(scenes_video), 0.3)
    for expected in (2.0, 4.0, 6.0, 8.0):  # frame-exact hard cuts
        assert any(abs(c - expected) < 0.05 for c in cuts), (expected, cuts)
