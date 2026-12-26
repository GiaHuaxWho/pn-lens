"""Local ingest: parallel ffmpeg workers + CLIP batches, resumable, idempotent, zero API calls."""

import shutil
from pathlib import Path

import pytest
from conftest import make_color_video, needs_ffmpeg

from footage_indexer.clip import MockClip
from footage_indexer.config import FidxConfig
from footage_indexer.db import compute_stats, resolve_path
from footage_indexer.ingest import IngestOptions, run_ingest

pytestmark = needs_ffmpeg


@pytest.fixture
def folder(tmp_path, scenes_video, color_video):
    d = tmp_path / "footage"
    (d / "sub").mkdir(parents=True)
    shutil.copy(scenes_video, d / "scenes.mp4")
    shutil.copy(color_video, d / "sub" / "colors.mp4")
    (d / "notes.txt").write_text("not a video")
    return d


def ingest(conn, folder, clip=None, **kw):
    clip = clip or MockClip()
    opts = IngestOptions(**{"workers": 2, **kw})
    return run_ingest(conn, folder, FidxConfig(), opts, clip, "ffmpeg", "ffprobe"), clip


def test_first_ingest_indexes_everything_locally(conn, folder):
    rep, clip = ingest(conn, folder)
    assert rep.complete and rep.api_calls == 0 and rep.files_found == 2
    assert rep.shots_created == 8 and rep.shots_embedded == 8  # 5 scenes + 3 colours
    rows = conn.execute("SELECT s.*, v.file_path FROM shots s JOIN videos v ON v.id=s.video_id "
                        "ORDER BY v.file_path, shot_index").fetchall()
    for r in rows:
        assert r["status"] == "indexed" and r["clip_embedding"] and r["clip_model"] == "mock:clip"
        assert Path(resolve_path(conn, r["keyframe_path"])).is_file()
        assert r["sharpness_score"] is not None and r["brightness"] and r["motion_score"] is not None
    scenes = [r for r in rows if r["file_path"].endswith("scenes.mp4")]
    assert [(round(r["start_sec"], 1), round(r["end_sec"], 1)) for r in scenes] == \
        [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10)]
    busy, flat = scenes[1], scenes[0]  # testsrc2 vs solid red
    assert busy["sharpness_score"] > flat["sharpness_score"] and busy["motion_score"] > flat["motion_score"]
    assert not list((Path(conn.execute("PRAGMA database_list").fetchone()[2]).parent / ".fidx_cache").glob("v*_*"))


def test_reingest_is_idempotent_and_fast(conn, folder):
    ingest(conn, folder)
    ids = [r[0] for r in conn.execute("SELECT id FROM shots ORDER BY id")]
    rep, clip = ingest(conn, folder)
    assert rep.skipped_complete == 2 and rep.shots_created == 0 and clip.image_calls == 0
    assert [r[0] for r in conn.execute("SELECT id FROM shots ORDER BY id")] == ids


def test_interrupted_embedding_resumes_without_rescanning(conn, folder, monkeypatch):
    import footage_indexer.ingest as ing

    class Boom(MockClip):
        def embed_images(self, images):
            raise KeyboardInterrupt

    rep, _ = ingest(conn, folder, clip=Boom())
    assert rep.interrupted and not rep.complete
    assert conn.execute("SELECT COUNT(*) FROM shots WHERE status='pending'").fetchone()[0] > 0
    calls = []
    monkeypatch.setattr(ing, "_process_video", lambda *a: calls.append(a) or (_ for _ in ()).throw(AssertionError))
    rep2, _ = ingest(conn, folder)
    assert rep2.complete and rep2.shots_pending == 0 and calls == []  # keyframes reused: CLIP only


def test_clip_model_change_reembeds_only(conn, folder):
    ingest(conn, folder)

    class Other(MockClip):
        model_id = "mock:clip-v2"

    rep, clip = ingest(conn, folder, clip=Other())
    assert rep.shots_created == 0 and rep.shots_embedded == 8
    assert {r[0] for r in conn.execute("SELECT clip_model FROM shots")} == {"mock:clip-v2"}


def test_changed_and_relocated_files(conn, folder, tmp_path):
    ingest(conn, folder)
    make_color_video(folder / "sub" / "colors.mp4", colors=("white", "black"))  # content change
    shutil.move(folder / "scenes.mp4", folder / "sub" / "moved.mp4")              # relocation
    rep, _ = ingest(conn, folder)
    assert rep.videos_changed == 1 and rep.videos_relocated == 1 and rep.shots_created == 2
    assert compute_stats(conn)["total_shots"] == 7


def test_broken_file_fails_alone_and_retry(conn, folder):
    (folder / "broken.mp4").write_bytes(b"not really a video")
    rep, _ = ingest(conn, folder)
    assert rep.videos_failed == 1 and rep.shots_created == 8 and not rep.complete
    rep2, _ = ingest(conn, folder)
    assert rep2.skipped_complete == 3
    rep3, _ = ingest(conn, folder, retry_failed=True)
    assert rep3.videos_processed == 1 and rep3.videos_failed == 1


def test_force_resegments_and_ids_never_reused(conn, folder):
    ingest(conn, folder)
    old_max = conn.execute("SELECT MAX(id) FROM shots").fetchone()[0]
    rep, _ = ingest(conn, folder, force=True, max_shot=3.0, min_shot=1.5)
    assert rep.shots_created == 8
    assert conn.execute("SELECT MIN(id) FROM shots").fetchone()[0] > old_max


def test_limit_and_long_shot_split(conn, folder):
    rep, _ = ingest(conn, folder, limit=1)
    assert rep.videos_processed == 1
    rep, _ = ingest(conn, folder, min_shot=1.5, max_shot=3.0)
    assert rep.videos_processed == 1


def test_parallel_matches_serial(tmp_path, folder):
    from footage_indexer.db import connect

    out = []
    for w in (1, 4):
        c = connect(tmp_path / f"w{w}.db")
        run_ingest(c, folder, FidxConfig(), IngestOptions(workers=w), MockClip(), "ffmpeg", "ffprobe")
        out.append([tuple(r) for r in c.execute(
            "SELECT shot_index, round(start_sec,2), round(end_sec,2), brightness FROM shots ORDER BY video_id, shot_index")])
        c.close()
    assert sorted(out[0]) == sorted(out[1])
