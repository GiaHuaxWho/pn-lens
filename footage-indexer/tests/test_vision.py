"""search --rerank and tag-batch: one 4x4 grid per request, answers cached on shot rows."""

import json

from PIL import Image

from footage_indexer.config import FidxConfig
from footage_indexer.providers import MockBackend, QuotaExhausted
from footage_indexer.search import SearchFilters, search
from footage_indexer.vision import rerank, tag_batch

from conftest import add_shot, add_video

COLORS = {"red": (220, 30, 30), "green": (30, 180, 60), "blue": (30, 60, 220), "yellow": (230, 220, 40)}


def _lib(conn, tmp_path, n=20):
    v = add_video(conn)
    ids = []
    names = list(COLORS)
    for i in range(n):
        p = tmp_path / f"k{i}.jpg"
        Image.new("RGB", (90, 160), COLORS[names[i % 4]]).save(p)
        ids.append(add_shot(conn, v, i, keyframe=str(p), start=i * 2.0, dur=2.0, embedding=[1, i, 0, 0]))
    return ids


def test_rerank_one_call_reorders_and_caches(conn, tmp_path):
    ids = _lib(conn, tmp_path)
    stage1 = search(conn, "", SearchFilters(), top=16)["results"]
    backend = MockBackend()
    out, info = rerank(conn, "a blue frame", stage1, backend, FidxConfig(), top=5)
    assert backend.requests == 1 and info["api_calls"] == 1 and info["rerank_pool"] == 16
    assert all(r["rerank_fit"] for r in out[:4]) and {r["shot_id"] for r in out[:4]} <= set(ids[2::4])
    assert out[0]["rerank_match"] == 9 and out[0]["description_vi"] == "Khung hình màu xanh dương"
    row = conn.execute("SELECT description_vi, tag_source, has_watermark FROM shots WHERE id=?",
                       (out[0]["shot_id"],)).fetchone()
    assert row["description_vi"] == "Khung hình màu xanh dương" and row["tag_source"] == "rerank"
    # cached text now feeds FTS
    assert search(conn, "duong", SearchFilters(), mode="fts")["count"] == 4


def test_rerank_failure_keeps_stage1_order(conn, tmp_path):
    _lib(conn, tmp_path)
    stage1 = search(conn, "", SearchFilters(), top=16)["results"]

    class Broken:
        def complete(self, *a):
            return "I cannot help with that"

    out, info = rerank(conn, "x", stage1, Broken(), FidxConfig(), top=3)
    assert [r["shot_id"] for r in out] == [r["shot_id"] for r in stage1[:3]] and "rerank_error" in info


def test_tag_batch_16_per_call_and_resumes(conn, tmp_path):
    ids = _lib(conn, tmp_path, n=20)
    backend = MockBackend()
    rep = tag_batch(conn, backend, FidxConfig(), limit=160)
    assert rep.requests == 2 and rep.shots_tagged == 20 and rep.remaining_untagged == 0
    assert backend.last_image.size[0] > backend.last_image.size[1]  # last grid: 4 tiles in one row
    r = conn.execute("SELECT tags_vi, tag_source, search_text_norm FROM shots WHERE id=?", (ids[0],)).fetchone()
    assert json.loads(r["tags_vi"]) == ["màu đỏ"] and r["tag_source"] == "tag-batch" and "mau do" in r["search_text_norm"]
    assert tag_batch(conn, backend, FidxConfig(), limit=160).requests == 0  # nothing left


def test_tag_batch_missing_tiles_stay_untagged_and_quota_stops(conn, tmp_path):
    _lib(conn, tmp_path, n=40)

    class Partial:
        calls = 0

        def complete(self, system, user, image):
            Partial.calls += 1
            if Partial.calls == 2:
                raise QuotaExhausted("daily quota")
            return json.dumps({"tiles": [{"n": i, "description_vi": "x"} for i in range(1, 11)]})

    rep = tag_batch(conn, Partial(), FidxConfig(), limit=160)
    assert rep.shots_tagged == 10 and rep.shots_missing == 6 and "QuotaExhausted" in rep.stopped_reason
    assert rep.remaining_untagged == 30


def test_rerank_does_not_wipe_tag_batch_tags(conn, tmp_path):
    ids = _lib(conn, tmp_path, n=16)
    tag_batch(conn, MockBackend(), FidxConfig(), limit=16)
    stage1 = search(conn, "", SearchFilters(), top=16)["results"]
    rerank(conn, "a red frame", stage1, MockBackend(), FidxConfig(), top=16)
    r = conn.execute("SELECT tags_vi, action, tag_source FROM shots WHERE id=?", (ids[0],)).fetchone()
    assert json.loads(r["tags_vi"]) == ["màu đỏ"] and r["action"] == "color fill" and r["tag_source"] == "tag-batch"
