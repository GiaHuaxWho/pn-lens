"""Local CLIP (real ONNX model when cached) + stage-1 search: cosine, filters, cache, hybrid FTS."""

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from footage_indexer.clip import ClipModel, MockClip
from footage_indexer.db import cache_root, vec_to_blob
from footage_indexer.search import (SearchFilters, combine_scores, load_clip_matrix, normalize_bm25, search)

from conftest import add_shot, add_video

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = os.environ.get("FIDX_MODEL_DIR") or str(ROOT / ".models")
HAS_MODEL = Path(MODEL_DIR).is_dir() and any(Path(MODEL_DIR).iterdir())
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="CLIP ONNX model not cached (set FIDX_MODEL_DIR)")


@pytest.fixture(scope="module")
def clip():
    return ClipModel(cache_dir=MODEL_DIR)


def _scene(kind: str) -> Image.Image:
    im = Image.new("RGB", (224, 224), "white")
    d = ImageDraw.Draw(im)
    if kind == "red circle":
        d.ellipse([40, 40, 184, 184], fill=(220, 20, 20))
    elif kind == "blue square":
        d.rectangle([40, 40, 184, 184], fill=(20, 40, 220))
    elif kind == "night sky":
        im.paste((5, 5, 30), (0, 0, 224, 224))
        for x, y in [(30, 40), (90, 20), (150, 70), (200, 30), (60, 120), (180, 150)]:
            d.ellipse([x, y, x + 4, y + 4], fill="white")
    return im


@needs_model
def test_clip_onnx_embeddings_are_normalized_512d(clip):
    v = clip.embed_images([_scene("red circle"), _scene("blue square")])
    t = clip.embed_texts(["a red circle"])
    assert v.shape == (2, 512) and t.shape == (1, 512) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-4)


@needs_model
def test_clip_text_to_image_ranking(clip):
    kinds = ["red circle", "blue square", "night sky"]
    imgs = clip.embed_images([_scene(k) for k in kinds])
    for i, q in enumerate(["a red circle", "a blue square", "stars in a dark night sky"]):
        sims = imgs @ clip.embed_texts([q])[0]
        assert int(np.argmax(sims)) == i, (q, sims)


@needs_model
def test_search_with_real_clip_and_latency(conn, clip, tmp_path):
    v = add_video(conn)
    kinds = ["red circle", "blue square", "night sky"] * 30
    vecs = clip.embed_images([_scene(k) for k in kinds[:3]])
    for i, k in enumerate(kinds):
        add_shot(conn, v, i, start=i, dur=1, embedding=vecs[i % 3], model=clip.model_id)
    clip.embed_texts(["warm-up"])
    res = search(conn, "a blue square", SearchFilters(), clip=clip, top=5)
    assert res["mode_used"] == "clip" and all(r["shot_id"] % 3 == 2 for r in res["results"])
    assert res["timing_ms"]["vector_search"] < 50


def _mock_lib(conn):
    v = add_video(conn, orientation="vertical")
    h = add_video(conn, path="D:/fake/h.mp4", orientation="horizontal")
    clip = MockClip()
    rgb = lambda r, g, b: ClipModel._norm(np.array([[r, g, b, 0.05]]))[0]  # noqa: E731
    red = add_shot(conn, v, 0, embedding=rgb(1, 0, 0), dur=4, sharpness=900, motion=0.02)
    blue = add_shot(conn, v, 1, embedding=rgb(0, 0, 1), start=4, dur=8, sharpness=30, blurry=True, brightness="dark",
                    motion=0.4)
    red_h = add_shot(conn, h, 0, embedding=rgb(0.9, 0.1, 0), dur=2, sharpness=400, text=True,
                     desc_vi="Tia lửa đỏ khi mài", desc_en="red sparks", tags_vi=["tia lửa"])
    other_model = add_shot(conn, v, 2, embedding=rgb(1, 0, 0), model="fastembed:other", start=12)
    return clip, red, blue, red_h, other_model


def test_clip_search_mock_and_filters(conn):
    clip, red, blue, red_h, other = _mock_lib(conn)
    res = search(conn, "red", SearchFilters(), clip=clip, top=10)
    ids = [r["shot_id"] for r in res["results"]]
    assert ids[0] in (red, red_h) and blue == ids[-1] and other not in ids  # other CLIP model ignored
    assert res["results"][0]["clip_similarity"] > 0.9
    f = lambda **kw: [r["shot_id"] for r in search(conn, "red", SearchFilters(**kw), clip=clip)["results"]]  # noqa
    assert f(orientation="horizontal") == [red_h]
    assert blue not in f(min_sharpness=100) and blue not in f(no_blurry=True)
    assert f(brightness="dark") == [blue]
    assert f(max_motion=0.05) == [red] and f(min_sec=5) == [blue] and f(max_sec=2) == [red_h]
    assert red_h not in f(no_text=True)


def test_hybrid_fts_boost_and_vietnamese_note(conn):
    clip, red, blue, red_h, _ = _mock_lib(conn)
    res = search(conn, "red tia lửa", SearchFilters(), clip=clip)
    assert res["mode_used"] == "hybrid" and res["results"][0]["shot_id"] == red_h
    assert any("English" in n for n in res["notes"])
    assert search(conn, "tia lua", SearchFilters(), mode="fts")["results"][0]["shot_id"] == red_h


def test_exclude_recent_days_and_channel(conn):
    clip, red, blue, red_h, _ = _mock_lib(conn)
    conn.execute("INSERT INTO usage_log(shot_id, project_id, channel, used_at) VALUES (?, 'p', 'kenh-xuong', "
                 "strftime('%Y-%m-%dT%H:%M:%SZ','now'))", (red,))
    conn.execute("INSERT INTO usage_log(shot_id, project_id, channel, used_at) VALUES (?, 'p', 'kenh-nhan', "
                 "'2020-01-01T00:00:00Z')", (blue,))
    conn.commit()
    ids = lambda **kw: {r["shot_id"] for r in search(conn, "red", SearchFilters(**kw), clip=clip)["results"]}  # noqa
    assert red not in ids(exclude_recent_days=7) and blue in ids(exclude_recent_days=7)
    assert blue not in ids(exclude_channel="kenh-nhan") and red in ids(exclude_channel="kenh-nhan")
    assert red in ids(exclude_channel="kenh-nhan", exclude_recent_days=7)


def test_clip_matrix_cache_invalidates_on_change(conn):
    clip, red, *_ = _mock_lib(conn)
    ids, m = load_clip_matrix(conn, clip.model_id)
    assert len(ids) == 3 and (cache_root(conn) / "clip_matrix.npz").is_file()
    v = add_video(conn, path="D:/fake/new.mp4")
    new = add_shot(conn, v, 0, embedding=[0, 1, 0, 0.05])
    ids2, _ = load_clip_matrix(conn, clip.model_id)
    assert new in ids2 and len(ids2) == 4
    assert search(conn, "green", SearchFilters(), clip=clip)["results"][0]["shot_id"] == new


def test_empty_query_browses_and_failed_shots_hidden(conn):
    clip, red, blue, red_h, _ = _mock_lib(conn)
    v = add_video(conn, path="D:/fake/f.mp4")
    bad = add_shot(conn, v, 0, embedding=[1, 0, 0, 0], status="failed")
    res = search(conn, "", SearchFilters(), clip=clip)
    assert res["mode_used"] == "browse" and bad not in [r["shot_id"] for r in res["results"]]


def test_score_helpers():
    assert normalize_bm25({1: -4.0, 2: -2.0}) == {1: 1.0, 2: 0.5}
    s = combine_scores({1: 1.0, 2: 0.0}, {2: 1.0}, 0.8, 0.2)
    assert s[1] == pytest.approx(0.8) and s[2] == pytest.approx(0.2)
    assert combine_scores({1: 0.5}, {}, 0.8, 0.2) == {1: 0.5}
