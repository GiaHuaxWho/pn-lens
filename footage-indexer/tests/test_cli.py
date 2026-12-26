"""End-to-end smoke through the real CLI (subprocess) on a synthetic multi-scene video."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import ffprobe_duration, needs_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
pytestmark = needs_ffmpeg


def fidx(*args, cwd, check=True):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for k in ("GEMINI_API_KEY", "GEMINI_API_KEYS", "GOOGLE_API_KEY", "OPENAI_API_KEY", "FIDX_DB", "FIDX_CONFIG"):
        env.pop(k, None)
    proc = subprocess.run([sys.executable, "-m", "footage_indexer", *args], cwd=cwd, capture_output=True,
                          env=env, encoding="utf-8")
    if check:
        assert proc.returncode == 0, proc.stderr
    return proc


def j(proc):
    return json.loads(proc.stdout)  # stdout must be pure JSON (logs go to stderr)


@pytest.fixture(scope="module")
def workdir(tmp_path_factory, scenes_video):
    d = tmp_path_factory.mktemp("cli")
    (d / "footage").mkdir()
    shutil.copy(scenes_video, d / "footage" / "scenes.mp4")
    return d


def test_init_writes_templates(tmp_path):
    res = j(fidx("init", "--json", cwd=tmp_path))
    assert res["ok"] and len(res["written"]) == 2
    assert (tmp_path / "fidx.yaml").read_text(encoding="utf-8") == \
        (ROOT / "fidx.yaml.example").read_text(encoding="utf-8")
    assert "GEMINI_API_KEYS" in (tmp_path / ".env.example").read_text(encoding="utf-8")


def test_example_config_is_valid():
    import yaml

    from footage_indexer.config import FidxConfig

    cfg = FidxConfig.model_validate(yaml.safe_load((ROOT / "fidx.yaml.example").read_text(encoding="utf-8")))
    assert cfg.ingest.threshold == 0.3 and cfg.tag.shots_per_grid == 16 and cfg.taxonomy.actions


def test_legacy_v01_config_still_loads():
    from footage_indexer.config import FidxConfig

    cfg = FidxConfig.model_validate({"provider": {"embedding": "gemini", "concurrency": 4,
                                                  "gemini": {"embedding_model": "x"}},
                                     "ingest": {"threshold": 27.0, "sheet_max_size": 960}})
    assert cfg.ingest.threshold == 0.3


def test_full_pipeline_smoke(workdir):
    rep = j(fidx("ingest", "footage", "--db", "footage.db", "--mock-clip", "--json", cwd=workdir))
    assert rep["ok"] and rep["complete"] and rep["api_calls"] == 0
    assert rep["shots_created"] == 5 and rep["shots_embedded"] == 5   # no API key needed

    rep2 = j(fidx("ingest", "footage", "--db", "footage.db", "--mock-clip", "--json", cwd=workdir))
    assert rep2["skipped_complete"] == 1 and rep2["shots_created"] == 0

    res = j(fidx("search", "blue", "--db", "footage.db", "--mock-clip", "--json", cwd=workdir))
    assert res["ok"] and res["mode_used"] == "clip" and res["api_calls"] == 0
    top = res["results"][0]
    assert (top["start_sec"], top["end_sec"]) == (4.0, 6.0)
    for key in ("shot_id", "file_path", "start_sec", "end_sec", "duration_sec", "score", "clip_similarity",
                "keyframe_path", "sharpness_score", "is_blurry", "brightness", "motion_score", "usage_count"):
        assert key in top
    assert Path(top["keyframe_path"]).is_file()
    blue_id = top["shot_id"]

    rr = j(fidx("search", "green", "--db", "footage.db", "--mock-clip", "--rerank", "--mock-ai", "--top", "3",
                "--json", cwd=workdir))
    assert rr["rerank"] and rr["api_calls"] == 1 and rr["count"] == 3
    assert rr["results"][0]["rerank_fit"] and rr["results"][0]["description_vi"] == "Khung hình màu xanh lá"

    tb = j(fidx("tag-batch", "--db", "footage.db", "--mock-ai", "--json", cwd=workdir))
    assert tb["requests"] == 1 and tb["shots_tagged"] == 5 and tb["remaining_untagged"] == 0

    res = j(fidx("search", "màu đỏ", "--db", "footage.db", "--mode", "fts", "--json", cwd=workdir))
    assert res["results"][0]["start_sec"] == 0.0

    cut = j(fidx("cut", str(blue_id), "--out", "clips/blue.mp4", "--db", "footage.db", "--json", cwd=workdir))
    assert cut["ok"] and cut["start_sec"] == 4.0
    assert ffprobe_duration(cut["out"]) == pytest.approx(2.0, abs=0.1)

    mk = j(fidx("mark-used", str(blue_id), "--project", "p1", "--channel", "kenh-xuong", "--db", "footage.db",
                "--json", cwd=workdir))
    assert mk["marked"] == [blue_id]
    res = j(fidx("search", "blue", "--db", "footage.db", "--mock-clip", "--exclude-recent-days", "30", "--json",
                 cwd=workdir))
    assert blue_id not in [r["shot_id"] for r in res["results"]]

    st = j(fidx("stats", "--db", "footage.db", "--json", cwd=workdir))
    assert st["total_shots"] == 5 and st["clip_embedded"] == 5 and st["tagged_shots"] == 5
    assert st["usage_entries"] == 1 and st["total_footage_sec"] == pytest.approx(10.0, abs=0.1)

    pv = j(fidx("preview", "--db", "footage.db", "--out", "gallery.html", "--json", cwd=workdir))
    html = Path(pv["out"]).read_text(encoding="utf-8")
    assert pv["shots"] == 5 and html.count('class="card"') == 5 and ".fidx_cache/frames/" in html
    pv = j(fidx("preview", "--db", "footage.db", "--out", "g2.html", "--query", "red", "--inline", "--mock-clip",
                "--json", cwd=workdir))
    assert "data:image/jpeg;base64," in Path(pv["out"]).read_text(encoding="utf-8")

    show = j(fidx("show", str(blue_id), "--db", "footage.db", "--json", cwd=workdir))
    assert show["shot"]["usage_count"] == 1


def test_errors_are_json(workdir, tmp_path):
    p = fidx("search", "x", "--db", str(tmp_path / "missing.db"), "--json", cwd=workdir, check=False)
    assert p.returncode == 1 and j(p)["ok"] is False
    p = fidx("cut", "9999", "--out", "x.mp4", "--db", "footage.db", "--json", cwd=workdir, check=False)
    assert p.returncode == 1 and "not found" in j(p)["error"]
    p = fidx("tag-batch", "--db", "footage.db", "--json", cwd=tmp_path, check=False)  # no key
    assert p.returncode == 1 and "GEMINI_API_KEY" in j(p)["error"]
    p = fidx("ingest", "footage", "--threshold", "27", "--json", cwd=workdir, check=False)
    assert p.returncode == 1 and "between 0 and 1" in j(p)["error"]


def test_rerank_without_key_degrades_gracefully(workdir):
    res = j(fidx("search", "blue", "--db", "footage.db", "--mock-clip", "--rerank", "--top", "2", "--json",
                 cwd=workdir))
    assert res["ok"] and res["count"] == 2 and any("--rerank skipped" in n for n in res["notes"])


def test_search_batch_text_json_unique_and_rerank(workdir):
    fidx("ingest", "footage", "--db", "footage.db", "--mock-clip", "--json", cwd=workdir)
    (workdir / "q.txt").write_text("# beats\nred\nblue\n\ngreen\n", encoding="utf-8")
    res = j(fidx("search-batch", "q.txt", "--db", "footage.db", "--mock-clip", "--top", "1", "--json", cwd=workdir))
    assert res["ok"] and res["queries"] == 3 and res["api_calls"] == 0
    starts = [r["results"][0]["start_sec"] for r in res["results"]]
    assert starts == [0.0, 4.0, 8.0] and [r["id"] for r in res["results"]] == [0, 1, 2]

    items = [{"id": "hook", "query": "red", "top": 2},        # 5 shots in the library: 2 + 2 + 1
             {"id": "beat2", "query": "red", "top": 2},
             {"id": "pick", "query": "green", "rerank": True, "top": 2, "max-sec": 5}]
    (workdir / "q.json").write_text(json.dumps(items), encoding="utf-8")
    res = j(fidx("search-batch", "q.json", "--db", "footage.db", "--mock-clip", "--mock-ai", "--unique",
                 "--unique-strategy", "sequential", "--json", cwd=workdir))
    hook, beat2, pick = res["results"]
    ids1, ids2 = {r["shot_id"] for r in hook["results"]}, {r["shot_id"] for r in beat2["results"]}
    ids3 = {r["shot_id"] for r in pick["results"]}
    assert len(ids1) == 2 and len(ids3) == 1 and not (ids1 & ids2 or ids3 & (ids1 | ids2))  # --unique
    assert res["api_calls"] == 1 and pick["rerank"] and pick["id"] == "pick"
    assert all(r["duration_sec"] <= 5 for r in pick["results"])


def test_search_batch_stdin_jsonl_and_errors(workdir):
    fidx("ingest", "footage", "--db", "footage.db", "--mock-clip", "--json", cwd=workdir)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run([sys.executable, "-m", "footage_indexer", "search-batch", "-", "--db", "footage.db",
                           "--mock-clip", "--top", "2", "--json"], cwd=workdir, capture_output=True, env=env,
                          encoding="utf-8", input='{"query": "blue"}\n{"q": "red", "orientation": "vertical"}\n')
    res = json.loads(proc.stdout)
    assert res["queries"] == 2 and res["results"][0]["count"] == 2 and res["results"][1]["count"] == 0
    (workdir / "bad.json").write_text('[{"query": "x", "colour": "red"}]', encoding="utf-8")
    p = fidx("search-batch", "bad.json", "--db", "footage.db", "--json", cwd=workdir, check=False)
    assert p.returncode == 1 and "unknown key" in j(p)["error"]


def test_search_batch_greedy_unique_and_auto_rerank_fields(workdir):
    fidx("ingest", "footage", "--db", "footage.db", "--mock-clip", "--json", cwd=workdir)
    items = [{"id": "hook", "query": "red", "top": 2}, {"id": "beat2", "query": "red", "top": 2},
             {"id": "pick", "query": "green", "top": 2, "max-sec": 5}]
    (workdir / "qg.json").write_text(json.dumps(items), encoding="utf-8")
    res = j(fidx("search-batch", "qg.json", "--db", "footage.db", "--mock-clip", "--unique", "--auto-rerank",
                 "--rerank-min-score", "-1", "--rerank-min-margin", "-1", "--json", cwd=workdir))
    assert res["unique_strategy"] == "greedy" and res["api_calls"] == 0 and res["reranked"] == 0
    ids = [{r["shot_id"] for r in b["results"]} for b in res["results"]]
    assert sum(map(len, ids)) == 5 and len(set().union(*ids)) == 5  # 5 shots, each used once
    green = res["results"][2]["results"][0]
    assert green["start_sec"] == 8.0  # the green shot went to the green beat
    assert all(b["reranked"] is False and b["rerank_reason"] is None for b in res["results"])


def test_search_batch_accepts_balign_beats(workdir):
    fidx("ingest", "footage", "--db", "footage.db", "--mock-clip", "--json", cwd=workdir)
    beats = [{"id": "beat-01", "start_sec": 0.0, "end_sec": 1.5, "duration_sec": 1.5, "min_sec": 1.7,
              "text_vi": "Nhiều người nghĩ ví da thủ công chỉ khác ở giá tiền.", "query": "red"}]
    (workdir / "beats_draft.json").write_text(json.dumps(beats, ensure_ascii=False), encoding="utf-8")
    res = j(fidx("search-batch", "beats_draft.json", "--db", "footage.db", "--mock-clip", "--top", "1", "--json",
                 cwd=workdir))
    b = res["results"][0]
    assert b["id"] == "beat-01" and b["text_vi"].startswith("Nhiều") and b["end_sec"] == 1.5 and b["count"] == 1
    assert all(r["duration_sec"] >= 1.7 for r in b["results"])  # min_sec is still a real filter
