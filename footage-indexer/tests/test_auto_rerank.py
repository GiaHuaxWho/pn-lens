"""--auto-rerank trigger rules and greedy --unique assignment (no ffmpeg, no network)."""

from types import SimpleNamespace

import pytest

from footage_indexer import cli
from footage_indexer.cli import RerankPolicy, _finish, assign_greedy, rerank_reason


def shot(sid, clip):
    return {"shot_id": sid, "clip_similarity": clip, "score": clip}


AUTO = RerankPolicy(auto=True, min_score=0.24, min_margin=0.015)


@pytest.mark.parametrize("scores, expected", [
    ([0.20, 0.10], "low_score"),            # top-1 below the floor
    ([0.30, 0.295, 0.2], "close_margin"),   # top1 - top2 = 0.005 < 0.015
    ([0.30, 0.25], None),                   # confident: no API call
    ([0.30], None),                         # single candidate: margin undefined
    ([], None),
])
def test_rerank_reason_auto(scores, expected):
    assert rerank_reason([shot(i, s) for i, s in enumerate(scores)], AUTO) == expected


def test_rerank_reason_manual_and_off():
    rs = [shot(1, 0.9), shot(2, 0.1)]
    assert rerank_reason(rs, RerankPolicy(manual=True)) == "manual"
    assert rerank_reason(rs, RerankPolicy()) is None
    assert rerank_reason([shot(1, None) | {"score": 0.5}], RerankPolicy(auto=True)) is None  # fts fallback


class FakeVision:
    def __init__(self, backend=None, error=None):
        self.backend, self.error, self.warned, self.calls = backend, error, False, 0

    def get(self):
        self.calls += 1
        return self.backend


@pytest.fixture
def fake_rerank(monkeypatch):
    calls = []

    def do_rerank(conn, query, results, backend, cfg, top):
        calls.append([r["shot_id"] for r in results])
        return list(reversed(results))[:top], {"rerank": True, "api_calls": 1}

    monkeypatch.setattr("footage_indexer.vision.rerank", do_rerank)
    return calls


CFG = SimpleNamespace(search=SimpleNamespace(rerank_top=16))


@pytest.mark.parametrize("scores, reason", [([0.20, 0.10], "low_score"), ([0.30, 0.29], "close_margin")])
def test_auto_rerank_triggers_one_call(fake_rerank, scores, reason):
    vision = FakeVision(backend=object())
    res = {"results": [shot(i, s) for i, s in enumerate(scores)], "notes": [], "api_calls": 0}
    res = _finish(None, CFG, res, "glue on leather edge", 1, AUTO, vision)
    assert res["reranked"] is True and res["rerank_reason"] == reason and res["api_calls"] == 1
    assert len(fake_rerank) == 1 and res["results"][0]["shot_id"] == 1  # reranked order used


def test_auto_rerank_skips_when_confident(fake_rerank):
    vision = FakeVision(backend=object())
    res = _finish(None, CFG, {"results": [shot(1, 0.31), shot(2, 0.25)], "notes": [], "api_calls": 0},
                  "q", 1, AUTO, vision)
    assert res["reranked"] is False and res["rerank_reason"] is None and res["api_calls"] == 0
    assert vision.calls == 0 and not fake_rerank and [r["shot_id"] for r in res["results"]] == [1]


def test_auto_rerank_without_key_warns_on_stderr(fake_rerank, capsys, monkeypatch):
    from rich.console import Console

    monkeypatch.setattr(cli, "err", Console(stderr=True, highlight=False))
    vision = FakeVision(error="no GEMINI_API_KEY configured")
    res = _finish(None, CFG, {"results": [shot(1, 0.1), shot(2, 0.05)], "notes": [], "api_calls": 0},
                  "q", 1, AUTO, vision)
    cap = capsys.readouterr()
    assert res["reranked"] is False and res["rerank_reason"] == "low_score" and res["count"] == 1
    assert "warning" in cap.err and "GEMINI_API_KEY" in cap.err and cap.out == ""
    assert any("skipped" in n for n in res["notes"]) and not fake_rerank


# ------------------------------------------------------------------ greedy --unique
def sequential(pools, tops):
    taken, out = set(), []
    for pool, k in zip(pools, tops):
        pick = [r["shot_id"] for r in pool if r["shot_id"] not in taken][:k]
        taken.update(pick)
        out.append(pick)
    return out


def test_greedy_keeps_specific_shot_for_later_beat():
    # beat 0 "hands working on leather" (generic) likes shot 7 a bit more than its other options,
    # beat 1 "round wheel blade cutting leather" really needs shot 7 (only good match).
    generic = [shot(7, 0.29), shot(3, 0.28), shot(4, 0.27)]
    specific = [shot(7, 0.33), shot(9, 0.18)]
    pools, tops = [generic, specific], [1, 1]
    assert sequential(pools, tops) == [[7], [9]]           # legacy: the early generic beat steals it
    assert assign_greedy(pools, tops) == [[3], [7]]        # greedy: both beats get a good shot


def test_greedy_tie_goes_to_most_constrained_beat_and_respects_tops():
    a = [shot(1, 0.30), shot(2, 0.29), shot(3, 0.28), shot(4, 0.27)]
    b = [shot(1, 0.30)]                                    # only one candidate -> wins the tie
    out = assign_greedy([a, b], [2, 1])
    assert out == [[2, 3], [1]]
    flat = [s for ids in out for s in ids]
    assert len(flat) == len(set(flat))


def test_greedy_leftover_beats_take_what_remains():
    a, b = [shot(1, 0.4), shot(2, 0.3)], [shot(1, 0.35), shot(2, 0.2)]
    assert assign_greedy([a, b], [1, 1]) == [[1], [2]]
    assert assign_greedy([a, b], [2, 2]) == [[1, 2], []]
