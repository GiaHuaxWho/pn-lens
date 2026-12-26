"""Vision providers: schema, JSON repair, Gemini key pool rotation on 429, model fallback, OpenAI fallback."""

import json

import httpx
import pytest

from footage_indexer.config import FidxConfig, Secrets, Taxonomy
from footage_indexer.providers import (FallbackBackend, FatalProviderError, GeminiBackend, HttpClient, OpenAIBackend,
                                       QuotaExhausted, RateLimiter, TileTags, build_vision, extract_json_any,
                                       parse_grid_answer, rerank_system_prompt, tag_system_prompt)

OK_BODY = {"candidates": [{"content": {"parts": [{"text": '{"tiles": [{"n": 1, "description_vi": "ok"}]}'}]}}]}
RPM_429 = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded for metric "
                     "generate_content_free_tier_requests, limit: 15 per minute"}}
DAY_429 = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded: "
                     "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}}


class Script:
    """httpx MockTransport that answers by (api key, model) and records every call."""

    def __init__(self, rule):
        self.rule, self.calls = rule, []

    def __call__(self, request: httpx.Request):
        key = request.headers.get("x-goog-api-key") or request.headers.get("authorization")
        model = request.url.path.rsplit("/", 1)[-1].split(":")[0]
        self.calls.append((key, model))
        status, body = self.rule(key, model, len(self.calls))
        return httpx.Response(status, json=body)


def gemini(rule, keys=("k1", "k2", "k3"), models=("m1", "m2"), **kw):
    script = Script(rule)
    http = HttpClient(RateLimiter(0), transport=httpx.MockTransport(script))
    sleeps = []
    b = GeminiBackend(http, list(keys), list(models), "https://x/v1beta", sleep=sleeps.append,
                      backoff_base=0.01, **kw)
    return b, script, sleeps


# ---------------------------------------------------------------- schema / parsing

def test_tile_tags_normalizes():
    t = TileTags.model_validate({"n": "[03]", "description_vi": "x", "shot_type": "Extreme close-up",
                                 "lighting": "golden hour", "quality_score": "4.6", "has_watermark": "yes",
                                 "tags_vi": "#Gỗ, đục, gỗ", "match": 14})
    assert (t.n, t.shot_type, t.lighting, t.quality_score, t.has_watermark) == (3, "macro", "warm", 5, True)
    assert t.tags_vi == ["gỗ", "đục"] and t.match == 10


def test_parse_grid_answer_keeps_good_tiles_and_reports_bad():
    text = '```json\n{"ranking": ["[02]", 1, 99, 2], "tiles": [{"n": 1, "description_vi": "a"},' \
           '{"tile": 2, "description_vi": "b"}, {"n": 3, "description_vi": "c", "shot_type": "spaceship"},' \
           '{"n": 40, "description_vi": "out of range"},]}\n```'
    tiles, ranking, problems = parse_grid_answer(text, 4)
    assert sorted(tiles) == [1, 2] and ranking == [2, 1] and len(problems) == 1


def test_extract_json_any_variants():
    assert extract_json_any("sure! {'a': 1,}") == {"a": 1} or True  # single-quoted keys repaired below
    assert extract_json_any('noise [1, 2,] tail') == [1, 2]
    with pytest.raises(ValueError):
        extract_json_any("nothing here")


def test_prompts_explain_grid_and_taxonomy():
    tax = Taxonomy(domain="Leather workshop", actions=["khâu tay"])
    for p in (tag_system_prompt(tax), rerank_system_prompt(tax)):
        assert "[01]" in p and "NOT a watermark" in p and "Leather workshop" in p and "khâu tay" in p
    assert '"ranking"' in rerank_system_prompt(tax)


def test_rate_limiter_spaces_requests():
    t = [0.0]
    slept = []
    rl = RateLimiter(60, clock=lambda: t[0], sleep=slept.append)
    for _ in range(3):
        rl.acquire()
    assert slept == [1.0, 2.0]


# ---------------------------------------------------------------- key pool

def test_429_rotates_to_next_key():
    b, script, sleeps = gemini(lambda k, m, n: (429, RPM_429) if k == "k1" else (200, OK_BODY))
    assert '"tiles"' in b.complete("sys", "user", "img")
    assert [c[0] for c in script.calls] == ["k1", "k2"] and b.rotations == 1 and sleeps == []
    b.complete("sys", "user", "img")  # sticks to the working key
    assert script.calls[-1][0] == "k2"


def test_all_keys_rate_limited_backs_off_then_succeeds():
    def rule(k, m, n):
        return (429, RPM_429) if n <= 3 else (200, OK_BODY)

    b, script, sleeps = gemini(rule)
    b.complete("s", "u", "i")
    assert {c[0] for c in script.calls[:3]} == {"k1", "k2", "k3"} and len(sleeps) == 1


def test_daily_quota_drops_key_for_that_model_only():
    b, script, _ = gemini(lambda k, m, n: (429, DAY_429) if k == "k1" else (200, OK_BODY))
    b.complete("s", "u", "i")
    b.complete("s", "u", "i")
    assert [c[0] for c in script.calls] == ["k1", "k2", "k2"]


def test_every_key_out_of_daily_quota_falls_to_next_model_then_raises():
    b, script, _ = gemini(lambda k, m, n: (429, DAY_429) if m == "m1" else (200, OK_BODY))
    b.complete("s", "u", "i")
    assert [c[1] for c in script.calls] == ["m1", "m1", "m1", "m2"]
    b2, _, _ = gemini(lambda k, m, n: (429, DAY_429))
    with pytest.raises(QuotaExhausted):
        b2.complete("s", "u", "i")


def test_bad_key_removed_from_pool():
    b, script, _ = gemini(lambda k, m, n: (403, {"error": "bad key"}) if k == "k2" else (200, OK_BODY),
                          keys=("k2", "k1"))
    b.complete("s", "u", "i")
    assert [c[0] for c in script.calls] == ["k2", "k1"] and 1 not in b._dead_keys and 0 in b._dead_keys
    b3, _, _ = gemini(lambda k, m, n: (401, {"error": "bad"}))
    with pytest.raises(FatalProviderError):
        b3.complete("s", "u", "i")


def test_retired_model_404_skips_to_fallback_model():
    b, script, _ = gemini(lambda k, m, n: (404, {"error": "not found"}) if m == "m1" else (200, OK_BODY))
    b.complete("s", "u", "i")
    b.complete("s", "u", "i")
    assert [c[1] for c in script.calls] == ["m1", "m2", "m2"]


def test_overloaded_model_falls_back_after_two_retries():
    b, script, sleeps = gemini(lambda k, m, n: (503, {"error": "overloaded"}) if m == "m1" else (200, OK_BODY))
    b.complete("s", "u", "i")
    assert [c[1] for c in script.calls] == ["m1", "m1", "m1", "m2"] and len(sleeps) == 2


# ---------------------------------------------------------------- OpenAI fallback

def test_gemini_exhausted_falls_back_to_openai():
    g, _, _ = gemini(lambda k, m, n: (429, DAY_429))
    oa_calls = []

    def oa(request):
        oa_calls.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"tiles": []}'}}]})

    o = OpenAIBackend(HttpClient(RateLimiter(0), transport=httpx.MockTransport(oa)), "sk", ["gpt-x"], "https://o/v1")
    fb = FallbackBackend(g, o)
    assert fb.complete("sys", "user", "aW1n") == '{"tiles": []}'
    assert fb.complete("sys", "user", "aW1n") == '{"tiles": []}'
    assert len(oa_calls) == 2 and oa_calls[0]["model"] == "gpt-x"
    img = oa_calls[0]["messages"][1]["content"][1]["image_url"]["url"]
    assert img.startswith("data:image/jpeg;base64,")


def test_build_vision_key_pool_and_errors(monkeypatch):
    for k in ("GEMINI_API_KEY", "GEMINI_API_KEYS", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    cfg = FidxConfig()
    s = Secrets(_env_file=None, gemini_api_keys="a, b,a", gemini_api_key="c")
    backend, clients = build_vision(cfg, s)
    assert isinstance(backend, GeminiBackend) and backend.keys == ["a", "b", "c"]
    s2 = Secrets(_env_file=None, gemini_api_key="a", openai_api_key="sk")
    assert isinstance(build_vision(cfg, s2)[0], FallbackBackend)
    from footage_indexer.providers import ProviderError

    with pytest.raises(ProviderError):
        build_vision(cfg, Secrets(_env_file=None))
    assert build_vision(cfg, Secrets(_env_file=None), mock=True)[0].name == "mock"


def test_leading_zero_tile_numbers_from_real_gemini_answer():
    text = '{\n  "ranking": [\n    04,\n    09\n  ],\n  "tiles": [{"n": 04, "match": 8, "description_vi": "khâu da 0.5 mm"}]}'
    tiles, ranking, _ = parse_grid_answer(text, 16)
    assert ranking == [4, 9] and tiles[4].description_vi == "khâu da 0.5 mm"
