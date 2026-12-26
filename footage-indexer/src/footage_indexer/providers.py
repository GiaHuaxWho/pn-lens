"""Vision API (Gemini key pool / OpenAI-compatible / mock) — used only by `search --rerank` and `tag-batch`.

Every request carries ONE numbered 4x4 grid image of up to 16 shots and returns JSON for each tile.
"""

from __future__ import annotations

import base64
import io
import json
import random
import re
import threading
import time
from typing import Any, Callable, Optional

import httpx
from pydantic import BaseModel, ValidationError, field_validator

from .config import FidxConfig, Secrets, Taxonomy
from .db import LIGHTINGS, SHOT_TYPES
from .text_utils import as_list

# ======================================================================= schema

_SHOT_TYPE_ALIASES = {
    "extreme close up": "macro", "extreme closeup": "macro", "ecu": "macro", "detail": "macro",
    "close up": "close_up", "closeup": "close_up", "cu": "close_up", "insert": "close_up",
    "medium shot": "medium", "mid": "medium", "mid shot": "medium", "medium close up": "medium",
    "wide shot": "wide", "long shot": "wide", "establishing": "wide", "full shot": "wide",
    "point of view": "pov", "first person": "pov", "broll": "b_roll", "b roll": "b_roll",
}
_LIGHT_ALIASES = {
    "daylight": "natural", "soft": "natural", "high key": "bright", "bright light": "bright",
    "low key": "moody", "dramatic": "moody", "cinematic": "moody", "golden": "warm",
    "golden hour": "warm", "tungsten": "warm", "night": "dark", "low light": "dark", "dim": "dark",
}


def _enum(value: Any, allowed: tuple[str, ...], aliases: dict[str, str]) -> str:
    v = " ".join(str(value or "").strip().lower().replace("-", " ").replace("_", " ").split())
    if v.replace(" ", "_") in allowed:
        return v.replace(" ", "_")
    if v in aliases:
        return aliases[v]
    for key, target in aliases.items():
        if key in v:
            return target
    raise ValueError(f"must be one of {allowed}, got {value!r}")


def _bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("true", "yes", "1", "co", "có")
    return bool(v)


class TileTags(BaseModel):
    """What the vision model returns for one numbered tile of a grid."""

    n: int
    description_vi: str
    description_en: str = ""
    action: str = ""
    subject: str = ""
    shot_type: Optional[str] = None
    lighting: Optional[str] = None
    quality_score: Optional[int] = None
    has_text_overlay: bool = False
    has_watermark: bool = False
    tags_vi: list[str] = []
    tags_en: list[str] = []
    match: Optional[float] = None  # rerank only: relevance to the query, 0-10

    @field_validator("n", mode="before")
    @classmethod
    def _n(cls, v):
        return int(str(v).strip("[] "))

    @field_validator("shot_type", mode="before")
    @classmethod
    def _st(cls, v):
        return None if v in (None, "") else _enum(v, SHOT_TYPES, _SHOT_TYPE_ALIASES)

    @field_validator("lighting", mode="before")
    @classmethod
    def _li(cls, v):
        return None if v in (None, "") else _enum(v, LIGHTINGS, _LIGHT_ALIASES)

    @field_validator("quality_score", mode="before")
    @classmethod
    def _q(cls, v):
        return None if v in (None, "") else int(min(5, max(1, round(float(v)))))

    @field_validator("match", mode="before")
    @classmethod
    def _m(cls, v):
        return None if v in (None, "") else float(min(10, max(0, float(v))))

    @field_validator("has_text_overlay", "has_watermark", mode="before")
    @classmethod
    def _b(cls, v):
        return _bool(v)

    @field_validator("tags_vi", "tags_en", mode="before")
    @classmethod
    def _tags(cls, v):
        out, seen = [], set()
        for t in as_list(v):
            t = t.strip().lstrip("#").strip().lower()
            if t and t not in seen:
                seen.add(t)
                out.append(t)
        return out[:12]

    @field_validator("description_vi", "description_en", "action", "subject", mode="before")
    @classmethod
    def _s(cls, v):
        return str(v or "").strip()


# ======================================================================= prompts

def _taxonomy_block(tax: Taxonomy) -> str:
    def bullets(items):
        return "\n".join(f"- {i}" for i in items)

    parts = [f"DOMAIN:\n{tax.domain.strip()}"]
    if tax.preferred_vocabulary:
        parts.append("PREFERRED VOCABULARY:\n" + "\n".join(
            f"- {lang}: {', '.join(words)}" for lang, words in tax.preferred_vocabulary.items()))
    if tax.actions:
        parts.append(f"ACTIONS TO NAME PRECISELY:\n{bullets(tax.actions)}")
    if tax.low_quality_criteria:
        parts.append(f"LOWER quality_score WHEN:\n{bullets(tax.low_quality_criteria)}")
    if tax.watermark_criteria:
        parts.append(f"has_watermark = true WHEN:\n{bullets(tax.watermark_criteria)}")
    if tax.text_overlay_criteria:
        parts.append(f"has_text_overlay = true WHEN:\n{bullets(tax.text_overlay_criteria)}")
    if tax.extra_instructions:
        parts.append(f"EXTRA:\n{tax.extra_instructions.strip()}")
    return "\n\n".join(parts)


GRID_RULES = (
    "The image is a grid of video keyframes. Each tile is ONE different shot, labelled with a red number "
    "[01], [02], ... in its top-left corner (the label is added by the tool: it is NOT a text overlay and "
    "NOT a watermark). Judge every tile independently.")


def tag_system_prompt(tax: Taxonomy) -> str:
    return "\n\n".join([
        "You are a meticulous footage logger for a short-form video editing team.", GRID_RULES,
        _taxonomy_block(tax),
        "FOR EACH TILE return an object:\n"
        '{"n": <tile number>, "description_vi": "1 câu tiếng Việt có dấu", "description_en": "1 English sentence", '
        '"action": "short verb phrase", "subject": "short noun phrase", '
        f'"shot_type": "{"|".join(SHOT_TYPES)}", "lighting": "{"|".join(LIGHTINGS)}", '
        '"quality_score": 1-5, "has_text_overlay": true|false, "has_watermark": true|false, '
        '"tags_vi": ["3-8 thẻ ngắn"], "tags_en": ["3-8 short tags"]}\n'
        "Write tile numbers as plain JSON integers (4, not 04).\n"
        'Return ONLY JSON: {"tiles": [ ... one object per tile ... ]}'])


def rerank_system_prompt(tax: Taxonomy) -> str:
    return "\n\n".join([
        "You help a video editor pick the best footage for an exact intent.", GRID_RULES,
        _taxonomy_block(tax),
        "FOR EACH TILE return an object:\n"
        '{"n": <tile number>, "match": 0-10 (how well it fits the intent), '
        '"description_vi": "1 câu tiếng Việt có dấu", "description_en": "1 English sentence", '
        f'"shot_type": "{"|".join(SHOT_TYPES)}", "quality_score": 1-5, '
        '"has_text_overlay": true|false, "has_watermark": true|false}\n'
        'Then "ranking": the tile numbers that genuinely fit the intent (match >= 6), best first.\n'
        "Write tile numbers as plain JSON integers (4, not 04).\n"
        'Return ONLY JSON: {"ranking": [..], "tiles": [ ... one object per tile ... ]}'])


def tag_user_prompt(n_tiles: int) -> str:
    return f"Tag all {n_tiles} tiles ([01]..[{n_tiles:02d}])."


def rerank_user_prompt(query: str, n_tiles: int) -> str:
    return (f"Editor's intent: \"{query}\"\nScore all {n_tiles} tiles ([01]..[{n_tiles:02d}]) against it, "
            "then rank the ones that fit.")


# ======================================================================= JSON repair

def _loads_lenient(t: str):
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        fixed = re.sub(r",\s*([}\]])", r"\1", t)                       # trailing commas
        fixed = re.sub(r"(?<=[{,])\s*'([^']+)'\s*:", r'"\1":', fixed)  # 'key':
        fixed = re.sub(r"([\[,:]\s*)0+(\d)", r"\1\2", fixed)            # 04 -> 4 (copied from [04] labels)
        return json.loads(fixed)


def extract_json_any(text: str):
    """Parse the JSON object/array in LLM output: strips code fences, prose and trailing commas."""
    if not text or not text.strip():
        raise ValueError("empty response")
    t = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if fence:
        t = fence.group(1).strip()
    starts = [i for i in (t.find("{"), t.find("[")) if i != -1]
    if not starts:
        raise ValueError("no JSON found")
    start = min(starts)
    end = t.rfind("}" if t[start] == "{" else "]")
    if end <= start:
        raise ValueError("unterminated JSON")
    return _loads_lenient(t[start:end + 1])


def parse_grid_answer(text: str, n_tiles: int) -> tuple[dict[int, TileTags], list[int], list[str]]:
    """-> ({tile_no: TileTags}, ranking, problems). Tiles that fail validation are reported, not raised."""
    data = extract_json_any(text)
    if isinstance(data, list):
        data = {"tiles": data}
    if not isinstance(data, dict):
        raise ValueError("answer is not a JSON object")
    tiles_raw = next((data[k] for k in ("tiles", "shots", "results", "items") if k in data), [])
    tiles: dict[int, TileTags] = {}
    problems: list[str] = []
    for item in tiles_raw if isinstance(tiles_raw, list) else []:
        if not isinstance(item, dict):
            continue
        if "n" not in item:
            for alt in ("tile", "shot", "id", "number"):
                if alt in item:
                    item = {**item, "n": item[alt]}
                    break
        try:
            t = TileTags.model_validate(item)
        except (ValidationError, ValueError) as exc:
            problems.append(f"tile {item.get('n')}: {str(exc).splitlines()[0][:120]}")
            continue
        if 1 <= t.n <= n_tiles and t.n not in tiles:
            tiles[t.n] = t
    ranking: list[int] = []
    for x in data.get("ranking") or []:
        try:
            v = int(str(x).strip("[] "))
        except ValueError:
            continue
        if 1 <= v <= n_tiles and v not in ranking:
            ranking.append(v)
    return tiles, ranking, problems


# ======================================================================= HTTP plumbing

class RateLimiter:
    """Thread-safe request spacing: at most `rpm` acquisitions per minute."""

    def __init__(self, rpm: float, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self._next = 0.0
        self._lock = threading.Lock()
        self._clock, self._sleep = clock, sleep

    def acquire(self) -> float:
        if not self.interval:
            return 0.0
        with self._lock:
            now = self._clock()
            wait = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval
        if wait:
            self._sleep(wait)
        return wait


class ProviderError(RuntimeError):
    """Permanent for this request (bad input / unusable answer)."""

    transient = False
    fatal = False


class TransientProviderError(ProviderError):
    """Overload / network: safe to retry later."""

    transient = True


class RateLimited(TransientProviderError):
    """HTTP 429 per-minute limit (rotate key or wait)."""

    def __init__(self, msg: str, retry_after: Optional[float] = None):
        super().__init__(msg)
        self.retry_after = retry_after


class QuotaExhausted(TransientProviderError):
    """Daily / hard quota used up (for this key+model, or everywhere when raised to the caller)."""

    fatal = True


class FatalProviderError(ProviderError):
    """Bad key / permission / model not found."""

    fatal = True

    def __init__(self, msg: str, status: int = 0):
        super().__init__(msg)
        self.status = status


_DAILY_MARKERS = ("perday", "per_day", "per day", "daily")


def is_daily_quota(body: str) -> bool:
    b = body.lower().replace("-", "")
    return any(m in b for m in _DAILY_MARKERS) and ("quota" in b or "resource_exhausted" in b)


class HttpClient:
    """One POST with classification of failures; retry policy lives in the callers."""

    def __init__(self, limiter: RateLimiter, timeout: float = 120,
                 transport: Optional[httpx.BaseTransport] = None):
        self.limiter = limiter
        self.client = httpx.Client(timeout=timeout, transport=transport)

    def post_json(self, url: str, payload: dict, headers: dict) -> dict:
        self.limiter.acquire()
        try:
            resp = self.client.post(url, json=payload, headers=headers)
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            raise TransientProviderError(f"{type(exc).__name__}: {exc}") from exc
        if resp.status_code < 300:
            try:
                return resp.json()
            except json.JSONDecodeError as exc:
                raise TransientProviderError(f"non-JSON response: {resp.text[:200]}") from exc
        body = resp.text[:600]
        msg = f"HTTP {resp.status_code}: {body}"
        if resp.status_code == 429:
            if is_daily_quota(body):
                raise QuotaExhausted(msg)
            ra = resp.headers.get("retry-after")
            try:
                ra_f = float(ra) if ra else None
            except ValueError:
                ra_f = None
            raise RateLimited(msg, ra_f)
        if resp.status_code in (401, 403, 404):
            raise FatalProviderError(msg, resp.status_code)
        if resp.status_code in (408, 409, 425) or resp.status_code >= 500:
            raise TransientProviderError(msg)
        raise ProviderError(msg)

    def close(self):
        self.client.close()


def encode_jpeg(img) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


# ======================================================================= backends

class _Backend:
    name = "backend"

    def complete(self, system: str, user: str, image_b64: str) -> str:  # pragma: no cover
        raise NotImplementedError


class GeminiBackend(_Backend):
    """Gemini with a KEY POOL (rotated on 429) and MODEL FALLBACK (on overload / quota / retired model)."""

    name = "gemini"

    def __init__(self, http: HttpClient, keys: list[str], models: list[str], base_url: str, *,
                 max_retries: int = 5, backoff_base: float = 2.0, backoff_max: float = 60.0,
                 sleep: Callable[[float], None] = time.sleep, log: Callable[[str], None] = lambda m: None):
        if not keys:
            raise ProviderError("no Gemini API key (set GEMINI_API_KEY or GEMINI_API_KEYS)")
        self.http, self.keys, self.models = http, list(keys), [m for m in models if m]
        self.base_url = base_url.rstrip("/")
        self.max_retries, self.backoff_base, self.backoff_max = max_retries, backoff_base, backoff_max
        self.sleep, self.log = sleep, log
        self._key_idx = 0
        self._dead_keys: set[int] = set()                 # invalid key (401/403)
        self._exhausted: set[tuple[int, str]] = set()     # (key, model) out of daily quota
        self._dead_models: set[str] = set()               # 404 / retired
        self._lock = threading.Lock()
        self.requests = 0
        self.rotations = 0

    def _live_keys(self, model: str) -> list[int]:
        return [i for i in range(len(self.keys)) if i not in self._dead_keys and (i, model) not in self._exhausted]

    def _payload(self, system: str, user: str, image_b64: str) -> dict:
        return {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"inline_data": {"mime_type": "image/jpeg",
                                                                          "data": image_b64}},
                                                         {"text": user}]}],
                "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}}

    def complete(self, system: str, user: str, image_b64: str) -> str:
        payload = self._payload(system, user, image_b64)
        last: Optional[Exception] = None
        for mi, model in enumerate(self.models):
            if model in self._dead_models:
                continue
            is_last_model = mi == len(self.models) - 1
            failures = 0
            while True:
                live = self._live_keys(model)
                if not live:
                    break  # every key is out of quota for this model -> next model
                with self._lock:
                    if self._key_idx not in live:
                        self._key_idx = live[0]
                    k = self._key_idx
                    self.requests += 1
                try:
                    data = self.http.post_json(f"{self.base_url}/models/{model}:generateContent", payload,
                                               {"x-goog-api-key": self.keys[k]})
                    return _gemini_text(data)
                except QuotaExhausted as exc:
                    self._exhausted.add((k, model))
                    self.log(f"[yellow]key #{k + 1} out of daily quota on {model}[/]")
                    last = exc
                except RateLimited as exc:
                    last = exc
                    failures += 1
                    if len(live) > 1:  # rotate to the next key right away
                        with self._lock:
                            self._key_idx = live[(live.index(k) + 1) % len(live)]
                            self.rotations += 1
                        self.log(f"[yellow]429 on key #{k + 1} → rotating to key #{self._key_idx + 1}[/]")
                        if failures % len(live):
                            continue
                    if failures > self.max_retries * max(1, len(live)):
                        break
                    self.sleep(exc.retry_after or self._backoff(failures // max(1, len(live))))
                except FatalProviderError as exc:
                    last = exc
                    if exc.status == 404:
                        self._dead_models.add(model)
                        self.log(f"[yellow]{model} not available — trying the next model[/]")
                        break
                    self._dead_keys.add(k)
                    self.log(f"[yellow]key #{k + 1} rejected ({exc.status}) — dropped from the pool[/]")
                except TransientProviderError as exc:  # 5xx / network / overload
                    last = exc
                    failures += 1
                    limit = self.max_retries if is_last_model else 2
                    if failures > limit:
                        self.log(f"[yellow]{model} overloaded — falling back[/]" if not is_last_model else "")
                        break
                    self.sleep(self._backoff(failures - 1))
        if self.keys and all(i in self._dead_keys for i in range(len(self.keys))):
            raise FatalProviderError(f"every Gemini key was rejected: {last}")
        if all(m in self._dead_models or not self._live_keys(m) for m in self.models):
            if any(not self._live_keys(m) for m in self.models if m not in self._dead_models):
                raise QuotaExhausted(f"every Gemini key/model is out of quota: {last}")
            raise FatalProviderError(f"no usable Gemini model: {last}")
        raise last if last else TransientProviderError("vision request failed")

    def _backoff(self, attempt: int) -> float:
        return min(self.backoff_max, self.backoff_base * (2 ** attempt)) + random.uniform(0, 0.25 * self.backoff_base)


def _gemini_text(data: dict) -> str:
    try:
        return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
    except (KeyError, IndexError, TypeError):
        reason = (data.get("promptFeedback") or {}).get("blockReason") or json.dumps(data)[:200]
        raise ProviderError(f"Gemini returned no content: {reason}")


class OpenAIBackend(_Backend):
    name = "openai"

    def __init__(self, http: HttpClient, api_key: str, models: list[str], base_url: str, json_mode: bool = True,
                 max_retries: int = 5, backoff_base: float = 2.0, sleep: Callable[[float], None] = time.sleep):
        self.http, self.api_key, self.models = http, api_key, [m for m in models if m]
        self.base_url, self.json_mode = base_url.rstrip("/"), json_mode
        self.max_retries, self.backoff_base, self.sleep = max_retries, backoff_base, sleep
        self.requests = 0

    def complete(self, system: str, user: str, image_b64: str) -> str:
        last: Optional[Exception] = None
        for model in self.models:
            payload: dict[str, Any] = {
                "model": model, "temperature": 0.2,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": [
                                 {"type": "text", "text": user},
                                 {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}]}]}
            if self.json_mode:
                payload["response_format"] = {"type": "json_object"}
            for attempt in range(self.max_retries + 1):
                self.requests += 1
                try:
                    data = self.http.post_json(f"{self.base_url}/chat/completions", payload,
                                               {"Authorization": f"Bearer {self.api_key}"})
                    return data["choices"][0]["message"]["content"] or ""
                except (KeyError, IndexError, TypeError):
                    raise ProviderError("unexpected chat completion response")
                except FatalProviderError as exc:
                    last = exc
                    break
                except (RateLimited, TransientProviderError) as exc:
                    last = exc
                    if isinstance(exc, QuotaExhausted) or attempt == self.max_retries:
                        break
                    self.sleep(getattr(exc, "retry_after", None) or self.backoff_base * 2 ** attempt)
        raise last if last else TransientProviderError("vision request failed")


class FallbackBackend(_Backend):
    """Primary (e.g. Gemini pool) -> secondary (OpenAI-compatible) once the primary is exhausted/unusable."""

    def __init__(self, primary: _Backend, secondary: _Backend, log: Callable[[str], None] = lambda m: None):
        self.primary, self.secondary, self.log = primary, secondary, log
        self.name = f"{primary.name}+{secondary.name}"
        self._use_secondary = False

    def complete(self, system: str, user: str, image_b64: str) -> str:
        if not self._use_secondary:
            try:
                return self.primary.complete(system, user, image_b64)
            except (QuotaExhausted, FatalProviderError) as exc:
                self.log(f"[yellow]{self.primary.name} unusable ({str(exc)[:100]}) — "
                         f"falling back to {self.secondary.name}[/]")
                self._use_secondary = True
        return self.secondary.complete(system, user, image_b64)


class MockBackend(_Backend):
    """Offline stand-in: describes each tile by its dominant colour (tests / smoke runs)."""

    name = "mock"
    COLORS = [("đỏ", "red", (220, 30, 30)), ("xanh lá", "green", (30, 180, 60)),
              ("xanh dương", "blue", (30, 60, 220)), ("vàng", "yellow", (230, 220, 40)),
              ("trắng", "white", (240, 240, 240)), ("đen", "black", (15, 15, 15)),
              ("tím", "purple", (140, 40, 170)), ("xám", "gray", (128, 128, 128))]

    def __init__(self):
        self.requests = 0
        self.last_image = None

    def complete(self, system: str, user: str, image_b64: str) -> str:
        from PIL import Image

        self.requests += 1
        n = int(re.search(r"\[01\]\.\.\[(\d+)\]", user).group(1))
        grid = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")
        self.last_image = grid
        cols = 4
        rows = (n + cols - 1) // cols
        cw, ch = grid.width / cols, grid.height / rows
        intent = re.search(r'intent: "([^"]*)"', user)
        tiles, scored = [], []
        for i in range(n):
            x, y = (i % cols) * cw, (i // cols) * ch
            cell = grid.crop((int(x + cw * 0.3), int(y + ch * 0.3), int(x + cw * 0.9), int(y + ch * 0.9)))
            rgb = cell.resize((1, 1), Image.BOX).getpixel((0, 0))
            vi, en, _ = min(self.COLORS, key=lambda c: sum((a - b) ** 2 for a, b in zip(c[2], rgb)))
            match = 9 if intent and en in intent.group(1).lower() else 1
            scored.append((match, i + 1))
            tiles.append({"n": i + 1, "match": match, "description_vi": f"Khung hình màu {vi}",
                          "description_en": f"A {en} frame", "action": "color fill", "subject": f"{en} background",
                          "shot_type": "wide", "lighting": "bright", "quality_score": 3,
                          "has_text_overlay": False, "has_watermark": en == "white",
                          "tags_vi": [f"màu {vi}"], "tags_en": [en]})
        ranking = [n_ for m, n_ in sorted(scored, key=lambda t: (-t[0], t[1])) if m >= 6]
        return json.dumps({"ranking": ranking, "tiles": tiles}, ensure_ascii=False)


# ======================================================================= factory

def build_vision(cfg: FidxConfig, secrets: Secrets, *, mock: bool = False, log: Callable[[str], None] = lambda m: None,
                 transport: Optional[httpx.BaseTransport] = None, sleep: Callable[[float], None] = time.sleep):
    pc = cfg.provider
    kind = "mock" if mock else pc.vision
    if kind == "mock":
        return MockBackend(), []
    clients = []

    def http():
        hc = HttpClient(RateLimiter(pc.rpm), timeout=pc.timeout_sec, transport=transport)
        clients.append(hc)
        return hc

    def openai():
        if not secrets.openai_api_key:
            raise ProviderError("OPENAI_API_KEY is not set")
        o = pc.openai
        return OpenAIBackend(http(), secrets.openai_api_key, [o.vision_model, *o.fallback_vision_models],
                             secrets.openai_base_url or o.base_url, o.json_mode, pc.max_retries,
                             pc.backoff_base_sec, sleep)

    if kind == "openai":
        return openai(), clients
    keys = secrets.gemini_keys
    if not keys:
        raise ProviderError("GEMINI_API_KEY / GEMINI_API_KEYS is not set (put it in .env), or use --mock-ai")
    g = pc.gemini
    backend: _Backend = GeminiBackend(http(), keys, [g.vision_model, *g.fallback_vision_models], g.base_url,
                                      max_retries=pc.max_retries, backoff_base=pc.backoff_base_sec,
                                      backoff_max=pc.backoff_max_sec, sleep=sleep, log=log)
    if pc.fallback_to_openai and secrets.openai_api_key:
        backend = FallbackBackend(backend, openai(), log)
    return backend, clients
