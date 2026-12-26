"""Text helpers: Vietnamese diacritic stripping, tokenization, FTS5 query building."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Iterable

_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)

# FTS5 reserved words that must never appear bare in a MATCH expression.
_FTS_RESERVED = {"and", "or", "not", "near"}


def strip_diacritics(text: str) -> str:
    """Remove Vietnamese (and other Latin) diacritics. 'đ'/'Đ' map to 'd'/'D'."""
    if not text:
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def normalize_vi(text: str) -> str:
    """Lowercase + diacritic-stripped + whitespace-collapsed form used for matching."""
    text = strip_diacritics(text or "").lower()
    return " ".join(_TOKEN_RE.findall(text))


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens (keeps diacritics)."""
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t]


def as_list(value) -> list[str]:
    """Accept a JSON string, list, comma-separated string or None and return list[str]."""
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        if value.startswith("["):
            try:
                return [str(v) for v in json.loads(value)]
            except json.JSONDecodeError:
                pass
        return [v.strip() for v in value.split(",") if v.strip()]
    return [str(v) for v in value]


def build_search_text(*parts: str | Iterable[str] | None) -> str:
    """Combine Vietnamese + English fields into one normalized string for FTS/LIKE matching."""
    chunks: list[str] = []
    for part in parts:
        if part is None:
            continue
        if isinstance(part, str):
            chunks.append(part)
        else:
            chunks.extend(str(p) for p in part)
    return normalize_vi(" ".join(chunks))


def fts_match_expression(query: str) -> str:
    """Build a safe FTS5 MATCH expression searching original + diacritic-stripped tokens.

    Every token is double-quoted (so punctuation / reserved words cannot break the
    query) and OR-joined so BM25 ranks shots matching more terms higher.
    Returns "" when the query has no usable tokens.
    """
    tokens: list[str] = []
    seen: set[str] = set()
    for tok in tokenize(query) + normalize_vi(query).split():
        if tok in seen or tok in _FTS_RESERVED:
            continue
        seen.add(tok)
        tokens.append(tok)
    return " OR ".join(f'"{t}"' for t in tokens)
