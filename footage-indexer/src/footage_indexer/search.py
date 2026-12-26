"""Stage-1 search: local CLIP text->image cosine (+ BM25 over cached text tags) with SQL hard filters.

The CLIP matrix of the whole library is cached in .fidx_cache/clip_matrix.npz and rebuilt only when
the index changes (meta.clip_version), so a query is one text embedding + one matrix-vector product.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .db import blob_to_vec, cache_root, clip_version, resolve_path, row_to_dict
from .text_utils import fts_match_expression

BM25_WEIGHTS = (2.0, 2.0, 1.5, 1.2, 1.5, 1.5, 1.0)
_VI_CHARS = re.compile(r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.I)


@dataclass
class SearchFilters:
    min_sec: Optional[float] = None
    max_sec: Optional[float] = None
    orientation: Optional[str] = None
    min_sharpness: Optional[float] = None
    no_blurry: bool = False
    brightness: Optional[str] = None
    min_motion: Optional[float] = None
    max_motion: Optional[float] = None
    # need text tags (rerank / tag-batch); untagged shots: unknown -> kept by no_text/no_watermark,
    # excluded by min_quality / shot_type
    no_text: bool = False
    no_watermark: bool = False
    min_quality: Optional[int] = None
    shot_type: Optional[str] = None
    exclude_channel: Optional[str] = None
    exclude_recent_days: Optional[float] = None
    video_id: Optional[int] = None
    exclude_ids: Optional[list[int]] = None  # search-batch --unique


def filter_sql(f: SearchFilters) -> tuple[str, list]:
    """WHERE clause (aliases s = shots, v = videos).

    Usage exclusion: --exclude-channel X -> drop shots ever used by X; --exclude-recent-days N -> drop
    shots used by ANY channel in the last N days; both -> drop shots used by X in the last N days.
    """
    where = ["s.status = 'indexed'"]
    args: list = []

    def add(cond: str, *vals):
        where.append(cond)
        args.extend(vals)

    if f.min_sec is not None:
        add("s.duration_sec >= ?", f.min_sec)
    if f.max_sec is not None:
        add("s.duration_sec <= ?", f.max_sec)
    if f.orientation:
        add("v.orientation = ?", f.orientation)
    if f.min_sharpness is not None:
        add("s.sharpness_score >= ?", f.min_sharpness)
    if f.no_blurry:
        add("IFNULL(s.is_blurry, 0) = 0")
    if f.brightness:
        add("s.brightness = ?", f.brightness)
    if f.min_motion is not None:
        add("s.motion_score >= ?", f.min_motion)
    if f.max_motion is not None:
        add("s.motion_score <= ?", f.max_motion)
    if f.no_text:
        add("IFNULL(s.has_text_overlay, 0) = 0")
    if f.no_watermark:
        add("IFNULL(s.has_watermark, 0) = 0")
    if f.min_quality is not None:
        add("s.quality_score >= ?", f.min_quality)
    if f.shot_type:
        add("s.shot_type = ?", f.shot_type)
    if f.video_id is not None:
        add("s.video_id = ?", f.video_id)
    if f.exclude_ids:
        add(f"s.id NOT IN ({','.join('?' * len(f.exclude_ids))})", *f.exclude_ids)
    if f.exclude_channel or f.exclude_recent_days is not None:
        cond = ["u.shot_id = s.id"]
        if f.exclude_channel:
            cond.append("u.channel = ?")
            args.append(f.exclude_channel)
        if f.exclude_recent_days is not None:
            cond.append("u.used_at >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?)")
            args.append(f"-{float(f.exclude_recent_days)} days")
        where.append(f"NOT EXISTS (SELECT 1 FROM usage_log u WHERE {' AND '.join(cond)})")
    return " AND ".join(where), args


# ---------------------------------------------------------------- CLIP matrix cache

def load_clip_matrix(conn: sqlite3.Connection, model_id: str) -> tuple[np.ndarray, np.ndarray]:
    """(ids int64[N], matrix float32[N, D]) for indexed shots embedded with model_id. Cached on disk."""
    path = cache_root(conn) / "clip_matrix.npz"
    ver = clip_version(conn)
    if path.is_file():
        try:
            z = np.load(path, allow_pickle=False)
            if int(z["version"]) == ver and str(z["model"]) == model_id:
                return z["ids"], z["matrix"]
        except (OSError, KeyError, ValueError):
            pass
    ids, blobs = [], []
    for r in conn.execute("SELECT id, clip_embedding FROM shots WHERE status='indexed' AND clip_model=? "
                          "AND clip_embedding IS NOT NULL ORDER BY id", (model_id,)):
        ids.append(r[0])
        blobs.append(r[1])
    if ids:
        dim = len(blobs[0]) // 4
        matrix = np.frombuffer(b"".join(b if len(b) == dim * 4 else bytes(dim * 4) for b in blobs),
                               dtype=np.float32).reshape(len(ids), dim)
    else:
        matrix = np.zeros((0, 1), np.float32)
    ids_arr = np.asarray(ids, dtype=np.int64)
    try:
        tmp = path.with_name("clip_matrix.tmp.npz")
        np.savez(tmp, ids=ids_arr, matrix=matrix, version=np.int64(ver), model=np.str_(model_id))
        tmp.replace(path)
    except OSError:
        pass
    return ids_arr, matrix


# ---------------------------------------------------------------- scoring

def normalize_bm25(raw: dict[int, float]) -> dict[int, float]:
    """bm25() is negative (more negative = better). Map to (0, 1], best match = 1."""
    if not raw:
        return {}
    pos = {k: -v for k, v in raw.items()}
    top = max(pos.values())
    if top <= 0:
        return {k: 1.0 for k in pos}
    return {k: max(v, 0.0) / top for k, v in pos.items()}


def normalize_clip(sims: dict[int, float]) -> dict[int, float]:
    """CLIP text-image cosines live in a narrow band (~0.15-0.35). Min-max them over the candidate set
    so they can be blended with BM25; the raw cosine is still reported separately."""
    if not sims:
        return {}
    vals = np.fromiter(sims.values(), dtype=np.float32)
    lo, hi = float(np.percentile(vals, 5)) if len(vals) > 20 else float(vals.min()), float(vals.max())
    if hi - lo < 1e-6:
        return {k: 1.0 for k in sims}
    return {k: float(min(1.0, max(0.0, (v - lo) / (hi - lo)))) for k, v in sims.items()}


def combine_scores(clip: dict[int, float], fts: dict[int, float], clip_weight: float,
                   fts_weight: float) -> dict[int, float]:
    """Weighted average of the available signals (a missing signal's weight is dropped)."""
    wc = clip_weight if clip else 0.0
    wf = fts_weight if fts else 0.0
    total = wc + wf
    if total == 0:
        return {}
    ids = set(clip) | set(fts)
    return {i: (wc * clip.get(i, 0.0) + wf * fts.get(i, 0.0)) / total for i in ids}


def _fts_scores(conn, query: str, where: str, args: list, limit: int = 500) -> dict[int, float]:
    expr = fts_match_expression(query)
    if not expr:
        return {}
    w = ", ".join(str(x) for x in BM25_WEIGHTS)
    sql = f"""SELECT s.id, bm25(shots_fts, {w}) AS r
              FROM shots_fts JOIN shots s ON s.id = shots_fts.rowid JOIN videos v ON v.id = s.video_id
              WHERE shots_fts MATCH ? AND {where} ORDER BY r LIMIT ?"""
    return {row["id"]: row["r"] for row in conn.execute(sql, [expr, *args, limit])}


RESULT_SQL = """
SELECT s.id AS shot_id, s.video_id, v.file_path, s.shot_index, s.start_sec, s.end_sec, s.duration_sec,
       s.keyframe_path, s.sharpness_score, s.is_blurry, s.brightness, s.brightness_value, s.motion_score,
       s.description_vi, s.description_en, s.action, s.subject, s.shot_type, s.lighting, s.quality_score,
       s.has_text_overlay, s.has_watermark, s.tags_vi, s.tags_en, s.tag_source,
       v.orientation, v.width, v.height, v.fps,
       (SELECT COUNT(*) FROM usage_log u WHERE u.shot_id = s.id) AS usage_count,
       (SELECT MAX(used_at) FROM usage_log u WHERE u.shot_id = s.id) AS last_used_at
FROM shots s JOIN videos v ON v.id = s.video_id
"""


def fetch_shots(conn: sqlite3.Connection, ids: list[int]) -> dict[int, dict]:
    out = {}
    for chunk in range(0, len(ids), 500):
        part = ids[chunk:chunk + 500]
        for r in conn.execute(f"{RESULT_SQL} WHERE s.id IN ({','.join('?' * len(part))})", part):
            d = row_to_dict(r)
            d["keyframe_path"] = resolve_path(conn, d["keyframe_path"])
            out[d["shot_id"]] = d
    return out


def search(conn: sqlite3.Connection, query: str, filters: SearchFilters, *, clip=None, top: int = 10,
           mode: str = "hybrid", clip_weight: float = 0.8, fts_weight: float = 0.2) -> dict:
    """mode: hybrid (CLIP + text tags) | clip | fts. Returns {"query","mode_used","count","notes","results",...}."""
    t0 = time.perf_counter()
    where, args = filter_sql(filters)
    notes: list[str] = []
    allowed = np.asarray([r[0] for r in conn.execute(
        f"SELECT s.id FROM shots s JOIN videos v ON v.id = s.video_id WHERE {where}", args)], dtype=np.int64)
    q = query.strip()
    clip_raw: dict[int, float] = {}
    fts_raw: dict[int, float] = {}
    t_embed = t_vec = 0.0

    if q and mode in ("hybrid", "clip"):
        if clip is None:
            notes.append("CLIP model unavailable; keyword search over cached tags only")
        else:
            if _VI_CHARS.search(q):
                notes.append("CLIP understands English best: pass a short English visual description "
                             "(Vietnamese still matches cached text tags)")
            ids, matrix = load_clip_matrix(conn, clip.model_id)
            if len(ids):
                t = time.perf_counter()
                qv = clip.embed_texts([q])[0].astype(np.float32)
                t_embed = time.perf_counter() - t
                t = time.perf_counter()
                mask = np.isin(ids, allowed)
                if mask.any():
                    sims = matrix[mask] @ qv
                    sub = ids[mask]
                    k = min(len(sub), max(top * 20, 200))
                    idx = np.argpartition(-sims, k - 1)[:k]
                    clip_raw = {int(sub[i]): float(sims[i]) for i in idx}
                t_vec = time.perf_counter() - t
            else:
                notes.append("no CLIP embeddings in this index yet (run fidx ingest)")
    if q and mode in ("hybrid", "fts"):
        fts_raw = _fts_scores(conn, q, where, args)

    clip_n, fts_n = normalize_clip(clip_raw), normalize_bm25(fts_raw)
    if clip_n or fts_n:
        scores = combine_scores(clip_n, fts_n, clip_weight, fts_weight)
        mode_used = "hybrid" if clip_n and fts_n else ("clip" if clip_n else "fts")
    elif not q:
        rows = conn.execute(f"""SELECT s.id FROM shots s JOIN videos v ON v.id = s.video_id WHERE {where}
                                ORDER BY IFNULL(s.quality_score, 0) DESC, s.sharpness_score DESC LIMIT ?""",
                            [*args, top])
        scores = {r[0]: 0.0 for r in rows}
        mode_used = "browse"
    else:
        scores, mode_used = {}, mode

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
    details = fetch_shots(conn, [i for i, _ in ranked])
    results = []
    for sid, sc in ranked:
        d = details.get(sid)
        if not d:
            continue
        d["score"] = round(sc, 4)
        d["clip_similarity"] = round(clip_raw[sid], 4) if sid in clip_raw else None
        d["score_fts"] = round(fts_n.get(sid, 0.0), 4)
        results.append(d)
    if mode_used == "browse":
        results.sort(key=lambda d: (-(d["quality_score"] or 0), -(d["sharpness_score"] or 0)))
    return {"query": query, "mode_used": mode_used, "count": len(results), "candidates": int(len(allowed)),
            "timing_ms": {"text_embed": round(t_embed * 1000, 1), "vector_search": round(t_vec * 1000, 2),
                          "total": round((time.perf_counter() - t0) * 1000, 1)},
            "notes": notes, "results": results}
