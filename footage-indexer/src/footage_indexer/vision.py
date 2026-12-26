"""Stage-2 vision (cloud, optional): `search --rerank` and `tag-batch`.

Both send ONE numbered 4x4 grid of keyframes per request, so 16 shots cost 1 API call.
Whatever the model says about a tile is cached on the shot row (descriptions, flags, tags) and feeds
FTS + hard filters (--no-text, --no-watermark, --min-quality) from then on.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .config import FidxConfig
from .db import now_iso, resolve_path
from .grid import make_grid
from .providers import (FatalProviderError, ProviderError, QuotaExhausted, TileTags, encode_jpeg, parse_grid_answer,
                        rerank_system_prompt, rerank_user_prompt, tag_system_prompt, tag_user_prompt)
from .text_utils import build_search_text


def write_tile_tags(conn: sqlite3.Connection, shot_id: int, t: TileTags, source: str) -> None:
    """Cache a tile's answer on the shot. A rerank answer (no tags/action) never wipes richer tag-batch data."""
    cur = conn.execute("SELECT description_vi, description_en, action, subject, shot_type, lighting, quality_score, "
                       "tags_vi, tags_en, tag_source FROM shots WHERE id=?", (shot_id,)).fetchone()
    if cur is None:
        return
    keep = dict(cur)
    tags_vi = t.tags_vi or (json.loads(keep["tags_vi"]) if keep["tags_vi"] else [])
    tags_en = t.tags_en or (json.loads(keep["tags_en"]) if keep["tags_en"] else [])
    action = t.action or keep["action"] or ""
    subject = t.subject or keep["subject"] or ""
    desc_vi = t.description_vi or keep["description_vi"] or ""
    desc_en = t.description_en or keep["description_en"] or ""
    src = source if keep["tag_source"] in (None, source) or source == "tag-batch" else keep["tag_source"]
    conn.execute(
        """UPDATE shots SET description_vi=?, description_en=?, action=?, subject=?, shot_type=?, lighting=?,
               quality_score=?, has_text_overlay=?, has_watermark=?, tags_vi=?, tags_en=?, search_text_norm=?,
               tag_source=?, tagged_at=?, updated_at=? WHERE id=?""",
        (desc_vi, desc_en, action, subject, t.shot_type or keep["shot_type"], t.lighting or keep["lighting"],
         t.quality_score if t.quality_score is not None else keep["quality_score"],
         int(t.has_text_overlay), int(t.has_watermark),
         json.dumps(tags_vi, ensure_ascii=False), json.dumps(tags_en, ensure_ascii=False),
         build_search_text(desc_vi, desc_en, action, subject, tags_vi, tags_en),
         src, now_iso(), now_iso(), shot_id))


def _grid_b64(paths: list[str], tile: int) -> str:
    return encode_jpeg(make_grid(paths, cols=4, tile=tile))


# ---------------------------------------------------------------- rerank

def rerank(conn: sqlite3.Connection, query: str, results: list[dict], backend, cfg: FidxConfig,
           top: int) -> tuple[list[dict], dict]:
    """Re-order stage-1 results with ONE vision call. Returns (results, info)."""
    pool = [r for r in results if r.get("keyframe_path") and Path(r["keyframe_path"]).is_file()][:cfg.search.rerank_top]
    info: dict = {"rerank": True, "rerank_pool": len(pool), "api_calls": 0}
    if not pool:
        info["rerank_error"] = "no keyframes to rerank"
        return results[:top], info
    t0 = time.perf_counter()
    image = _grid_b64([r["keyframe_path"] for r in pool], cfg.search.grid_tile)
    info["api_calls"] = 1
    try:
        text = backend.complete(rerank_system_prompt(cfg.taxonomy), rerank_user_prompt(query, len(pool)), image)
        tiles, ranking, problems = parse_grid_answer(text, len(pool))
    except (ProviderError, ValueError) as exc:
        info["rerank_error"] = f"{type(exc).__name__}: {str(exc)[:300]} (stage-1 order kept)"
        return results[:top], info
    info["rerank_ms"] = round((time.perf_counter() - t0) * 1000)
    if problems:
        info["rerank_problems"] = problems[:5]
    for i, r in enumerate(pool, 1):
        t = tiles.get(i)
        if t is None:
            continue
        write_tile_tags(conn, r["shot_id"], t, "rerank")
        r.update(description_vi=t.description_vi or r.get("description_vi"),
                 description_en=t.description_en or r.get("description_en"),
                 shot_type=t.shot_type or r.get("shot_type"),
                 quality_score=t.quality_score if t.quality_score is not None else r.get("quality_score"),
                 has_text_overlay=t.has_text_overlay, has_watermark=t.has_watermark, rerank_match=t.match)
    conn.commit()
    order = {n: k for k, n in enumerate(ranking)}
    ranked = sorted(enumerate(pool, 1), key=lambda ir: (
        0 if ir[0] in order else 1, order.get(ir[0], 0),
        -(ir[1].get("rerank_match") if ir[1].get("rerank_match") is not None else -1), ir[0]))
    out = []
    for n, r in ranked:
        r["rerank_rank"] = order[n] + 1 if n in order else None
        r["rerank_fit"] = n in order
        out.append(r)
    info["rerank_fits"] = len(order)
    return out[:top], info


# ---------------------------------------------------------------- tag-batch

@dataclass
class TagReport:
    candidates: int = 0
    requests: int = 0
    shots_tagged: int = 0
    shots_missing: int = 0
    stopped_reason: Optional[str] = None
    interrupted: bool = False
    elapsed_sec: float = 0.0
    remaining_untagged: int = 0
    problems: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


# rerank caches only descriptions/flags, so those shots still get full tags (after never-tagged ones)
UNTAGGED = "status='indexed' AND keyframe_path IS NOT NULL AND IFNULL(tag_source, '') <> 'tag-batch'"


def untagged_count(conn) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM shots WHERE {UNTAGGED}").fetchone()[0]


def tag_batch(conn: sqlite3.Connection, backend, cfg: FidxConfig, *, limit: int, per_grid: int = 16,
              log: Callable[[str], None] = lambda m: None,
              progress: Optional[Callable[[int, int], None]] = None) -> TagReport:
    rep = TagReport()
    t0 = time.monotonic()
    rows = conn.execute(f"""SELECT id, keyframe_path FROM shots WHERE {UNTAGGED}
                            ORDER BY tag_source IS NOT NULL, video_id, shot_index LIMIT ?""", (limit,)).fetchall()
    shots = [(r["id"], resolve_path(conn, r["keyframe_path"])) for r in rows]
    shots = [(i, p) for i, p in shots if p and Path(p).is_file()]
    rep.candidates = len(shots)
    system = tag_system_prompt(cfg.taxonomy)
    chunks = [shots[i:i + per_grid] for i in range(0, len(shots), per_grid)]
    try:
        for ci, chunk in enumerate(chunks, 1):
            image = _grid_b64([p for _, p in chunk], cfg.search.grid_tile)
            rep.requests += 1
            try:
                text = backend.complete(system, tag_user_prompt(len(chunk)), image)
                tiles, _, problems = parse_grid_answer(text, len(chunk))
            except (QuotaExhausted, FatalProviderError) as exc:
                rep.stopped_reason = f"{type(exc).__name__}: {str(exc)[:300]}"
                log(f"[yellow]stopping: {rep.stopped_reason}[/]")
                break
            except (ProviderError, ValueError) as exc:
                rep.problems.append(f"grid {ci}: {str(exc)[:200]}")
                rep.shots_missing += len(chunk)
                log(f"[yellow]grid {ci}/{len(chunks)} failed, will retry next run: {str(exc)[:150]}[/]")
                continue
            rep.problems.extend(f"grid {ci} {p}" for p in problems[:3])
            for n, (sid, _) in enumerate(chunk, 1):
                if n in tiles:
                    write_tile_tags(conn, sid, tiles[n], "tag-batch")
                    rep.shots_tagged += 1
                else:
                    rep.shots_missing += 1
            conn.commit()
            log(f"[cyan]grid {ci}/{len(chunks)}[/]: {len([n for n in range(1, len(chunk) + 1) if n in tiles])}"
                f"/{len(chunk)} tiles tagged")
            if progress:
                progress(ci, len(chunks))
    except KeyboardInterrupt:
        rep.interrupted = True
        log("[yellow]Interrupted — tagged grids are saved; re-run to continue.[/]")
    rep.elapsed_sec = round(time.monotonic() - t0, 1)
    rep.remaining_untagged = untagged_count(conn)
    return rep
