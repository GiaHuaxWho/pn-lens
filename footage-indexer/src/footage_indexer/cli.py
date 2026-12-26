"""`fidx` command line. Logs/progress -> stderr; with --json, stdout carries ONLY JSON."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from . import __version__
from .config import FFmpegMissing, Secrets, default_db_path, find_ffmpeg, load_config, template_text
from .db import FTS5Unavailable, compute_stats, connect, now_iso
from .providers import ProviderError

app = typer.Typer(add_completion=False, no_args_is_help=True, rich_markup_mode="rich",
                  help="fidx — semantic video footage indexer for AI agents.")
err = Console(stderr=True, highlight=False)
out = Console(highlight=False)


class Mode(str, Enum):
    hybrid = "hybrid"
    clip = "clip"
    fts = "fts"


class UniqueStrategy(str, Enum):
    greedy = "greedy"
    sequential = "sequential"


class Brightness(str, Enum):
    dark = "dark"
    normal = "normal"
    bright = "bright"


class Orientation(str, Enum):
    vertical = "vertical"
    horizontal = "horizontal"
    square = "square"


class ShotType(str, Enum):
    macro = "macro"
    close_up = "close_up"
    medium = "medium"
    wide = "wide"
    pov = "pov"
    b_roll = "b_roll"


def emit_json(data) -> None:
    sys.stdout.write(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n")
    sys.stdout.flush()


def fail(msg: str, as_json: bool, code: int = 1):
    if as_json:
        emit_json({"ok": False, "error": msg})
    else:
        err.print(f"[bold red]error:[/] {msg}")
    raise typer.Exit(code)


DbOpt = typer.Option(None, "--db", help="SQLite index path [env FIDX_DB, default footage.db]")
CfgOpt = typer.Option(None, "--config", "-c", help="fidx.yaml path [env FIDX_CONFIG, default ./fidx.yaml]")
JsonOpt = typer.Option(False, "--json", help="Machine-readable JSON on stdout")


def _db(db: Optional[str], secrets: Secrets) -> str:
    return db or default_db_path(secrets)


def _open(db_path: str, as_json: bool, create: bool = False):
    try:
        return connect(db_path, create=create)
    except FileNotFoundError as exc:
        fail(str(exc), as_json)
    except FTS5Unavailable as exc:
        fail(str(exc), as_json)


def _version(value: bool):
    if value:
        sys.stdout.write(f"fidx {__version__}\n")
        raise typer.Exit()


@app.callback()
def _main(version: bool = typer.Option(False, "--version", is_eager=True, callback=_version,
                                       help="Show version and exit")):
    """fidx — semantic video footage indexer for AI agents."""


# ------------------------------------------------------------------ init
@app.command()
def init(force: bool = typer.Option(False, "--force", help="Overwrite existing files"),
         as_json: bool = JsonOpt):
    """Create fidx.yaml and .env.example in the current folder."""
    written, skipped = [], []
    for name, tpl in (("fidx.yaml", "fidx.yaml.example"), (".env.example", "env.example")):
        p = Path(name)
        if p.exists() and not force:
            skipped.append(str(p.resolve()))
            continue
        p.write_text(template_text(tpl), encoding="utf-8")
        written.append(str(p.resolve()))
    if as_json:
        emit_json({"ok": True, "written": written, "skipped_existing": skipped})
        return
    for w in written:
        err.print(f"[green]created[/] {w}")
    for s in skipped:
        err.print(f"[yellow]exists, kept[/] {s} (use --force to overwrite)")
    err.print("Next: `fidx ingest <folder>` (local, no key needed). API key in .env only for --rerank / tag-batch.")


# ------------------------------------------------------------------ helpers
def _clip(cfg, secrets: Secrets, mock: bool):
    from .clip import ClipModel, MockClip
    from .config import model_dir

    if mock:
        return MockClip()
    c = cfg.clip
    return ClipModel(c.image_model, c.text_model, cache_dir=model_dir(cfg, secrets), threads=c.threads,
                     batch_size=c.batch_size)


def _vision(cfg, secrets: Secrets, mock: bool, rpm: Optional[float] = None):
    from .providers import build_vision

    if rpm is not None:
        cfg.provider.rpm = rpm
    return build_vision(cfg, secrets, mock=mock, log=err.print)


def _close(clients):
    for c in clients:
        c.close()


# ------------------------------------------------------------------ ingest
@app.command()
def ingest(
    folder: Path = typer.Argument(..., help="Folder (scanned recursively) or a single video file"),
    db: Optional[str] = DbOpt,
    config: Optional[str] = CfgOpt,
    min_shot: Optional[float] = typer.Option(None, "--min-shot", help="Merge shots shorter than this (s) [cfg 1.5]"),
    max_shot: Optional[float] = typer.Option(None, "--max-shot", help="Split shots longer than this (s) [cfg 12]"),
    threshold: Optional[float] = typer.Option(None, "--threshold", help="ffmpeg scene score 0..1 [cfg 0.3]; lower = more cuts"),
    workers: Optional[int] = typer.Option(None, "--workers", help="Parallel ffmpeg workers [cfg 4]"),
    limit: Optional[int] = typer.Option(None, help="Process at most N unfinished videos this run"),
    retry_failed: bool = typer.Option(False, "--retry-failed", help="Re-process failed videos/shots"),
    force: bool = typer.Option(False, "--force", help="Re-detect scenes even for finished videos"),
    mock_clip: bool = typer.Option(False, "--mock-clip", help="Tiny fake CLIP (tests/smoke only)"),
    as_json: bool = JsonOpt,
):
    """Index videos 100% locally: ffmpeg scene detect -> keyframes + OpenCV metrics -> CLIP. ZERO API calls."""
    from .ingest import IngestOptions, run_ingest

    secrets = Secrets()
    try:
        cfg = load_config(config, secrets)
        ffmpeg, ffprobe = find_ffmpeg(secrets)
    except (FileNotFoundError, ValueError, FFmpegMissing) as exc:
        fail(str(exc), as_json)
    ic = cfg.ingest
    opts = IngestOptions(
        min_shot=min_shot or ic.min_shot, max_shot=max_shot or ic.max_shot, threshold=threshold or ic.threshold,
        workers=workers or ic.workers, limit=limit, retry_failed=retry_failed, force=force,
        detect_width=ic.detect_width, frame_max_size=ic.frame_max_size, frame_quality=ic.frame_quality,
        blur_threshold=ic.blur_threshold)
    if opts.max_shot < 2 * opts.min_shot:
        fail("--max-shot must be at least 2x --min-shot", as_json)
    if not 0 < opts.threshold < 1:
        fail("--threshold must be between 0 and 1 (ffmpeg scene score)", as_json)
    db_path = _db(db, secrets)
    conn = _open(db_path, as_json, create=True)
    clip = _clip(cfg, secrets, mock_clip)
    t0 = time.monotonic()
    with Progress(TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                  console=err, transient=True) as prog:
        tasks: dict[str, int] = {}

        def progress(stage: str, n: int, total: int):
            if stage not in tasks:
                tasks[stage] = prog.add_task(stage, total=total)
            prog.update(tasks[stage], completed=n, total=total)

        try:
            report = run_ingest(conn, folder, cfg, opts, clip, ffmpeg, ffprobe, log=err.print, progress=progress)
        except FileNotFoundError as exc:
            fail(str(exc), as_json)
    stats = compute_stats(conn)
    conn.close()
    result = {"ok": not report.interrupted, "db": str(Path(db_path).resolve()), **report.as_dict(),
              "elapsed_sec": round(time.monotonic() - t0, 1),
              "index": {k: stats[k] for k in ("total_videos", "total_shots", "video_status", "shot_status",
                                              "clip_embedded", "tagged_shots")}}
    if as_json:
        emit_json(result)
    else:
        t = Table(title="ingest summary (local only)", show_header=False)
        for k in ("files_found", "videos_new", "videos_changed", "videos_processed", "videos_failed",
                  "skipped_complete", "shots_created", "shots_embedded", "shots_failed", "shots_pending",
                  "api_calls", "elapsed_sec", "complete"):
            t.add_row(k, str(result[k]))
        out.print(t)
        if report.errors:
            err.print(f"[yellow]{len(report.errors)} error(s); re-run with --retry-failed to retry.[/]")
    if report.interrupted:
        raise typer.Exit(130)


class _LazyVision:
    """Builds the vision backend on first --rerank only, and shares it (one rate limiter) across queries."""

    def __init__(self, cfg, secrets, mock: bool, rpm: Optional[float]):
        self.cfg, self.secrets, self.mock, self.rpm = cfg, secrets, mock, rpm
        self.backend, self.clients, self.error, self.warned = None, [], None, False

    def get(self):
        if self.backend is None and self.error is None:
            try:
                self.backend, self.clients = _vision(self.cfg, self.secrets, self.mock, self.rpm)
            except ProviderError as exc:
                self.error = str(exc)
        return self.backend

    def close(self):
        _close(self.clients)


@dataclass
class RerankPolicy:
    """When to spend a vision call: always (manual) or only when CLIP looks unsure (auto)."""

    manual: bool = False
    auto: bool = False
    min_score: float = 0.24
    min_margin: float = 0.015

    @property
    def maybe(self) -> bool:
        return self.manual or self.auto


def _conf(r: dict) -> float:
    """Comparable confidence: raw CLIP cosine (same scale across queries); hybrid/fts score as fallback."""
    c = r.get("clip_similarity")
    return float(c if c is not None else (r.get("score") or 0.0))


def rerank_reason(results: list[dict], policy: RerankPolicy) -> Optional[str]:
    """'manual' | 'low_score' | 'close_margin' | None (CLIP confident, or nothing to rerank)."""
    if not results:
        return None
    if policy.manual:
        return "manual"
    if not policy.auto:
        return None
    top1 = _conf(results[0])
    if top1 < policy.min_score:
        return "low_score"
    if len(results) > 1 and top1 - _conf(results[1]) < policy.min_margin:
        return "close_margin"
    return None


def _stage1(conn, cfg, query: str, filters, pool_top: int, mode: str, clip) -> dict:
    """Local search only (0 API calls). Degrades to keywords if CLIP fails."""
    from .search import search as do_search

    try:
        res = do_search(conn, query, filters, clip=clip if mode != "fts" else None, top=pool_top, mode=mode,
                        clip_weight=cfg.search.clip_weight, fts_weight=cfg.search.fts_weight)
    except Exception as exc:  # noqa: BLE001 - e.g. CLIP model download failed: degrade to keywords
        res = do_search(conn, query, filters, clip=None, top=pool_top, mode="fts",
                        fts_weight=cfg.search.fts_weight)
        res["notes"].insert(0, f"CLIP unavailable ({str(exc)[:150]}); keyword search only")
    res["api_calls"] = 0
    return res


def _finish(conn, cfg, res: dict, query: str, top: int, policy: RerankPolicy, vision: "_LazyVision") -> dict:
    """Decide + run the optional rerank on res['results'] (the candidate pool), then cut to `top`."""
    reason = rerank_reason(res["results"], policy) if query.strip() else None
    res["reranked"], res["rerank_reason"] = False, reason
    if reason:
        from .vision import rerank as do_rerank

        backend = vision.get()
        if backend is None:
            msg = f"--rerank skipped ({reason}): {vision.error}"
            res["notes"].append(msg)
            if not vision.warned:
                err.print(f"[yellow]warning:[/] {msg}")
                vision.warned = True
            res["results"] = res["results"][:top]
        else:
            res["results"], info = do_rerank(conn, query, res["results"], backend, cfg, top)
            res.update(info)
            res["api_calls"] = info.get("api_calls", 0)
            res["reranked"] = bool(res["api_calls"]) and not info.get("rerank_error")
            if info.get("rerank_error"):
                res["notes"].append(f"rerank failed: {info['rerank_error']}")
    else:
        res["results"] = res["results"][:top]
    res["count"] = len(res["results"])
    return res


def _pool_size(cfg, top: int, policy: RerankPolicy) -> int:
    return max(top, cfg.search.rerank_top) if policy.maybe else top


def _run_query(conn, cfg, query: str, filters, top: int, mode: str, policy: RerankPolicy, clip,
               vision: "_LazyVision") -> dict:
    """Stage-1 search (+ manual/auto rerank) for one query. Never raises for CLIP / vision trouble: adds notes."""
    res = _stage1(conn, cfg, query, filters, _pool_size(cfg, top, policy), mode, clip)
    return _finish(conn, cfg, res, query, top, policy, vision)


def assign_greedy(pools: list[list[dict]], tops: list[int]) -> list[list[int]]:
    """Global greedy unique assignment of shots to beats.

    pools[b] = beat b's stage-1 candidates (dicts with shot_id + clip_similarity/score), tops[b] = shots wanted.
    All (beat, shot) pairs are taken best-confidence first; ties go to the most constrained beat (fewest
    candidates), then input order. So a generic early beat cannot steal the one shot a later beat really needs.
    Returns the assigned shot ids per beat, best first.
    """
    pairs = [(-_conf(r), len(pool), b, r["shot_id"]) for b, pool in enumerate(pools) for r in pool]
    pairs.sort()
    taken: set[int] = set()
    out: list[list[int]] = [[] for _ in pools]
    for _, _, b, sid in pairs:
        if sid in taken or len(out[b]) >= tops[b]:
            continue
        out[b].append(sid)
        taken.add(sid)
    return out


# ------------------------------------------------------------------ search
@app.command()
def search(
    query: str = typer.Argument("", help="Short ENGLISH visual description, e.g. 'hands stitching leather close-up'"),
    db: Optional[str] = DbOpt,
    config: Optional[str] = CfgOpt,
    top: int = typer.Option(10, "--top", "-k"),
    min_sec: Optional[float] = typer.Option(None, "--min-sec"),
    max_sec: Optional[float] = typer.Option(None, "--max-sec"),
    orientation: Optional[Orientation] = typer.Option(None, "--orientation"),
    min_sharpness: Optional[float] = typer.Option(None, "--min-sharpness", help="Laplacian variance floor (blurry < 60)"),
    no_blurry: bool = typer.Option(False, "--no-blurry", help="Drop shots flagged blurry"),
    brightness: Optional[Brightness] = typer.Option(None, "--brightness"),
    min_motion: Optional[float] = typer.Option(None, "--min-motion", help="0..1 frame-difference floor"),
    max_motion: Optional[float] = typer.Option(None, "--max-motion", help="0..1, e.g. 0.05 for near-static shots"),
    shot_type: Optional[ShotType] = typer.Option(None, "--shot-type", help="Needs tags (tag-batch/rerank)"),
    min_quality: Optional[int] = typer.Option(None, "--min-quality", min=1, max=5, help="Needs tags"),
    no_text: bool = typer.Option(False, "--no-text", help="Drop shots tagged with text overlays"),
    no_watermark: bool = typer.Option(False, "--no-watermark", help="Drop shots tagged with watermarks"),
    exclude_channel: Optional[str] = typer.Option(None, "--exclude-channel"),
    exclude_recent_days: Optional[float] = typer.Option(None, "--exclude-recent-days"),
    mode: Mode = typer.Option(Mode.hybrid, "--mode"),
    rerank: bool = typer.Option(False, "--rerank", help="1 vision call on a 4x4 grid of the top 16 (final pick only)"),
    auto_rerank: bool = typer.Option(False, "--auto-rerank", help="Rerank ONLY when CLIP looks unsure (low top-1 or close margin)"),
    rerank_min_score: float = typer.Option(0.24, "--rerank-min-score", help="--auto-rerank: top-1 CLIP cosine below this -> rerank"),
    rerank_min_margin: float = typer.Option(0.015, "--rerank-min-margin", help="--auto-rerank: top1-top2 below this -> rerank"),
    rpm: Optional[float] = typer.Option(None, "--rpm"),
    mock_clip: bool = typer.Option(False, "--mock-clip", hidden=True),
    mock_ai: bool = typer.Option(False, "--mock-ai", help="Offline mock vision for --rerank (tests)"),
    as_json: bool = JsonOpt,
):
    """Find shots: local CLIP text->image search (<50 ms) + filters; optional --rerank by vision AI."""
    from .search import SearchFilters

    secrets = Secrets()
    try:
        cfg = load_config(config, secrets)
    except (FileNotFoundError, ValueError) as exc:
        fail(str(exc), as_json)
    conn = _open(_db(db, secrets), as_json)
    filters = SearchFilters(min_sec=min_sec, max_sec=max_sec, orientation=orientation.value if orientation else None,
                            min_sharpness=min_sharpness, no_blurry=no_blurry,
                            brightness=brightness.value if brightness else None, min_motion=min_motion,
                            max_motion=max_motion, shot_type=shot_type.value if shot_type else None,
                            min_quality=min_quality, no_text=no_text, no_watermark=no_watermark,
                            exclude_channel=exclude_channel, exclude_recent_days=exclude_recent_days)
    clip = _clip(cfg, secrets, mock_clip) if mode != Mode.fts else None
    vision = _LazyVision(cfg, secrets, mock_ai, rpm)
    try:
        policy = RerankPolicy(rerank, auto_rerank, rerank_min_score, rerank_min_margin)
        res = _run_query(conn, cfg, query, filters, top, mode.value, policy, clip, vision)
    finally:
        vision.close()
    conn.close()
    if as_json:
        emit_json({"ok": True, **res})
        return
    for n in res["notes"]:
        err.print(f"[yellow]note:[/] {n}")
    t = Table(title=f"{res['count']} result(s) · {res['mode_used']}{f" · reranked ({res['rerank_reason']})" if res.get('reranked') else ''}"
                    f" · {res['timing_ms']['total']} ms")
    for col in ("id", "score", "clip", "time", "dur", "sharp", "motion", "match", "description", "file"):
        t.add_column(col, overflow="fold")
    for r in res["results"]:
        t.add_row(str(r["shot_id"]), f"{r['score']:.3f}", f"{r['clip_similarity'] or 0:.3f}",
                  f"{r['start_sec']:.2f}-{r['end_sec']:.2f}", f"{r['duration_sec']:.1f}",
                  f"{r['sharpness_score'] or 0:.0f}", f"{r['motion_score'] or 0:.2f}",
                  "" if r.get("rerank_match") is None else f"{r['rerank_match']:.0f}",
                  r["description_vi"] or "", Path(r["file_path"]).name)
    out.print(t)


# ------------------------------------------------------------------ search-batch
_FILTER_KEYS = ("min_sec", "max_sec", "orientation", "min_sharpness", "no_blurry", "brightness", "min_motion",
                "max_motion", "no_text", "no_watermark", "min_quality", "shot_type", "exclude_channel",
                "exclude_recent_days")
# informational keys (e.g. from `balign align` beats_draft.json): accepted, not used for search, echoed back
_INFO_KEYS = ("start_sec", "end_sec", "duration_sec", "text_vi", "text", "note")


def _info(it: dict) -> dict:
    return {k: it[k] for k in _INFO_KEYS if k in it}


def _read_queries(src: str) -> list[dict]:
    """JSON array / JSON object with "queries" / JSON Lines / plain text (one query per line, # = comment)."""
    text = sys.stdin.read() if src == "-" else Path(src).read_text(encoding="utf-8-sig")
    stripped = text.strip()
    items: list = []
    if stripped.startswith("[") or stripped.startswith("{"):
        try:
            data = json.loads(stripped)
            items = data.get("queries", [data]) if isinstance(data, dict) else data
        except json.JSONDecodeError:
            items = [json.loads(line) for line in stripped.splitlines() if line.strip()]  # JSON Lines
    else:
        items = [line.strip() for line in stripped.splitlines() if line.strip() and not line.strip().startswith("#")]
    if not isinstance(items, list):
        raise ValueError("\"queries\" must be a list (is this a search-batch OUTPUT file?)")
    out = []
    for i, it in enumerate(items):
        if isinstance(it, str):
            it = {"query": it}
        if not isinstance(it, dict) or not isinstance(it.get("query", it.get("q")), str):
            raise ValueError(f"item {i}: needs a \"query\" string")
        it = {k.replace("-", "_"): v for k, v in it.items()}
        it.setdefault("query", it.pop("q", ""))
        unknown = set(it) - {"query", "id", "top", "mode", "rerank", "auto_rerank", *_FILTER_KEYS, *_INFO_KEYS}
        if unknown:
            raise ValueError(f"item {i}: unknown key(s) {sorted(unknown)}")
        out.append(it)
    return out


@app.command("search-batch")
def search_batch(
    queries_file: str = typer.Argument(..., help="File with queries (JSON array, JSON Lines or one per line); - = stdin"),
    db: Optional[str] = DbOpt,
    config: Optional[str] = CfgOpt,
    top: int = typer.Option(10, "--top", "-k", help="Default results per query"),
    unique: bool = typer.Option(False, "--unique", help="A shot is returned for at most one query"),
    unique_strategy: UniqueStrategy = typer.Option(UniqueStrategy.greedy, "--unique-strategy",
                                                   help="greedy: best (beat, shot) pairs first, globally; "
                                                        "sequential: input order (legacy)"),
    min_sec: Optional[float] = typer.Option(None, "--min-sec"),
    max_sec: Optional[float] = typer.Option(None, "--max-sec"),
    orientation: Optional[Orientation] = typer.Option(None, "--orientation"),
    min_sharpness: Optional[float] = typer.Option(None, "--min-sharpness"),
    no_blurry: bool = typer.Option(False, "--no-blurry"),
    brightness: Optional[Brightness] = typer.Option(None, "--brightness"),
    min_motion: Optional[float] = typer.Option(None, "--min-motion"),
    max_motion: Optional[float] = typer.Option(None, "--max-motion"),
    shot_type: Optional[ShotType] = typer.Option(None, "--shot-type"),
    min_quality: Optional[int] = typer.Option(None, "--min-quality", min=1, max=5),
    no_text: bool = typer.Option(False, "--no-text"),
    no_watermark: bool = typer.Option(False, "--no-watermark"),
    exclude_channel: Optional[str] = typer.Option(None, "--exclude-channel"),
    exclude_recent_days: Optional[float] = typer.Option(None, "--exclude-recent-days"),
    mode: Mode = typer.Option(Mode.hybrid, "--mode"),
    rerank: bool = typer.Option(False, "--rerank", help="Rerank EVERY query (1 API call each); or set per item"),
    auto_rerank: bool = typer.Option(False, "--auto-rerank", help="Rerank only the queries where CLIP looks unsure"),
    rerank_min_score: float = typer.Option(0.24, "--rerank-min-score"),
    rerank_min_margin: float = typer.Option(0.015, "--rerank-min-margin"),
    rpm: Optional[float] = typer.Option(None, "--rpm"),
    mock_clip: bool = typer.Option(False, "--mock-clip", hidden=True),
    mock_ai: bool = typer.Option(False, "--mock-ai", help="Offline mock vision for rerank (tests)"),
    as_json: bool = JsonOpt,
):
    """Many searches in ONE process: the CLIP model loads once (~1.5 s), then ~10 ms per query.

    Options are defaults; each item may override: {"id", "query", "top", "mode", "rerank", "auto_rerank",
    <any filter>}.
    """
    from .search import SearchFilters

    t0 = time.monotonic()
    secrets = Secrets()
    try:
        cfg = load_config(config, secrets)
        items = _read_queries(queries_file)
    except (OSError, ValueError) as exc:
        fail(str(exc), as_json)
    if not items:
        fail("no queries in input", as_json)
    defaults = dict(min_sec=min_sec, max_sec=max_sec, orientation=orientation.value if orientation else None,
                    min_sharpness=min_sharpness, no_blurry=no_blurry,
                    brightness=brightness.value if brightness else None, min_motion=min_motion,
                    max_motion=max_motion, shot_type=shot_type.value if shot_type else None,
                    min_quality=min_quality, no_text=no_text, no_watermark=no_watermark,
                    exclude_channel=exclude_channel, exclude_recent_days=exclude_recent_days)
    conn = _open(_db(db, secrets), as_json)
    clip = _clip(cfg, secrets, mock_clip)
    vision = _LazyVision(cfg, secrets, mock_ai, rpm)
    taken: set[int] = set()
    results = []
    t_load = 0.0
    try:
        if any(it.get("mode", mode.value) != "fts" for it in items):
            tl = time.monotonic()
            try:
                clip.embed_texts(["warm-up"])  # pay the model load once, up front
            except Exception:  # noqa: BLE001 - _run_query degrades to keywords and says why
                pass
            t_load = time.monotonic() - tl
        greedy = unique and unique_strategy == UniqueStrategy.greedy
        plans = []
        for it in items:
            pol = RerankPolicy(bool(it.get("rerank", rerank)), bool(it.get("auto_rerank", auto_rerank)),
                               rerank_min_score, rerank_min_margin)
            plans.append((pol, int(it.get("top", top)), it.get("mode", mode.value)))

        def filt(it, exclude=None):
            return SearchFilters(**{**defaults, **{k: it[k] for k in _FILTER_KEYS if k in it}},
                                 exclude_ids=sorted(exclude) if exclude else None)

        if greedy:
            # 1) stage-1 for EVERY beat (local, 0 API calls), with a wide candidate pool
            stage1 = []
            for it, (pol, k, md) in zip(items, plans):
                try:
                    stage1.append(_stage1(conn, cfg, it["query"], filt(it), max(k * 5, cfg.search.rerank_top), md, clip))
                except (TypeError, ValueError) as exc:
                    stage1.append({"query": it["query"], "count": 0, "results": [], "notes": [f"bad item: {exc}"],
                                   "api_calls": 0, "bad": True})
            # 2) global unique assignment, 3) optional rerank inside each beat's own share
            assigned = assign_greedy([r["results"] for r in stage1], [k for _, k, _ in plans])
            owner = {sid: b for b, ids in enumerate(assigned) for sid in ids}
            for i, (it, res, (pol, k, md)) in enumerate(zip(items, stage1, plans)):
                if not res.pop("bad", False):
                    mine = set(assigned[i])
                    by_id = {r["shot_id"]: r for r in res["results"]}
                    picked = [by_id[s] for s in assigned[i]]
                    spare = [r for r in res["results"] if r["shot_id"] not in owner]  # unclaimed: rerank may use
                    res["results"] = picked + spare if pol.maybe else picked
                    res = _finish(conn, cfg, res, it["query"], k, pol, vision)
                    for r in res["results"]:  # a spare a rerank promoted is now this beat's
                        if r["shot_id"] not in mine:
                            owner[r["shot_id"]] = i
                results.append({"index": i, "id": it.get("id", i), **_info(it), **res})
        else:
            for i, (it, (pol, k, md)) in enumerate(zip(items, plans)):
                try:
                    res = _run_query(conn, cfg, it["query"], filt(it, taken if unique else None), k, md, pol,
                                     clip, vision)
                except (TypeError, ValueError) as exc:
                    res = {"query": it["query"], "count": 0, "results": [], "notes": [f"bad item: {exc}"],
                           "api_calls": 0}
                if unique:
                    taken.update(r["shot_id"] for r in res["results"])
                results.append({"index": i, "id": it.get("id", i), **_info(it), **res})
    finally:
        vision.close()
        conn.close()
    payload = {"ok": True, "queries": len(items), "api_calls": sum(r.get("api_calls", 0) for r in results),
               "reranked": sum(bool(r.get("reranked")) for r in results),
               "unique_strategy": unique_strategy.value if unique else None,
               "timing_ms": {"model_load": round(t_load * 1000), "total": round((time.monotonic() - t0) * 1000)},
               "results": results}
    if as_json:
        emit_json(payload)
        return
    for r in results:
        out.print(f"[bold]{r['id']}[/] {r['query']!r}: " + ", ".join(
            f"#{x['shot_id']} {Path(x['file_path']).name} {x['start_sec']:.1f}-{x['end_sec']:.1f}s"
            for x in r["results"]) + (f"  [yellow]{'; '.join(r['notes'])}[/]" if r.get("notes") else ""))
    err.print(f"{len(items)} queries · {payload['api_calls']} API call(s) · {payload['timing_ms']['total']} ms")


# ------------------------------------------------------------------ tag-batch
@app.command("tag-batch")
def tag_batch_cmd(
    db: Optional[str] = DbOpt,
    config: Optional[str] = CfgOpt,
    limit: Optional[int] = typer.Option(None, "--limit", help="Max untagged shots this run [cfg 160 = 10 calls]"),
    rpm: Optional[float] = typer.Option(None, "--rpm", help="Vision requests per minute [cfg 10]"),
    per_grid: Optional[int] = typer.Option(None, "--per-grid", min=1, max=16, help="Shots per grid/request [16]"),
    mock_ai: bool = typer.Option(False, "--mock-ai", help="Offline mock vision (tests)"),
    as_json: bool = JsonOpt,
):
    """Optional background job: Vietnamese/English text tags for untagged shots, 16 shots per API call."""
    from .vision import tag_batch

    secrets = Secrets()
    try:
        cfg = load_config(config, secrets)
    except (FileNotFoundError, ValueError) as exc:
        fail(str(exc), as_json)
    try:
        backend, clients = _vision(cfg, secrets, mock_ai, rpm)
    except ProviderError as exc:
        fail(str(exc), as_json)
    conn = _open(_db(db, secrets), as_json)
    try:
        rep = tag_batch(conn, backend, cfg, limit=limit or cfg.tag.limit, per_grid=per_grid or cfg.tag.shots_per_grid,
                        log=err.print)
    finally:
        _close(clients)
        conn.close()
    res = {"ok": not rep.interrupted and not rep.stopped_reason, "backend": getattr(backend, "name", "?"),
           **rep.as_dict()}
    if hasattr(backend, "rotations"):
        res["key_rotations"] = backend.rotations
    if as_json:
        emit_json(res)
    else:
        t = Table(title="tag-batch", show_header=False)
        for k in ("candidates", "requests", "shots_tagged", "shots_missing", "remaining_untagged", "elapsed_sec",
                  "stopped_reason"):
            t.add_row(k, str(res[k]))
        out.print(t)
    if rep.interrupted:
        raise typer.Exit(130)


# ------------------------------------------------------------------ show
@app.command()
def show(shot_id: int, db: Optional[str] = DbOpt, as_json: bool = JsonOpt):
    """Full metadata for one shot."""
    from .search import fetch_shots

    conn = _open(_db(db, Secrets()), as_json)
    d = fetch_shots(conn, [shot_id]).get(shot_id)
    conn.close()
    if not d:
        fail(f"shot {shot_id} not found", as_json)
    if as_json:
        emit_json({"ok": True, "shot": d})
    else:
        for k, v in d.items():
            out.print(f"[bold]{k}[/]: {v}")


# ------------------------------------------------------------------ cut
@app.command()
def cut(
    shot_id: int,
    out_path: Path = typer.Option(..., "--out", "-o", help="Output .mp4 path"),
    db: Optional[str] = DbOpt,
    pad: float = typer.Option(0.0, "--pad", help="Seconds added before and after the shot"),
    reencode: bool = typer.Option(False, "--reencode", help="High quality libx264 (slow, crf 16)"),
    nvenc: bool = typer.Option(False, "--nvenc", help="Use h264_nvenc if available (falls back to libx264)"),
    copy: bool = typer.Option(False, "--copy", help="Stream copy: instant but cuts snap to keyframes"),
    no_audio: bool = typer.Option(False, "--no-audio"),
    as_json: bool = JsonOpt,
):
    """Extract a shot to a physical clip. Default: frame-accurate libx264 ultrafast (crf 18)."""
    from .exporter import cut_clip

    secrets = Secrets()
    try:
        ffmpeg, _ = find_ffmpeg(secrets)
    except FFmpegMissing as exc:
        fail(str(exc), as_json)
    conn = _open(_db(db, secrets), as_json)
    row = conn.execute("""SELECT s.start_sec, s.end_sec, v.file_path, v.duration_sec, v.has_audio
                          FROM shots s JOIN videos v ON v.id=s.video_id WHERE s.id=?""", (shot_id,)).fetchone()
    conn.close()
    if not row:
        fail(f"shot {shot_id} not found", as_json)
    mode = "copy" if copy else "nvenc" if nvenc else "quality" if reencode else "fast"
    try:
        res = cut_clip(ffmpeg, row["file_path"], str(out_path), row["start_sec"], row["end_sec"], pad=pad,
                       video_duration=row["duration_sec"], mode=mode, has_audio=bool(row["has_audio"]),
                       keep_audio=not no_audio)
    except (FileNotFoundError, RuntimeError) as exc:
        fail(str(exc), as_json)
    res = {"ok": True, "shot_id": shot_id, "source": row["file_path"], **res}
    if as_json:
        emit_json(res)
    else:
        err.print(f"[green]wrote[/] {res['out']} ({res['duration_sec']:.2f}s, {res['mode']})")


# ------------------------------------------------------------------ mark-used
@app.command("mark-used")
def mark_used(
    shot_ids: List[int] = typer.Argument(..., help="One or more shot ids"),
    project: str = typer.Option(..., "--project", help="Project / video id that used the shot"),
    channel: str = typer.Option(..., "--channel", help="Channel name, e.g. kenh-xuong"),
    db: Optional[str] = DbOpt,
    as_json: bool = JsonOpt,
):
    """Log shot usage so agents can avoid recycling the same clips."""
    conn = _open(_db(db, Secrets()), as_json)
    found = {r[0] for r in conn.execute(
        f"SELECT id FROM shots WHERE id IN ({','.join('?' * len(shot_ids))})", shot_ids)}
    missing = [i for i in shot_ids if i not in found]
    if missing:
        conn.close()
        fail(f"shot(s) not found: {missing}", as_json)
    ts = now_iso()
    conn.executemany("INSERT INTO usage_log(shot_id, project_id, channel, used_at) VALUES (?,?,?,?)",
                     [(i, project, channel, ts) for i in shot_ids])
    conn.commit()
    conn.close()
    res = {"ok": True, "marked": shot_ids, "project_id": project, "channel": channel, "used_at": ts}
    if as_json:
        emit_json(res)
    else:
        err.print(f"[green]marked[/] {len(shot_ids)} shot(s) used by {channel}/{project}")


# ------------------------------------------------------------------ stats
@app.command()
def stats(db: Optional[str] = DbOpt, as_json: bool = JsonOpt):
    """Library overview: counts, status breakdown, top tags, footage duration."""
    conn = _open(_db(db, Secrets()), as_json)
    s = compute_stats(conn)
    conn.close()
    if as_json:
        emit_json({"ok": True, **s})
        return
    t = Table(show_header=False, title="fidx stats")
    t.add_row("videos", f"{s['total_videos']}  {s['video_status']}")
    t.add_row("shots", f"{s['total_shots']}  {s['shot_status']}")
    t.add_row("footage", f"{s['total_footage_sec'] / 3600:.2f} h ({s['indexed_shot_sec'] / 3600:.2f} h indexed)")
    t.add_row("orientation", str(s["orientation"]))
    t.add_row("CLIP embedded", str(s["clip_embedded"]))
    t.add_row("blurry", str(s["blurry_shots"]))
    t.add_row("brightness", str(s["brightness"]))
    t.add_row("tagged", f"{s['tagged_shots']}  {s['tag_sources']}")
    t.add_row("usage log", str(s["usage_entries"]))
    t.add_row("top tags", ", ".join(f"{x['tag']} ({x['count']})" for x in s["top_tags_vi"][:15]))
    out.print(t)


# ------------------------------------------------------------------ preview
@app.command()
def preview(
    db: Optional[str] = DbOpt,
    config: Optional[str] = CfgOpt,
    out_file: Path = typer.Option(Path("gallery.html"), "--out", "-o"),
    query: Optional[str] = typer.Option(None, "--query", "-q", help="Only shots matching this search"),
    limit: int = typer.Option(500, "--limit", help="Max shots in the page"),
    inline: bool = typer.Option(False, "--inline", help="Embed images as base64 (portable, bigger file)"),
    status: Optional[str] = typer.Option(None, "--status", help="Only shots with this status, e.g. failed"),
    mock_clip: bool = typer.Option(False, "--mock-clip", hidden=True),
    as_json: bool = JsonOpt,
):
    """Write a static HTML gallery of keyframes + metrics for human review."""
    from .gallery import render_gallery
    from .search import SearchFilters, fetch_shots, search as do_search

    secrets = Secrets()
    conn = _open(_db(db, secrets), as_json)
    if query:
        cfg = load_config(config, secrets)
        res = do_search(conn, query, SearchFilters(), clip=_clip(cfg, secrets, mock_clip), top=limit,
                        clip_weight=cfg.search.clip_weight, fts_weight=cfg.search.fts_weight)
        shots = res["results"]
        subtitle = f"· query “{query}”"
    else:
        sql, args = "SELECT id FROM shots", []
        if status:
            sql += " WHERE status=?"
            args.append(status)
        ids = [r[0] for r in conn.execute(sql + " ORDER BY video_id, shot_index LIMIT ?", [*args, limit])]
        details = fetch_shots(conn, ids)
        shots = [details[i] for i in ids if i in details]
        subtitle = f"· status {status}" if status else ""
    conn.close()
    path = render_gallery(shots, out_file, subtitle=subtitle, inline=inline)
    if as_json:
        emit_json({"ok": True, "out": str(path), "shots": len(shots)})
    else:
        err.print(f"[green]wrote[/] {path} ({len(shots)} shots)")


def main():  # pragma: no cover
    for stream in (sys.stdout, sys.stderr):  # JSON with Vietnamese text must not crash on cp1252 consoles
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
