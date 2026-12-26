"""Local-first, resumable, idempotent ingest — ZERO cloud API calls.

Per video (parallel workers, ffmpeg does the heavy lifting):
  probe -> ffmpeg scene detection (downscaled, frame-exact) -> merge/split shots
  -> per shot: 3 frames (25/50/75 %) -> keyframe JPEG + sharpness / brightness / motion
Main thread:
  writes rows, then embeds keyframes with local CLIP (ONNX) in batches -> shot status 'indexed'.

Every finished video and every CLIP batch is committed immediately, so an interrupted run resumes
where it stopped. Unchanged files are skipped by fingerprint (size + sha256 of first/last 64 KB).
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .config import FidxConfig
from .db import (bump_clip_version, file_fingerprint, frames_dir, now_iso, refresh_video_status, rel_path,
                 resolve_path, vec_to_blob)
from .frames import (compute_metrics, detect_and_sample, extract_shot_frames, frames_from_samples,
                     sample_fps_for, save_keyframe)
from .scenes import normalize_segments, probe


@dataclass
class IngestOptions:
    min_shot: float = 1.5
    max_shot: float = 12.0
    threshold: float = 0.3
    workers: int = 4
    limit: Optional[int] = None
    retry_failed: bool = False
    force: bool = False
    detect_width: int = 320
    frame_max_size: int = 512
    frame_quality: int = 85
    blur_threshold: float = 60.0


@dataclass
class IngestReport:
    files_found: int = 0
    videos_new: int = 0
    videos_changed: int = 0
    videos_relocated: int = 0
    videos_processed: int = 0
    videos_failed: int = 0
    skipped_complete: int = 0
    shots_created: int = 0
    shots_embedded: int = 0
    shots_failed: int = 0
    shots_pending: int = 0
    api_calls: int = 0  # always 0: ingest is local-only
    interrupted: bool = False
    complete: bool = False
    errors: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def scan_folder(folder: str | Path, extensions: list[str]) -> list[Path]:
    folder = Path(folder)
    if folder.is_file():
        return [folder.resolve()]
    if not folder.is_dir():
        raise FileNotFoundError(f"folder not found: {folder}")
    exts = {e.lower() for e in extensions}
    files = []
    for root, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".")]  # skip .fidx_cache, .git...
        for n in names:
            if Path(n).suffix.lower() in exts and not n.startswith("._"):
                files.append((Path(root) / n).resolve())
    return sorted(files)


def register_video(conn: sqlite3.Connection, path: Path, report: IngestReport) -> int:
    """Insert or reconcile a video row. Changed content -> reset; moved file -> relocate."""
    fp = file_fingerprint(path)
    size = path.stat().st_size
    spath = str(path)
    row = conn.execute("SELECT id, file_hash FROM videos WHERE file_path=?", (spath,)).fetchone()
    if row:
        if row["file_hash"] != fp:
            _drop_shots(conn, row["id"])
            conn.execute("UPDATE videos SET file_hash=?, file_size=?, status='pending', error_msg=NULL "
                         "WHERE id=?", (fp, size, row["id"]))
            report.videos_changed += 1
        return row["id"]
    for moved in conn.execute("SELECT id, file_path FROM videos WHERE file_hash=?", (fp,)).fetchall():
        if not Path(moved["file_path"]).exists():
            conn.execute("UPDATE videos SET file_path=? WHERE id=?", (spath, moved["id"]))
            report.videos_relocated += 1
            return moved["id"]
    cur = conn.execute("INSERT INTO videos(file_path, file_hash, file_size, status) VALUES (?,?,?, 'pending')",
                       (spath, fp, size))
    report.videos_new += 1
    return cur.lastrowid


def _drop_shots(conn: sqlite3.Connection, vid: int) -> None:
    for r in conn.execute("SELECT keyframe_path FROM shots WHERE video_id=?", (vid,)).fetchall():
        p = resolve_path(conn, r["keyframe_path"])
        if p:
            Path(p).unlink(missing_ok=True)
    if conn.execute("DELETE FROM shots WHERE video_id=?", (vid,)).rowcount:
        bump_clip_version(conn)


def _plan_video(conn, vid: int, opts: IngestOptions, clip_id: str) -> str:
    """'worker' (scene detect + frames), 'embed' (CLIP only), or 'skip'."""
    v = conn.execute("SELECT status FROM videos WHERE id=?", (vid,)).fetchone()["status"]
    if opts.force:
        return "worker"
    if v == "failed":
        return "worker" if opts.retry_failed else "skip"
    shots = conn.execute("SELECT status, keyframe_path, clip_model FROM shots WHERE video_id=?", (vid,)).fetchall()
    if not shots:
        return "worker"
    todo = [s for s in shots if s["status"] == "pending" or (s["status"] == "indexed" and s["clip_model"] != clip_id)]
    if not todo:
        return "skip"
    if all(s["keyframe_path"] and Path(resolve_path(conn, s["keyframe_path"])).is_file() for s in todo):
        return "embed"
    return "worker"


def _process_video(vid: int, path: str, out_dir: Path, opts: IngestOptions, ffmpeg: str, ffprobe: str) -> dict:
    """Worker thread: everything local and slow (one decode of the video). No database access."""
    info = probe(path, ffprobe)
    with tempfile.TemporaryDirectory(prefix=f"v{vid}_", dir=out_dir.parent) as td:
        cuts, grid = detect_and_sample(path, info.width, info.height, opts.threshold, td, ffmpeg,
                                       opts.detect_width, sample_fps_for(info.duration_sec), opts.frame_max_size)
        cuts = [c - info.start_time for c in cuts]
        segs = normalize_segments(cuts, info.duration_sec, opts.min_shot, opts.max_shot)
        shots = []
        for i, (s, e) in enumerate(segs):
            rec = {"shot_index": i, "start_sec": s, "end_sec": e, "duration_sec": round(e - s, 3)}
            try:
                fr = frames_from_samples(grid, s, e) or extract_shot_frames(path, s, e, ffmpeg, opts.frame_max_size)
                kp = save_keyframe(fr.keyframe, out_dir / f"{vid}_{i:04d}.jpg", opts.frame_quality)
                rec.update(keyframe_abs=str(kp), **compute_metrics(fr, opts.blur_threshold).__dict__)
            except Exception as exc:  # noqa: BLE001 - one bad shot must not sink the video
                rec["error"] = f"frames: {exc}"[:500]
            shots.append(rec)
    return {"info": info, "shots": shots}


def _write_video(conn, vid: int, result: dict) -> tuple[int, int]:
    info = result["info"]
    _drop_shots(conn, vid)
    created = failed = 0
    ts = now_iso()
    for rec in result["shots"]:
        err = rec.get("error")
        conn.execute(
            """INSERT INTO shots(video_id, shot_index, start_sec, end_sec, duration_sec, keyframe_path,
                   sharpness_score, is_blurry, brightness_value, brightness, motion_score, status, error_msg,
                   updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (vid, rec["shot_index"], rec["start_sec"], rec["end_sec"], rec["duration_sec"],
             rel_path(conn, rec["keyframe_abs"]) if not err else None,
             rec.get("sharpness_score"), int(rec["is_blurry"]) if not err else None, rec.get("brightness_value"),
             rec.get("brightness"), rec.get("motion_score"), "failed" if err else "pending", err, ts))
        created += 1
        failed += bool(err)
    conn.execute(
        "UPDATE videos SET duration_sec=?, width=?, height=?, fps=?, orientation=?, has_audio=?, "
        "status='pending', error_msg=NULL, indexed_at=? WHERE id=?",
        (info.duration_sec, info.width, info.height, info.fps, info.orientation, int(info.has_audio), ts, vid))
    return created, failed


def run_ingest(conn: sqlite3.Connection, folder: str | Path, cfg: FidxConfig, opts: IngestOptions, clip,
               ffmpeg: str, ffprobe: str, log: Callable[[str], None] = lambda m: None,
               progress: Optional[Callable[[str, int, int], None]] = None) -> IngestReport:
    report = IngestReport()
    files = scan_folder(folder, cfg.ingest.extensions)
    report.files_found = len(files)
    clip_id = clip.model_id
    batch_size = getattr(clip, "batch_size", 32)

    plan: list[tuple[int, Path, str]] = []
    for path in files:
        try:
            vid = register_video(conn, path, report)
        except OSError as exc:
            report.errors.append({"file": str(path), "stage": "register", "error": str(exc)})
            continue
        conn.commit()
        action = _plan_video(conn, vid, opts, clip_id)
        if action == "skip":
            report.skipped_complete += 1
            continue
        if opts.limit is not None and len(plan) >= opts.limit:
            continue
        if opts.retry_failed:
            conn.execute("UPDATE shots SET status='pending', error_msg=NULL WHERE video_id=? AND status='failed' "
                         "AND keyframe_path IS NOT NULL", (vid,))
        plan.append((vid, path, action))
    conn.commit()
    if not plan:
        log("Nothing to do — every video is already indexed.")
        report.complete = True
        return report
    video_ids = [v for v, _, _ in plan]
    ph = ",".join("?" * len(video_ids))
    out_dir = frames_dir(conn)

    def embed_pending(flush: bool) -> None:
        """CLIP-embed pending keyframes (and stale-model ones) of the planned videos."""
        while True:
            rows = conn.execute(
                f"""SELECT id, keyframe_path FROM shots WHERE video_id IN ({ph}) AND keyframe_path IS NOT NULL
                    AND (status='pending' OR (status='indexed' AND IFNULL(clip_model,'')<>?))
                    ORDER BY id LIMIT ?""", [*video_ids, clip_id, batch_size]).fetchall()
            if not rows or (len(rows) < batch_size and not flush):
                return
            ok_rows, ok_paths = [], []
            for r in rows:
                p = resolve_path(conn, r["keyframe_path"])
                if Path(p).is_file():
                    ok_rows.append(r)
                    ok_paths.append(p)
                else:
                    conn.execute("UPDATE shots SET status='failed', error_msg='keyframe missing' WHERE id=?",
                                 (r["id"],))
                    report.shots_failed += 1
            if ok_paths:
                vecs = clip.embed_images(ok_paths)
                ts = now_iso()
                conn.executemany(
                    "UPDATE shots SET clip_embedding=?, clip_model=?, status='indexed', updated_at=? WHERE id=?",
                    [(vec_to_blob(v), clip_id, ts, r["id"]) for v, r in zip(vecs, ok_rows)])
                report.shots_embedded += len(ok_rows)
                bump_clip_version(conn)
            conn.commit()
            if progress:
                progress("clip", report.shots_embedded, max(report.shots_embedded, report.shots_created))

    pool = ThreadPoolExecutor(max_workers=max(1, opts.workers), thread_name_prefix="fidx")
    futures: dict = {}
    try:
        for vid, path, action in plan:
            if action == "worker":
                futures[pool.submit(_process_video, vid, str(path), out_dir, opts, ffmpeg, ffprobe)] = (vid, path)
        n_jobs, done_jobs = len(futures), 0
        log(f"Indexing {len(plan)} video(s) locally with {opts.workers} workers (no API calls) …")
        embed_pending(flush=False)  # resume: keyframes left from an interrupted run
        while futures:
            done, _ = wait(list(futures), timeout=0.5, return_when=FIRST_COMPLETED)  # timeout keeps Ctrl+C live
            for fut in done:
                vid, path = futures.pop(fut)
                done_jobs += 1
                try:
                    created, failed = _write_video(conn, vid, fut.result())
                    report.shots_created += created
                    report.shots_failed += failed
                    conn.commit()
                    log(f"[cyan]{done_jobs}/{n_jobs}[/] {path.name}: {created} shots")
                except Exception as exc:  # noqa: BLE001 - record and continue with other files
                    conn.execute("UPDATE videos SET status='failed', error_msg=?, indexed_at=? WHERE id=?",
                                 (f"scene stage: {exc}"[:1000], now_iso(), vid))
                    conn.commit()
                    report.errors.append({"file": str(path), "stage": "scenes", "error": str(exc)[:300]})
                    log(f"[red]failed[/] {path.name}: {str(exc)[:200]}")
                if progress:
                    progress("videos", done_jobs, n_jobs)
            embed_pending(flush=False)
        embed_pending(flush=True)
    except KeyboardInterrupt:
        report.interrupted = True
        log("[yellow]Interrupted — progress saved; re-run the same command to resume.[/]")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        for vid in video_ids:
            refresh_video_status(conn, vid)
        conn.commit()
        report.videos_processed = len(video_ids)
        report.videos_failed = conn.execute(
            f"SELECT COUNT(*) FROM videos WHERE status='failed' AND id IN ({ph})", video_ids).fetchone()[0]
        report.shots_pending = conn.execute(
            f"SELECT COUNT(*) FROM shots WHERE status='pending' AND video_id IN ({ph})", video_ids).fetchone()[0]
        for r in conn.execute(f"SELECT id, error_msg FROM shots WHERE status='failed' AND video_id IN ({ph}) "
                              "LIMIT 20", video_ids):
            report.errors.append({"shot_id": r["id"], "stage": "frames", "error": (r["error_msg"] or "")[:300]})
        report.complete = (not report.interrupted and report.shots_pending == 0 and report.videos_failed == 0)
    return report
