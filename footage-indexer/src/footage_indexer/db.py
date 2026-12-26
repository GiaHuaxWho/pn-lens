"""SQLite storage: schema, connections, fingerprints and status helpers."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

SCHEMA_VERSION = 2

# Video statuses: pending -> indexed   (or failed)
# Shot statuses:  pending -> indexed   (or failed). Text tags are optional extras (tagged_at / tag_source).
VIDEO_STATUSES = ("pending", "indexed", "failed")
SHOT_STATUSES = ("pending", "indexed", "failed")

SHOT_TYPES = ("macro", "close_up", "medium", "wide", "pov", "b_roll")
LIGHTINGS = ("bright", "moody", "natural", "warm", "dark")
BRIGHTNESS = ("dark", "normal", "bright")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS videos (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path     TEXT NOT NULL UNIQUE,
    file_hash     TEXT NOT NULL,
    file_size     INTEGER,
    duration_sec  REAL,
    width         INTEGER,
    height        INTEGER,
    fps           REAL,
    orientation   TEXT CHECK (orientation IN ('vertical','horizontal','square')),
    has_audio     INTEGER,
    status        TEXT NOT NULL DEFAULT 'pending',
    error_msg     TEXT,
    indexed_at    TEXT
);
CREATE INDEX IF NOT EXISTS idx_videos_hash   ON videos(file_hash);
CREATE INDEX IF NOT EXISTS idx_videos_status ON videos(status);

CREATE TABLE IF NOT EXISTS shots (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,  -- never reuse ids agents may hold
    video_id           INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    shot_index         INTEGER NOT NULL,
    start_sec          REAL NOT NULL,
    end_sec            REAL NOT NULL,
    duration_sec       REAL NOT NULL,
    -- local, computed at ingest
    keyframe_path      TEXT,
    sharpness_score    REAL,
    is_blurry          INTEGER,
    brightness_value   REAL,
    brightness         TEXT,
    motion_score       REAL,
    clip_embedding     BLOB,
    clip_model         TEXT,
    -- optional text tags (filled by `search --rerank` or `tag-batch`)
    description_vi     TEXT,
    description_en     TEXT,
    action             TEXT,
    subject            TEXT,
    shot_type          TEXT,
    lighting           TEXT,
    quality_score      INTEGER,
    has_text_overlay   INTEGER,
    has_watermark      INTEGER,
    tags_vi            TEXT,
    tags_en            TEXT,
    search_text_norm   TEXT,
    tag_source         TEXT,
    tagged_at          TEXT,
    status             TEXT NOT NULL DEFAULT 'pending',
    error_msg          TEXT,
    updated_at         TEXT,
    UNIQUE (video_id, shot_index)
);
CREATE INDEX IF NOT EXISTS idx_shots_video  ON shots(video_id);
CREATE INDEX IF NOT EXISTS idx_shots_status ON shots(status);

CREATE VIRTUAL TABLE IF NOT EXISTS shots_fts USING fts5(
    description_vi, description_en, action, subject, tags_vi, tags_en, search_text_norm,
    content='shots', content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS shots_ai AFTER INSERT ON shots BEGIN
    INSERT INTO shots_fts(rowid, description_vi, description_en, action, subject, tags_vi, tags_en, search_text_norm)
    VALUES (new.id, new.description_vi, new.description_en, new.action, new.subject, new.tags_vi, new.tags_en, new.search_text_norm);
END;
CREATE TRIGGER IF NOT EXISTS shots_ad AFTER DELETE ON shots BEGIN
    INSERT INTO shots_fts(shots_fts, rowid, description_vi, description_en, action, subject, tags_vi, tags_en, search_text_norm)
    VALUES ('delete', old.id, old.description_vi, old.description_en, old.action, old.subject, old.tags_vi, old.tags_en, old.search_text_norm);
END;
CREATE TRIGGER IF NOT EXISTS shots_au AFTER UPDATE OF
    description_vi, description_en, action, subject, tags_vi, tags_en, search_text_norm ON shots BEGIN
    INSERT INTO shots_fts(shots_fts, rowid, description_vi, description_en, action, subject, tags_vi, tags_en, search_text_norm)
    VALUES ('delete', old.id, old.description_vi, old.description_en, old.action, old.subject, old.tags_vi, old.tags_en, old.search_text_norm);
    INSERT INTO shots_fts(rowid, description_vi, description_en, action, subject, tags_vi, tags_en, search_text_norm)
    VALUES (new.id, new.description_vi, new.description_en, new.action, new.subject, new.tags_vi, new.tags_en, new.search_text_norm);
END;

CREATE TABLE IF NOT EXISTS usage_log (
    id          INTEGER PRIMARY KEY,
    shot_id     INTEGER NOT NULL REFERENCES shots(id) ON DELETE CASCADE,
    project_id  TEXT,
    channel     TEXT,
    used_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_usage_shot    ON usage_log(shot_id);
CREATE INDEX IF NOT EXISTS idx_usage_channel ON usage_log(channel, used_at);
"""


class FTS5Unavailable(RuntimeError):
    pass


class SchemaMismatch(RuntimeError):
    pass


def connect(db_path: str | os.PathLike, create: bool = True) -> sqlite3.Connection:
    db_path = Path(db_path)
    if not create and not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path} (run `fidx ingest` first)")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    old = None
    try:
        old = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    except sqlite3.OperationalError:
        pass
    if old is not None and int(old[0]) != SCHEMA_VERSION:
        conn.close()
        raise SchemaMismatch(f"{db_path} uses index schema v{old[0]}, this fidx needs v{SCHEMA_VERSION}. "
                             "Re-index into a new --db file (source videos are untouched).")
    try:
        conn.executescript(SCHEMA)
    except sqlite3.OperationalError as exc:
        if "fts5" in str(exc).lower():
            raise FTS5Unavailable("Your Python's SQLite build lacks FTS5; use Python 3.10+ from python.org") from exc
        raise
    conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
    conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('clip_version', '0')")
    conn.commit()
    return conn


def db_dir(conn: sqlite3.Connection) -> Path:
    row = conn.execute("PRAGMA database_list").fetchone()
    return Path(row["file"]).parent if row and row["file"] else Path.cwd()


def cache_root(conn: sqlite3.Connection) -> Path:
    d = db_dir(conn) / ".fidx_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def frames_dir(conn: sqlite3.Connection) -> Path:
    d = cache_root(conn) / "frames"
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_path(conn: sqlite3.Connection, rel: Optional[str]) -> Optional[str]:
    if not rel:
        return None
    p = Path(rel)
    return str(p if p.is_absolute() else (db_dir(conn) / p).resolve())


def rel_path(conn: sqlite3.Connection, p: str | Path) -> str:
    return os.path.relpath(p, db_dir(conn)).replace("\\", "/")


def now_iso() -> str:
    import datetime as _dt

    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def bump_clip_version(conn: sqlite3.Connection) -> None:
    """Invalidates the on-disk CLIP matrix cache used by search."""
    conn.execute("UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key='clip_version'")


def clip_version(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT value FROM meta WHERE key='clip_version'").fetchone()
    return int(row[0]) if row else 0


# ---------------------------------------------------------------- fingerprint

def file_fingerprint(path: str | os.PathLike, chunk: int = 64 * 1024) -> str:
    """Fast fingerprint: file size + sha256 of the first and last 64KB."""
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha256()
    h.update(str(size).encode())
    with path.open("rb") as f:
        h.update(f.read(chunk))
        if size > chunk:
            f.seek(max(size - chunk, chunk))
            h.update(f.read(chunk))
    return f"{size}-{h.hexdigest()[:32]}"


# ---------------------------------------------------------------- embeddings

def vec_to_blob(vec: Iterable[float]) -> bytes:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    return arr.astype(np.float32).tobytes()


def blob_to_vec(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


# ---------------------------------------------------------------- row helpers

def row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for key in ("tags_vi", "tags_en"):
        if key in d:
            if isinstance(d[key], str):
                try:
                    d[key] = json.loads(d[key])
                except json.JSONDecodeError:
                    d[key] = []
            elif d[key] is None:
                d[key] = []
    for key in ("has_text_overlay", "has_watermark", "has_audio", "is_blurry"):
        if key in d and d[key] is not None:
            d[key] = bool(d[key])
    d.pop("clip_embedding", None)
    return d


def refresh_video_status(conn: sqlite3.Connection, video_id: int) -> str:
    """Derive a video's status from its shots (after scene detection succeeded)."""
    row = conn.execute("SELECT status FROM videos WHERE id=?", (video_id,)).fetchone()
    if row is None:
        return "missing"
    counts = {r["status"]: r["n"] for r in conn.execute(
        "SELECT status, COUNT(*) n FROM shots WHERE video_id=? GROUP BY status", (video_id,))}
    total = sum(counts.values())
    if total == 0:
        return row["status"]  # pending, or failed at the scene stage
    if counts.get("failed"):
        status, err = "failed", f"{counts['failed']}/{total} shots failed (use --retry-failed)"
    elif counts.get("indexed", 0) == total:
        status, err = "indexed", None
    else:
        status, err = "pending", None
    conn.execute("UPDATE videos SET status=?, error_msg=?, indexed_at=? WHERE id=?",
                 (status, err, now_iso(), video_id))
    return status


def compute_stats(conn: sqlite3.Connection, top_tags: int = 20) -> dict[str, Any]:
    q = lambda sql, *a: conn.execute(sql, a).fetchone()[0]  # noqa: E731
    video_status = {r[0]: r[1] for r in conn.execute("SELECT status, COUNT(*) FROM videos GROUP BY status")}
    shot_status = {r[0]: r[1] for r in conn.execute("SELECT status, COUNT(*) FROM shots GROUP BY status")}
    orientation = {r[0] or "unknown": r[1] for r in
                   conn.execute("SELECT orientation, COUNT(*) FROM videos GROUP BY orientation")}
    brightness = {r[0]: r[1] for r in conn.execute(
        "SELECT brightness, COUNT(*) FROM shots WHERE brightness IS NOT NULL GROUP BY 1")}
    tags = [{"tag": r[0], "count": r[1]} for r in conn.execute(
        """SELECT j.value, COUNT(*) FROM shots s, json_each(s.tags_vi) j
           WHERE s.tags_vi IS NOT NULL AND json_valid(s.tags_vi)
           GROUP BY j.value ORDER BY 2 DESC, 1 LIMIT ?""", (top_tags,))]
    tag_sources = {r[0]: r[1] for r in conn.execute(
        "SELECT tag_source, COUNT(*) FROM shots WHERE tag_source IS NOT NULL GROUP BY 1")}
    return {
        "total_videos": q("SELECT COUNT(*) FROM videos"),
        "total_shots": q("SELECT COUNT(*) FROM shots"),
        "video_status": video_status,
        "shot_status": shot_status,
        "videos_done": video_status.get("indexed", 0),
        "videos_pending": video_status.get("pending", 0),
        "videos_failed": video_status.get("failed", 0),
        "total_footage_sec": round(q("SELECT IFNULL(SUM(duration_sec),0) FROM videos"), 2),
        "indexed_shot_sec": round(q("SELECT IFNULL(SUM(duration_sec),0) FROM shots WHERE status='indexed'"), 2),
        "clip_embedded": q("SELECT COUNT(*) FROM shots WHERE clip_embedding IS NOT NULL"),
        "blurry_shots": q("SELECT COUNT(*) FROM shots WHERE is_blurry=1"),
        "brightness": brightness,
        "orientation": orientation,
        "tagged_shots": q("SELECT COUNT(*) FROM shots WHERE tagged_at IS NOT NULL"),
        "tag_sources": tag_sources,
        "usage_entries": q("SELECT COUNT(*) FROM usage_log"),
        "top_tags_vi": tags,
    }
