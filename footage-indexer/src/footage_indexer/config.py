"""Configuration: fidx.yaml (taxonomy, providers, thresholds) + .env / .env.local (API keys)."""

from __future__ import annotations

import os
import shutil
from importlib import resources
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Secrets(BaseSettings):
    """API keys and environment overrides, read from the process env, ./.env and ./.env.local."""

    model_config = SettingsConfigDict(env_file=(".env", ".env.local"), env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: Optional[str] = None
    gemini_api_keys: Optional[str] = None  # comma-separated key pool, rotated on HTTP 429
    google_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None
    fidx_db: Optional[str] = None
    fidx_config: Optional[str] = None
    fidx_ffmpeg_dir: Optional[str] = None
    fidx_model_dir: Optional[str] = None

    @property
    def gemini_keys(self) -> list[str]:
        keys: list[str] = []
        for k in [*(self.gemini_api_keys or "").split(","), self.gemini_api_key or "", self.google_api_key or ""]:
            k = k.strip()
            if k and k not in keys:
                keys.append(k)
        return keys


class GeminiCfg(BaseModel):
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    vision_model: str = "gemini-3.5-flash-lite"
    fallback_vision_models: list[str] = ["gemini-3.1-flash-lite", "gemini-flash-lite-latest"]


class OpenAICfg(BaseModel):
    base_url: str = "https://api.openai.com/v1"
    vision_model: str = "gpt-4o-mini"
    fallback_vision_models: list[str] = []
    json_mode: bool = True


class ProviderCfg(BaseModel):
    """Vision API — used ONLY by `search --rerank` and `tag-batch`, never by ingest."""

    vision: Literal["gemini", "openai", "mock"] = "gemini"
    fallback_to_openai: bool = True  # when every Gemini key/model is exhausted and OPENAI_API_KEY is set
    rpm: float = 10
    timeout_sec: float = 120
    max_retries: int = Field(5, ge=0)
    backoff_base_sec: float = 2.0
    backoff_max_sec: float = 60.0
    gemini: GeminiCfg = GeminiCfg()
    openai: OpenAICfg = OpenAICfg()


class ClipCfg(BaseModel):
    image_model: str = "Qdrant/clip-ViT-B-32-vision"
    text_model: str = "Qdrant/clip-ViT-B-32-text"
    cache_dir: Optional[str] = None  # default: $FIDX_MODEL_DIR or ~/.cache/fidx/models
    batch_size: int = Field(32, ge=1, le=256)
    threads: Optional[int] = None    # ONNX Runtime intra-op threads (None = all cores)


class IngestCfg(BaseModel):
    extensions: list[str] = [".mp4", ".mov", ".mkv", ".webm"]
    workers: int = Field(4, ge=1, le=32)
    min_shot: float = Field(1.5, gt=0)
    max_shot: float = Field(12.0, gt=0)
    threshold: float = Field(0.3, gt=0, lt=1)  # ffmpeg scene score (0..1); lower = more cuts
    detect_width: int = Field(320, ge=64, le=1280)
    frame_max_size: int = Field(512, ge=128, le=2048)
    frame_quality: int = Field(85, ge=10, le=100)
    blur_threshold: float = Field(60.0, ge=0)  # Laplacian variance below this -> is_blurry

    @model_validator(mode="after")
    def _check(self):
        if self.max_shot < 2 * self.min_shot:
            raise ValueError("ingest.max_shot must be at least 2x ingest.min_shot")
        self.extensions = [e.lower() if e.startswith(".") else "." + e.lower() for e in self.extensions]
        return self


class SearchCfg(BaseModel):
    clip_weight: float = Field(0.8, ge=0)  # hybrid = clip_weight * clip_norm + fts_weight * bm25_norm
    fts_weight: float = Field(0.2, ge=0)
    rerank_top: int = Field(16, ge=2, le=16)
    grid_tile: int = Field(256, ge=96, le=512)  # tile long side (px) in 4x4 grids sent to the vision API


class TagCfg(BaseModel):
    shots_per_grid: int = Field(16, ge=1, le=16)
    limit: int = Field(160, ge=1)


class Taxonomy(BaseModel):
    domain: str = "General raw video footage for short-form social media editing."
    preferred_vocabulary: dict[str, list[str]] = {}
    actions: list[str] = []
    low_quality_criteria: list[str] = []
    watermark_criteria: list[str] = []
    text_overlay_criteria: list[str] = []
    extra_instructions: str = ""


class FidxConfig(BaseModel):
    provider: ProviderCfg = ProviderCfg()
    clip: ClipCfg = ClipCfg()
    ingest: IngestCfg = IngestCfg()
    search: SearchCfg = SearchCfg()
    tag: TagCfg = TagCfg()
    taxonomy: Taxonomy = Taxonomy()
    source_path: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _drop_legacy(cls, data):
        """v0.1 configs had cloud-embedding / per-shot keys; ignore them instead of failing."""
        if isinstance(data, dict):
            prov = data.get("provider")
            if isinstance(prov, dict):
                for k in ("embedding", "embed_rpm", "embed_batch_size", "concurrency", "shots_per_request",
                          "vision_image_max"):
                    prov.pop(k, None)
                for sub in ("gemini", "openai"):
                    if isinstance(prov.get(sub), dict):
                        for k in ("embedding_model", "embedding_dim"):
                            prov[sub].pop(k, None)
            ing = data.get("ingest")
            if isinstance(ing, dict):
                for k in ("sheet_max_size", "sheet_quality"):
                    ing.pop(k, None)
                if isinstance(ing.get("threshold"), (int, float)) and ing["threshold"] >= 1:
                    ing["threshold"] = 0.3  # PySceneDetect-scale value from v0.1
            srch = data.get("search")
            if isinstance(srch, dict):
                for k in ("vector_weight", "candidate_limit"):
                    srch.pop(k, None)
        return data


def template_text(name: str) -> str:
    return resources.files("footage_indexer").joinpath("templates", name).read_text(encoding="utf-8")


def load_config(path: str | os.PathLike | None = None, secrets: Secrets | None = None) -> FidxConfig:
    """Load fidx.yaml. Lookup: explicit path > $FIDX_CONFIG > ./fidx.yaml > built-in defaults."""
    secrets = secrets or Secrets()
    for cand in (path, secrets.fidx_config, "fidx.yaml"):
        if not cand:
            continue
        p = Path(cand)
        if p.is_file():
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            cfg = FidxConfig.model_validate(data)
            cfg.source_path = str(p.resolve())
            return cfg
        if cand is path:
            raise FileNotFoundError(f"Config file not found: {p}")
    return FidxConfig()


def model_dir(cfg: FidxConfig, secrets: Secrets | None = None) -> str:
    secrets = secrets or Secrets()
    d = cfg.clip.cache_dir or secrets.fidx_model_dir or str(Path.home() / ".cache" / "fidx" / "models")
    Path(d).mkdir(parents=True, exist_ok=True)
    return d


def default_db_path(secrets: Secrets | None = None) -> str:
    secrets = secrets or Secrets()
    return secrets.fidx_db or "footage.db"


class FFmpegMissing(RuntimeError):
    pass


def find_ffmpeg(secrets: Secrets | None = None) -> tuple[str, str]:
    """Return (ffmpeg, ffprobe) executables or raise FFmpegMissing with a helpful message."""
    secrets = secrets or Secrets()
    found = []
    for name in ("ffmpeg", "ffprobe"):
        exe = None
        if secrets.fidx_ffmpeg_dir:
            for cand in (name + ".exe", name):
                p = Path(secrets.fidx_ffmpeg_dir) / cand
                if p.is_file():
                    exe = str(p)
                    break
        exe = exe or shutil.which(name)
        if not exe:
            raise FFmpegMissing(
                f"'{name}' not found. Install FFmpeg and add it to PATH, "
                f"or set FIDX_FFMPEG_DIR=<folder containing {name}> in .env"
            )
        found.append(exe)
    return found[0], found[1]
