"""Local CLIP (ViT-B/32) image + text embeddings via fastembed / ONNX Runtime — no PyTorch, no API."""

from __future__ import annotations

import os
import threading
import warnings
from typing import Optional, Sequence

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


class ClipModel:
    """Lazy-loading wrapper. Vectors are L2-normalised float32, so cosine = dot product."""

    def __init__(self, image_model: str = "Qdrant/clip-ViT-B-32-vision",
                 text_model: str = "Qdrant/clip-ViT-B-32-text", cache_dir: Optional[str] = None,
                 threads: Optional[int] = None, batch_size: int = 32):
        self.image_model_name, self.text_model_name = image_model, text_model
        self.cache_dir, self.threads, self.batch_size = cache_dir, threads, batch_size
        self._img = self._txt = None
        self._lock = threading.Lock()

    @property
    def model_id(self) -> str:
        return f"fastembed:{self.image_model_name}"

    def _image(self):
        with self._lock:
            if self._img is None:
                from fastembed import ImageEmbedding

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self._img = ImageEmbedding(self.image_model_name, cache_dir=self.cache_dir, threads=self.threads)
            return self._img

    def _text(self):
        with self._lock:
            if self._txt is None:
                from fastembed import TextEmbedding

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self._txt = TextEmbedding(self.text_model_name, cache_dir=self.cache_dir, threads=self.threads)
            return self._txt

    @staticmethod
    def _norm(m: np.ndarray) -> np.ndarray:
        m = np.asarray(m, dtype=np.float32)
        n = np.linalg.norm(m, axis=1, keepdims=True)
        n[n == 0] = 1
        return m / n

    def embed_images(self, images: Sequence) -> np.ndarray:
        """images: file paths or PIL images."""
        if not len(images):
            return np.zeros((0, 512), np.float32)
        return self._norm(np.stack(list(self._image().embed(list(images), batch_size=self.batch_size))))

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        return self._norm(np.stack(list(self._text().embed(list(texts)))))


class MockClip:
    """Deterministic stand-in (tests only): image vector = mean colour; text vector from colour words."""

    model_id = "mock:clip"
    COLORS = {"red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1), "yellow": (1, 1, 0),
              "purple": (0.6, 0, 0.7), "white": (1, 1, 1), "black": (0.02, 0.02, 0.02)}

    def __init__(self):
        self.image_calls = 0

    def embed_images(self, images: Sequence) -> np.ndarray:
        from PIL import Image

        self.image_calls += 1
        out = []
        for im in images:
            im = im if isinstance(im, Image.Image) else Image.open(im)
            r, g, b = np.asarray(im.convert("RGB").resize((8, 8)), dtype=np.float32).reshape(-1, 3).mean(0) / 255
            out.append([r, g, b, 0.05])
        return ClipModel._norm(np.array(out))

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        out = []
        for t in texts:
            v = np.array([0, 0, 0, 0.05], np.float32)
            for word, rgb in self.COLORS.items():
                if word in t.lower():
                    v[:3] += rgb
            out.append(v)
        return ClipModel._norm(np.array(out))
