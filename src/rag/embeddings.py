"""Embedding backend.

Prefers sentence-transformers (local model, no API call). Falls back to a
pure-numpy hashing embedder if sentence-transformers is not installed, so
the pipeline still runs in constrained environments (e.g. CI). The fallback
is obviously lower quality but keeps the RAG layer functional for demos.
"""
from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np

from config import settings


class Embedder:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.embedding_model
        self._model = None
        self._dim: int | None = None
        self._backend = "hashing"  # flipped to "sentence-transformers" on first use if available
        self._try_load_sentence_transformers()

    # ------------------------------------------------------------------ load
    def _try_load_sentence_transformers(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            self._dim = self._model.get_sentence_embedding_dimension()
            self._backend = "sentence-transformers"
        except Exception:
            # keep hashing fallback
            self._model = None
            self._dim = 384  # hashing dim
            self._backend = "hashing"

    @property
    def dim(self) -> int:
        return self._dim or 384

    @property
    def backend(self) -> str:
        return self._backend

    # ------------------------------------------------------------------ encode
    def encode(self, texts: list[str] | str) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        if self._backend == "sentence-transformers" and self._model is not None:
            vecs = self._model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
            return np.asarray(vecs, dtype=np.float32)
        return self._hashing_encode(texts)

    # ------------------------------------------------------------------ hashing
    def _hashing_encode(self, texts: Iterable[str]) -> np.ndarray:
        """Simple hashing trick: project each token onto one of `dim` buckets.

        Good enough for demo-scale RAG; swap in sentence-transformers for quality.
        """
        texts = list(texts)
        dim = self.dim
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, text in enumerate(texts):
            vec = np.zeros(dim, dtype=np.float32)
            for tok in text.lower().split():
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                idx = h % dim
                sign = 1.0 if (h // dim) % 2 == 0 else -1.0
                vec[idx] += sign
            norm = np.linalg.norm(vec) + 1e-9
            out[i] = vec / norm
        return out
