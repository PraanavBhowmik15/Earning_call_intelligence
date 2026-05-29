"""Minimal numpy-backed vector store.

Keeps the dependency surface small — sentence-transformers is optional,
faiss is optional. For the corpus sizes involved (tens of thousands of
earnings-call paragraphs at most) a straight numpy dot-product is plenty fast.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class VectorRecord:
    id: str
    text: str
    vector: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._ids: list[str] = []
        self._texts: list[str] = []
        self._metadata: list[dict[str, Any]] = []
        self._matrix: np.ndarray | None = None  # (N, dim), rows are L2-normalized

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        vecs = np.vstack([r.vector.reshape(1, -1) for r in records]).astype(np.float32)
        # L2 normalize so dot product == cosine similarity
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
        vecs = vecs / norms
        if self._matrix is None:
            self._matrix = vecs
        else:
            self._matrix = np.vstack([self._matrix, vecs])
        for r in records:
            self._ids.append(r.id)
            self._texts.append(r.text)
            self._metadata.append(r.metadata)

    def search(self, query_vec: np.ndarray, k: int = 3, filter_fn=None) -> list[tuple[float, VectorRecord]]:
        if self._matrix is None or self._matrix.shape[0] == 0:
            return []
        q = query_vec.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-9)
        sims = self._matrix @ q
        # Optional metadata filter
        if filter_fn is not None:
            mask = np.array(
                [filter_fn(self._metadata[i]) for i in range(len(self._metadata))],
                dtype=bool,
            )
            sims = np.where(mask, sims, -np.inf)
        idxs = np.argsort(-sims)[:k]
        results: list[tuple[float, VectorRecord]] = []
        for i in idxs:
            if not np.isfinite(sims[i]):
                continue
            results.append(
                (
                    float(sims[i]),
                    VectorRecord(
                        id=self._ids[i],
                        text=self._texts[i],
                        vector=self._matrix[i],
                        metadata=self._metadata[i],
                    ),
                )
            )
        return results
