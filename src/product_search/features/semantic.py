"""Semantic similarity feature extractor.

Uses sentence-transformers to encode queries; computes cosine similarity
against pre-computed product embeddings loaded from the feature store.

Embeddings are L2-normalised, so cosine similarity == dot product.
"""

from __future__ import annotations

import numpy as np


class SemanticExtractor:
    """Lazy-loading sentence-transformers encoder for query-time feature extraction."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self._model_name = model_name
        self._model = None

    def _load(self) -> None:
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore[import]
            self._model = SentenceTransformer(self._model_name)

    def encode(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        """Encode and L2-normalise a list of texts.  Returns (N, D) float32 array."""
        self._load()
        embs = self._model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embs.astype(np.float32)

    def cosine_sim(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two L2-normalised vectors (dot product)."""
        return float(np.dot(a.ravel(), b.ravel()))

    @property
    def model_name(self) -> str:
        return self._model_name
