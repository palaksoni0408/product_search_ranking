"""Cross-encoder neural re-ranker (§9).

Takes the top-M candidates from LTR and produces a final relevance score by
running a cross-encoder over (query, product_text) pairs.  Much slower than
bi-encoder but higher-quality signal — applied to a small candidate set only.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2  (config.yaml models.cross_encoder)
Input: list of (query_str, product_text_str) pairs
Output: float32 array of scores, higher = more relevant
"""

from __future__ import annotations

import numpy as np

from product_search.api.errors import ModelLoadError
from product_search.logging_setup import get_logger
from product_search.schemas import Candidate

logger = get_logger(__name__)

# How many characters of description to include in product text
_DESC_CHARS = 300


def _product_text(source: dict) -> str:
    title = source.get("title") or ""
    desc = source.get("description") or ""
    brand = source.get("brand") or ""
    parts = [title]
    if brand and brand.lower() not in title.lower():
        parts.append(brand)
    if desc:
        parts.append(desc[:_DESC_CHARS])
    return " | ".join(p for p in parts if p)


class CrossEncoderReranker:
    """Lazy-loading cross-encoder re-ranker.

    Calling rerank() loads the model on first use.
    Failures are caught and re-raised so the pipeline can degrade gracefully.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self._model_name = model_name
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers.cross_encoder import CrossEncoder  # type: ignore[import]
            self._model = CrossEncoder(self._model_name)
            logger.info("reranker_loaded", model=self._model_name)
        except Exception as exc:
            raise ModelLoadError(f"Failed to load cross-encoder {self._model_name}: {exc}") from exc

    def rerank(
        self,
        query: str,
        candidates: list[Candidate],
    ) -> list[tuple[Candidate, float]]:
        """Score and sort candidates by cross-encoder relevance.

        Returns list of (candidate, score) sorted descending by score.
        Raises ModelLoadError on model failure (caller should fall back to LTR order).
        """
        if not candidates:
            return []

        self._load()

        pairs = [(query, _product_text(c.source)) for c in candidates]
        scores: np.ndarray = self._model.predict(pairs)  # type: ignore[union-attr]
        scores = np.asarray(scores, dtype=np.float32)

        ranked = sorted(
            zip(candidates, scores.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked

    @property
    def model_name(self) -> str:
        return self._model_name

    def is_loaded(self) -> bool:
        return self._model is not None
