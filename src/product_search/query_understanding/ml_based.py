"""Stub for future NER-based QueryUnderstanding implementation.

Selected only when config sets query_understanding.engine = 'ml'.
Will be replaced with a fine-tuned token classifier in a future phase.
"""

from __future__ import annotations

from product_search.query_understanding.base import QueryUnderstanding
from product_search.schemas import QueryPlan


class MLBasedQueryUnderstanding(QueryUnderstanding):
    """Placeholder — raises NotImplementedError until the NER model is trained."""

    def parse(self, raw: str) -> QueryPlan:
        raise NotImplementedError(
            "ML-based query understanding is not yet implemented. "
            "Set query_understanding.engine = 'rule' in config."
        )
