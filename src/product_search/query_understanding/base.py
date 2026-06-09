"""Abstract QueryUnderstanding interface — Strategy pattern."""

from __future__ import annotations

from abc import ABC, abstractmethod

from product_search.schemas import QueryPlan


class QueryUnderstanding(ABC):
    """Contract: convert a raw query string into a structured QueryPlan."""

    @abstractmethod
    def parse(self, raw: str) -> QueryPlan:
        """Parse raw query text into a QueryPlan.

        Never raises on bad input; returns intent='empty' for blank queries.
        """
