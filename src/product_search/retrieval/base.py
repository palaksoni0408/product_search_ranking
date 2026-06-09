"""Abstract Retriever interface — Strategy pattern for retrieval backends."""

from __future__ import annotations

from abc import ABC, abstractmethod

from product_search.schemas import Candidate, QueryPlan


class Retriever(ABC):
    """Contract for all retrieval backends (BM25/ES, dense, hybrid)."""

    @abstractmethod
    def retrieve(self, plan: QueryPlan, k: int) -> list[Candidate]:
        """Return up to k candidates for the given query plan.

        Raises:
            UpstreamError: if the underlying store is unreachable.
        """
