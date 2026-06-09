"""BM25 retriever backed by Elasticsearch.

Builds a multi-field BM25 query with configurable field boosts, applies hard
filters via build_filters(), and falls back to a relaxation ladder when results
are sparse (§6.5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from product_search.api.errors import UpstreamError
from product_search.config import get_settings
from product_search.logging_setup import get_logger
from product_search.retrieval.base import Retriever
from product_search.retrieval.es_client import ESClient
from product_search.retrieval.filters import build_filters
from product_search.schemas import Candidate, QueryPlan

logger = get_logger(__name__)

# Fields and their default BM25 boosts (overridden by config/retrieval.yaml)
_DEFAULT_BOOSTS: dict[str, float] = {
    "title": 3.0,
    "brand": 2.0,
    "category": 2.0,
    "search_text": 1.5,
    "description": 1.0,
}

# Fields to include in the ES _source for feature building
_SOURCE_FIELDS = [
    "product_id", "title", "brand", "category", "category_display",
    "category_path", "description", "price", "rating", "num_ratings",
    "num_orders_30d", "in_stock", "created_at", "search_text",
]


@dataclass
class RetrieverConfig:
    min_candidates: int = 10
    category_boost: float = 3.0
    brand_boost: float = 2.0
    field_boosts: dict[str, float] | None = None


def _boosted_fields(boosts: dict[str, float]) -> list[str]:
    return [f"{field}^{boost}" for field, boost in boosts.items()]


class ESRetriever(Retriever):
    """BM25 retriever with field boosts, soft category/brand boost, and relaxation."""

    def __init__(
        self,
        client: ESClient,
        index_name: str,
        cfg: RetrieverConfig | None = None,
    ) -> None:
        self._client = client
        self._index = index_name
        self._cfg = cfg or RetrieverConfig()
        self._boosts = self._cfg.field_boosts or _DEFAULT_BOOSTS

    # ── Public API ────────────────────────────────────────────────────────────

    def retrieve(self, plan: QueryPlan, k: int = 100) -> list[Candidate]:
        """Retrieve top-k candidates; applies relaxation ladder if under-populated."""
        candidates = self._execute(plan, k, relax=False)
        if len(candidates) < self._cfg.min_candidates:
            logger.warning(
                "retrieval_relaxing",
                query=plan.clean_text,
                got=len(candidates),
                min=self._cfg.min_candidates,
            )
            candidates = self._execute(plan, k, relax=True)
        return candidates

    # ── Private helpers ────────────────────────────────────────────────────────

    def _execute(self, plan: QueryPlan, k: int, relax: bool) -> list[Candidate]:
        body = self._build_query(plan, k, relax)
        try:
            resp = self._client.search(self._index, body)
        except UpstreamError:
            raise

        hits = resp.get("hits", {}).get("hits", [])
        return [self._hit_to_candidate(h) for h in hits]

    def _build_query(self, plan: QueryPlan, k: int, relax: bool) -> dict[str, Any]:
        """Build the ES query dict for the given plan."""
        clean = plan.clean_text or " ".join(plan.must_terms)
        if not clean:
            clean = plan.raw

        # Hard filters (price, in_stock)
        filter_clauses = [] if relax else build_filters(plan)

        # Soft category / brand boosts
        should_clauses: list[dict] = []
        if plan.category:
            should_clauses.append(
                {"term": {"category": {"value": plan.category, "boost": self._cfg.category_boost}}}
            )
        if plan.brand and not relax:
            should_clauses.append(
                {"match": {"brand": {"query": plan.brand, "boost": self._cfg.brand_boost}}}
            )

        # When relaxing, widen price by 20%
        if relax and plan.filters.price_max is not None:
            filter_clauses.append(
                {"range": {"price": {"lte": plan.filters.price_max * 1.2}}}
            )
            if plan.filters.in_stock:
                filter_clauses.append({"term": {"in_stock": True}})

        must_clause: list[dict] = [
            {
                "multi_match": {
                    "query": clean,
                    "fields": _boosted_fields(self._boosts),
                    "type": "best_fields",
                }
            }
        ]

        query: dict[str, Any] = {
            "bool": {
                "must": must_clause,
                "filter": filter_clauses,
            }
        }
        if should_clauses:
            query["bool"]["should"] = should_clauses

        return {
            "query": query,
            "size": k,
            "_source": _SOURCE_FIELDS,
            "track_total_hits": False,
        }

    @staticmethod
    def _hit_to_candidate(hit: dict) -> Candidate:
        return Candidate(
            product_id=hit["_source"].get("product_id", hit["_id"]),
            bm25_score=float(hit.get("_score") or 0.0),
            source=hit["_source"],
        )
