"""Build Elasticsearch filter clauses from a QueryPlan.

Filters are hard constraints (zero scoring impact).
Category and brand are NOT hard-filtered here — they become should-boosts
in the retriever to protect recall (SDD §6.6).
"""

from __future__ import annotations

from product_search.schemas import QueryPlan


def build_filters(plan: QueryPlan) -> list[dict]:
    """Return a list of ES filter clauses for the given query plan.

    Only numeric/availability constraints become hard filters.
    """
    clauses: list[dict] = []

    if plan.filters.in_stock:
        clauses.append({"term": {"in_stock": True}})

    price_min = plan.filters.price_min
    price_max = plan.filters.price_max

    if price_min is not None and price_max is not None:
        clauses.append({"range": {"price": {"gte": price_min, "lte": price_max}}})
    elif price_max is not None:
        clauses.append({"range": {"price": {"lte": price_max}}})
    elif price_min is not None:
        clauses.append({"range": {"price": {"gte": price_min}}})

    return clauses
