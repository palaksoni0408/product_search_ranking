"""Unit tests for retrieval/filters.py — QueryPlan → ES filter clauses."""

from __future__ import annotations

import pytest

from product_search.retrieval.filters import build_filters
from product_search.schemas import QueryFilters, QueryPlan


def _plan(**kwargs) -> QueryPlan:
    """Build a minimal QueryPlan with the given filter kwargs."""
    filters = QueryFilters(**{k: v for k, v in kwargs.items()
                              if k in ("price_min", "price_max", "in_stock")})
    return QueryPlan(raw="test", clean_text="test", filters=filters)


class TestBuildFilters:
    def test_in_stock_always_present_by_default(self):
        clauses = build_filters(_plan(in_stock=True))
        assert any(c == {"term": {"in_stock": True}} for c in clauses)

    def test_no_in_stock_when_disabled(self):
        clauses = build_filters(_plan(in_stock=False))
        assert not any("in_stock" in str(c) for c in clauses)

    def test_price_max_only(self):
        clauses = build_filters(_plan(price_max=2000.0))
        range_clause = next(c for c in clauses if "range" in c)
        assert range_clause == {"range": {"price": {"lte": 2000.0}}}

    def test_price_min_only(self):
        clauses = build_filters(_plan(price_min=500.0))
        range_clause = next(c for c in clauses if "range" in c)
        assert range_clause == {"range": {"price": {"gte": 500.0}}}

    def test_price_range(self):
        clauses = build_filters(_plan(price_min=500.0, price_max=2000.0))
        range_clause = next(c for c in clauses if "range" in c)
        assert range_clause == {"range": {"price": {"gte": 500.0, "lte": 2000.0}}}

    def test_no_price_filter_when_none(self):
        clauses = build_filters(_plan())
        assert not any("range" in c for c in clauses)

    def test_returns_list(self):
        clauses = build_filters(_plan(price_max=1000.0))
        assert isinstance(clauses, list)
        assert all(isinstance(c, dict) for c in clauses)

    def test_stock_and_price_together(self):
        clauses = build_filters(_plan(price_max=2000.0, in_stock=True))
        types = {list(c.keys())[0] for c in clauses}
        assert "term" in types
        assert "range" in types
