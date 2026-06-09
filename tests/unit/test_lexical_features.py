"""Unit tests for lexical feature extraction."""

from __future__ import annotations

import math

import pytest

from product_search.features.lexical import build_lexical_features
from product_search.schemas import Candidate, QueryFilters, QueryPlan


def _plan(
    clean_text: str = "",
    brand: str | None = None,
    category: str | None = None,
) -> QueryPlan:
    return QueryPlan(
        raw=clean_text,
        clean_text=clean_text,
        brand=brand,
        category=category,
    )


def _cand(
    product_id: str = "1",
    bm25_score: float = 5.0,
    bm25_title: float | None = None,
    title: str = "test product",
    brand: str | None = None,
    category: str | None = None,
) -> Candidate:
    return Candidate(
        product_id=product_id,
        bm25_score=bm25_score,
        bm25_title=bm25_title,
        source={
            "product_id": product_id,
            "title": title,
            "brand": brand,
            "category": category,
        },
    )


class TestBm25Features:
    def test_bm25_score_passthrough(self):
        f = build_lexical_features(_plan("mouse"), _cand(bm25_score=12.5))
        assert f["bm25_score"] == pytest.approx(12.5)

    def test_bm25_title_present(self):
        f = build_lexical_features(_plan("mouse"), _cand(bm25_title=7.3))
        assert f["bm25_title"] == pytest.approx(7.3)

    def test_bm25_title_absent_is_nan(self):
        f = build_lexical_features(_plan("mouse"), _cand(bm25_title=None))
        assert math.isnan(f["bm25_title"])


class TestTitleExactMatch:
    def test_exact_match(self):
        f = build_lexical_features(
            _plan("wireless mouse"),
            _cand(title="wireless mouse"),
        )
        assert f["title_exact_match"] == 1.0

    def test_no_exact_match(self):
        f = build_lexical_features(
            _plan("wireless mouse"),
            _cand(title="gaming wireless mouse"),
        )
        assert f["title_exact_match"] == 0.0

    def test_case_insensitive(self):
        f = build_lexical_features(
            _plan("wireless mouse"),
            _cand(title="Wireless Mouse"),
        )
        assert f["title_exact_match"] == 1.0

    def test_empty_query_no_match(self):
        f = build_lexical_features(_plan(""), _cand(title="mouse"))
        assert f["title_exact_match"] == 0.0


class TestQueryTermCoverage:
    def test_full_coverage(self):
        f = build_lexical_features(
            _plan("gaming mouse"),
            _cand(title="gaming wireless mouse"),
        )
        assert f["query_term_coverage"] == pytest.approx(1.0)

    def test_partial_coverage(self):
        f = build_lexical_features(
            _plan("gaming mouse"),
            _cand(title="mouse"),
        )
        # "gaming" not in title, "mouse" is → 1/2
        assert f["query_term_coverage"] == pytest.approx(0.5)

    def test_zero_coverage(self):
        f = build_lexical_features(
            _plan("keyboard"),
            _cand(title="wireless mouse"),
        )
        assert f["query_term_coverage"] == pytest.approx(0.0)

    def test_empty_query_zero(self):
        f = build_lexical_features(_plan(""), _cand(title="mouse"))
        assert f["query_term_coverage"] == pytest.approx(0.0)


class TestLengthFeatures:
    def test_query_len(self):
        f = build_lexical_features(_plan("gaming wireless mouse"), _cand())
        assert f["query_len"] == 3.0

    def test_title_len(self):
        f = build_lexical_features(_plan("mouse"), _cand(title="logitech mx master 3"))
        assert f["title_len"] == 4.0


class TestBrandMatch:
    def test_match(self):
        f = build_lexical_features(
            _plan("mouse", brand="Logitech"),
            _cand(brand="Logitech"),
        )
        assert f["brand_match"] == 1.0

    def test_no_match_different_brand(self):
        f = build_lexical_features(
            _plan("mouse", brand="Logitech"),
            _cand(brand="Razer"),
        )
        assert f["brand_match"] == 0.0

    def test_no_brand_in_plan(self):
        f = build_lexical_features(_plan("mouse"), _cand(brand="Logitech"))
        assert f["brand_match"] == 0.0

    def test_no_brand_in_product(self):
        f = build_lexical_features(_plan("mouse", brand="Logitech"), _cand(brand=None))
        assert f["brand_match"] == 0.0

    def test_case_insensitive_brand(self):
        f = build_lexical_features(
            _plan("mouse", brand="Logitech"),
            _cand(brand="logitech"),
        )
        assert f["brand_match"] == 1.0


class TestCategoryMatch:
    def test_match(self):
        f = build_lexical_features(
            _plan("mouse", category="mouse"),
            _cand(category="mouse"),
        )
        assert f["category_match"] == 1.0

    def test_no_match(self):
        f = build_lexical_features(
            _plan("mouse", category="mouse"),
            _cand(category="keyboard"),
        )
        assert f["category_match"] == 0.0

    def test_no_plan_category(self):
        f = build_lexical_features(_plan("mouse"), _cand(category="mouse"))
        assert f["category_match"] == 0.0
