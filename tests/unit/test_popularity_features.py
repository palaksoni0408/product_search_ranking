"""Unit tests for popularity and business signal feature extraction."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from product_search.features.popularity import build_popularity_features
from product_search.features.store import PopularityStats
from product_search.schemas import QueryFilters, QueryPlan


def _plan(price_min: float | None = None, price_max: float | None = None) -> QueryPlan:
    return QueryPlan(
        raw="mouse",
        clean_text="mouse",
        filters=QueryFilters(price_min=price_min, price_max=price_max),
    )


def _source(
    rating: float | None = 4.0,
    num_ratings: int = 100,
    orders_30d: int = 10,
    in_stock: bool = True,
    price: float = 1000.0,
    category: str = "mouse",
    created_at: str | None = None,
) -> dict:
    return {
        "rating": rating,
        "num_ratings": num_ratings,
        "num_orders_30d": orders_30d,
        "in_stock": in_stock,
        "price": price,
        "category": category,
        "created_at": created_at,
    }


_STATS = PopularityStats(
    global_mean_rating=3.5,
    bayesian_C=50.0,
    cat_price_p99={"mouse": 5000.0, "laptops": 100000.0},
)

_NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


class TestBayesianRating:
    def test_formula(self):
        # (4.0 * 100 + 3.5 * 50) / (100 + 50) = (400 + 175) / 150 = 3.833...
        f = build_popularity_features(_source(rating=4.0, num_ratings=100), _plan(), _STATS, _NOW)
        expected = (4.0 * 100 + 3.5 * 50) / 150
        assert f["bayesian_rating"] == pytest.approx(expected, rel=1e-5)

    def test_no_ratings_fallback_to_mean(self):
        # n=0: (4.0 * 0 + 3.5 * 50) / (0 + 50) = 3.5
        f = build_popularity_features(_source(rating=4.0, num_ratings=0), _plan(), _STATS, _NOW)
        assert f["bayesian_rating"] == pytest.approx(3.5)

    def test_no_rating_is_nan(self):
        f = build_popularity_features(_source(rating=None), _plan(), _STATS, _NOW)
        assert math.isnan(f["bayesian_rating"])
        assert math.isnan(f["rating"])

    def test_no_stats_returns_raw_rating(self):
        f = build_popularity_features(_source(rating=4.0, num_ratings=100), _plan(), None, _NOW)
        assert f["bayesian_rating"] == pytest.approx(4.0)


class TestLogCounts:
    def test_num_ratings_log(self):
        f = build_popularity_features(_source(num_ratings=99), _plan(), None, _NOW)
        assert f["num_ratings_log"] == pytest.approx(math.log1p(99))

    def test_orders_30d_log(self):
        f = build_popularity_features(_source(orders_30d=0), _plan(), None, _NOW)
        assert f["orders_30d_log"] == pytest.approx(0.0)

    def test_large_orders(self):
        f = build_popularity_features(_source(orders_30d=1000), _plan(), None, _NOW)
        assert f["orders_30d_log"] == pytest.approx(math.log1p(1000))


class TestInStock:
    def test_in_stock_true(self):
        f = build_popularity_features(_source(in_stock=True), _plan(), None, _NOW)
        assert f["in_stock"] == 1.0

    def test_in_stock_false(self):
        f = build_popularity_features(_source(in_stock=False), _plan(), None, _NOW)
        assert f["in_stock"] == 0.0


class TestPriceNorm:
    def test_below_p99(self):
        # price=1000, p99=5000 → 0.2
        f = build_popularity_features(_source(price=1000.0, category="mouse"), _plan(), _STATS, _NOW)
        assert f["price_norm"] == pytest.approx(0.2)

    def test_above_p99(self):
        f = build_popularity_features(_source(price=6000.0, category="mouse"), _plan(), _STATS, _NOW)
        assert f["price_norm"] == pytest.approx(1.2)

    def test_unknown_category_is_nan(self):
        f = build_popularity_features(_source(price=100.0, category="gadgets"), _plan(), _STATS, _NOW)
        assert math.isnan(f["price_norm"])

    def test_no_stats_is_nan(self):
        f = build_popularity_features(_source(price=100.0), _plan(), None, _NOW)
        assert math.isnan(f["price_norm"])


class TestPriceFit:
    def test_no_filter_is_one(self):
        f = build_popularity_features(_source(price=1000.0), _plan(), None, _NOW)
        assert f["price_fit"] == pytest.approx(1.0)

    def test_within_max_is_one(self):
        f = build_popularity_features(_source(price=500.0), _plan(price_max=2000.0), None, _NOW)
        assert f["price_fit"] == pytest.approx(1.0)

    def test_over_max_penalty(self):
        # price=3000, max=2000 → 2000/3000 = 0.667
        f = build_popularity_features(_source(price=3000.0), _plan(price_max=2000.0), None, _NOW)
        assert f["price_fit"] == pytest.approx(2000.0 / 3000.0)

    def test_under_min_penalty(self):
        # price=500, min=1000 → 500/1000 = 0.5
        f = build_popularity_features(_source(price=500.0), _plan(price_min=1000.0), None, _NOW)
        assert f["price_fit"] == pytest.approx(0.5)

    def test_within_range_is_one(self):
        f = build_popularity_features(
            _source(price=1500.0),
            _plan(price_min=500.0, price_max=2000.0),
            None, _NOW,
        )
        assert f["price_fit"] == pytest.approx(1.0)


class TestRecencyDays:
    def test_recent_product(self):
        created = (_NOW - timedelta(days=30)).isoformat()
        f = build_popularity_features(_source(created_at=created), _plan(), None, _NOW)
        assert f["recency_days"] == pytest.approx(30.0)

    def test_old_product(self):
        created = (_NOW - timedelta(days=365)).isoformat()
        f = build_popularity_features(_source(created_at=created), _plan(), None, _NOW)
        assert f["recency_days"] == pytest.approx(365.0)

    def test_missing_created_at_is_nan(self):
        f = build_popularity_features(_source(created_at=None), _plan(), None, _NOW)
        assert math.isnan(f["recency_days"])
