"""Popularity and business signal feature extraction.

Pure function over (candidate.source, QueryPlan, PopularityStats).

Features produced (in schema order):
  rating, num_ratings_log, orders_30d_log, bayesian_rating,
  in_stock, price_norm, price_fit, recency_days
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from product_search.features.store import PopularityStats
from product_search.schemas import QueryPlan


def build_popularity_features(
    source: dict[str, Any],
    plan: QueryPlan,
    pop_stats: PopularityStats | None,
    now: datetime | None = None,
) -> dict[str, float]:
    if now is None:
        now = datetime.now(timezone.utc)

    rating = source.get("rating")
    num_ratings = int(source.get("num_ratings") or 0)
    orders_30d = int(source.get("num_orders_30d") or 0)
    in_stock = 1.0 if source.get("in_stock", True) else 0.0
    price = float(source.get("price") or 0.0)
    category = source.get("category") or ""

    # ── Bayesian smoothed rating ──────────────────────────────────────────────
    if rating is not None:
        rating = float(rating)
        if pop_stats is not None:
            C = pop_stats.bayesian_C
            m = pop_stats.global_mean_rating
            bayesian_r = (rating * num_ratings + m * C) / (num_ratings + C)
        else:
            bayesian_r = rating
    else:
        rating = float("nan")
        bayesian_r = float("nan")

    # ── Log-transformed counts ────────────────────────────────────────────────
    num_ratings_log = math.log1p(num_ratings)
    orders_30d_log = math.log1p(orders_30d)

    # ── Normalised price per category ─────────────────────────────────────────
    if pop_stats is not None:
        p99 = pop_stats.cat_price_p99.get(category)
        price_norm = (price / p99) if (p99 and p99 > 0) else float("nan")
    else:
        price_norm = float("nan")

    # ── Price fit relative to query budget ────────────────────────────────────
    price_min = plan.filters.price_min
    price_max = plan.filters.price_max
    if price_max is not None and price > price_max and price > 0:
        price_fit = price_max / price          # penalty: goes to 0 as price >> budget
    elif price_min is not None and price < price_min and price_min > 0:
        price_fit = price / price_min          # penalty: goes to 0 as price << floor
    else:
        price_fit = 1.0

    # ── Recency (days since created_at) ───────────────────────────────────────
    created_at_str = source.get("created_at")
    if created_at_str:
        try:
            created_at = datetime.fromisoformat(
                str(created_at_str).replace("Z", "+00:00")
            )
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=timezone.utc)
            recency_days = float((now - created_at).days)
        except (ValueError, TypeError, AttributeError):
            recency_days = float("nan")
    else:
        recency_days = float("nan")

    return {
        "rating": rating,
        "num_ratings_log": num_ratings_log,
        "orders_30d_log": orders_30d_log,
        "bayesian_rating": bayesian_r,
        "in_stock": in_stock,
        "price_norm": price_norm,
        "price_fit": price_fit,
        "recency_days": recency_days,
    }
