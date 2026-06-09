"""Pre-compute popularity statistics and save to feature_store/popularity/v1/.

Reads data/catalog/v1/catalog.jsonl and computes:
  - global_mean_rating: weighted mean rating (weighted by num_ratings)
  - bayesian_C: prior weight (set to median num_ratings across rated products)
  - cat_price_p99: 99th-percentile price per category taxonomy key

These stats are consumed by FeatureBuilder at serving and training time.

Usage:
    python scripts/build_popularity.py [--catalog ...] [--out ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from product_search.features.store import PopularityStats, save_popularity


def _load_catalog(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def compute_stats(records: list[dict]) -> PopularityStats:
    # ── Global mean rating (weighted by num_ratings) ───────────────────────────
    total_weight = 0.0
    total_score = 0.0
    num_ratings_list: list[float] = []

    for r in records:
        rating = r.get("rating")
        n = int(r.get("num_ratings") or 0)
        if rating is not None and n > 0:
            total_weight += n
            total_score += float(rating) * n
            num_ratings_list.append(float(n))

    global_mean = total_score / total_weight if total_weight > 0 else 3.5

    # Bayesian C: use median of num_ratings (reasonable prior weight)
    bayesian_C = float(np.median(num_ratings_list)) if num_ratings_list else 50.0
    bayesian_C = max(bayesian_C, 1.0)  # floor at 1 to avoid division issues

    # ── Per-category price p99 ─────────────────────────────────────────────────
    prices_by_cat: dict[str, list[float]] = defaultdict(list)
    for r in records:
        price = r.get("price")
        cat = r.get("category") or "unknown"
        if price is not None:
            prices_by_cat[cat].append(float(price))

    cat_price_p99: dict[str, float] = {}
    for cat, prices in prices_by_cat.items():
        if prices:
            cat_price_p99[cat] = float(np.percentile(prices, 99))

    return PopularityStats(
        global_mean_rating=round(global_mean, 4),
        bayesian_C=round(bayesian_C, 2),
        cat_price_p99={k: round(v, 2) for k, v in cat_price_p99.items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build popularity stats")
    parser.add_argument("--catalog", default="data/catalog/v1/catalog.jsonl")
    parser.add_argument("--out", default="feature_store/popularity/v1/popularity.json")
    args = parser.parse_args()

    catalog_path = Path(args.catalog)
    if not catalog_path.exists():
        print(f"ERROR: {catalog_path} not found. Run convert_catalog.py first.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading catalog from {catalog_path} ...")
    records = _load_catalog(catalog_path)
    print(f"  {len(records)} products loaded")

    stats = compute_stats(records)
    print(f"  global_mean_rating: {stats.global_mean_rating:.4f}")
    print(f"  bayesian_C:         {stats.bayesian_C:.2f}")
    print(f"  categories with p99 prices: {len(stats.cat_price_p99)}")

    out = Path(args.out)
    save_popularity(out, stats)
    print(f"Popularity stats saved to {out}")


if __name__ == "__main__":
    main()
