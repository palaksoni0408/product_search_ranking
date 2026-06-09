"""Data quality report for the product catalog.

Reads catalog.jsonl (or products.csv as fallback) and emits
reports/data_quality.json with null rates, duplicates, category
distribution, price outliers, and text-length histograms.

Usage:
    python scripts/data_quality.py [--catalog data/catalog/v1/catalog.jsonl]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def _load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _iqr_bounds(values: list[float], k: float = 1.5) -> tuple[float, float]:
    q1, q3 = float(np.percentile(values, 25)), float(np.percentile(values, 75))
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def _histogram(values: list[float], bins: int = 10) -> dict:
    counts, edges = np.histogram(values, bins=bins)
    return {
        "bins": [round(float(e), 2) for e in edges.tolist()],
        "counts": counts.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Data quality report")
    parser.add_argument("--catalog", default="data/catalog/v1/catalog.jsonl")
    parser.add_argument("--out", default="reports/data_quality.json")
    args = parser.parse_args()

    catalog_path = Path(args.catalog)
    if not catalog_path.exists():
        # Fallback to CSV
        fallback = Path("data/products.csv")
        if not fallback.exists():
            print(f"ERROR: {catalog_path} not found. Run convert_catalog.py first.", file=sys.stderr)
            sys.exit(1)
        import csv
        records = []
        with open(fallback, newline="", encoding="utf-8") as f:
            records = list(csv.DictReader(f))
        # Minimal normalisation for QA
        docs = [
            {
                "product_id": r["id"],
                "title": r["title"],
                "brand": r.get("brand") or None,
                "description": r.get("description") or None,
                "category": r["category"],
                "price": float(r["price"]) if r.get("price") else None,
                "rating": float(r["rating"]) if r.get("rating") else None,
                "num_ratings": int(r["review_count"]) if r.get("review_count") else None,
                "in_stock": True,
            }
            for r in records
        ]
    else:
        docs = _load_jsonl(catalog_path)

    n = len(docs)
    report: dict = {"total_products": n, "checks": {}}

    # ── Duplicates ────────────────────────────────────────────────────────────
    ids = [d["product_id"] for d in docs]
    dup_count = n - len(set(ids))
    report["checks"]["duplicate_product_ids"] = {
        "count": dup_count, "pass": dup_count == 0,
    }

    # ── Null / blank rates ─────────────────────────────────────────────────────
    fields = ["title", "brand", "description", "category", "price", "rating", "num_ratings"]
    null_rates = {}
    for field in fields:
        null_count = sum(1 for d in docs if not d.get(field))
        null_rates[field] = round(null_count / n, 4)
    report["checks"]["null_rates"] = null_rates

    # ── Category distribution ──────────────────────────────────────────────────
    cat_counts: Counter = Counter(d.get("category", "MISSING") for d in docs)
    thin_cats = {c: cnt for c, cnt in cat_counts.items() if cnt < 20}
    report["checks"]["category_distribution"] = {
        "counts": dict(cat_counts.most_common()),
        "thin_categories": thin_cats,
        "pass": len(thin_cats) == 0,
    }

    # ── Price outliers (IQR) per category ─────────────────────────────────────
    prices_by_cat: dict[str, list[float]] = defaultdict(list)
    for d in docs:
        if d.get("price") is not None:
            prices_by_cat[d.get("category", "MISSING")].append(float(d["price"]))

    price_outliers: dict = {}
    for cat, prices in prices_by_cat.items():
        if len(prices) < 4:
            continue
        lo, hi = _iqr_bounds(prices)
        outlier_count = sum(1 for p in prices if p < lo or p > hi)
        if outlier_count > 0:
            price_outliers[cat] = {
                "outlier_count": outlier_count,
                "iqr_range": [round(lo, 2), round(hi, 2)],
            }
    report["checks"]["price_outliers_by_category"] = price_outliers

    # ── Text length histograms ────────────────────────────────────────────────
    title_lens = [len(d.get("title", "").split()) for d in docs]
    desc_lens = [len(d.get("description", "").split()) for d in docs if d.get("description")]
    report["checks"]["text_lengths"] = {
        "title_tokens": {
            "min": int(np.min(title_lens)),
            "mean": round(float(np.mean(title_lens)), 1),
            "max": int(np.max(title_lens)),
            "histogram": _histogram(title_lens),
        },
        "description_tokens": {
            "n_with_description": len(desc_lens),
            "mean": round(float(np.mean(desc_lens)), 1) if desc_lens else 0,
        },
    }

    # ── Brand cardinality ─────────────────────────────────────────────────────
    brand_counts: Counter = Counter(d.get("brand") or "NONE" for d in docs)
    top_10 = dict(brand_counts.most_common(10))
    report["checks"]["brand_cardinality"] = {
        "unique_brands": len(brand_counts),
        "top_10": top_10,
    }

    # ── Summary ───────────────────────────────────────────────────────────────
    passed = sum(
        1 for v in report["checks"].values()
        if isinstance(v, dict) and v.get("pass") is True
    )
    total_gates = sum(
        1 for v in report["checks"].values()
        if isinstance(v, dict) and "pass" in v
    )
    report["summary"] = {
        "gates_passed": passed,
        "gates_total": total_gates,
        "ok": passed == total_gates,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"QA report -> {out}  (gates: {passed}/{total_gates})")
    if not report["summary"]["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
