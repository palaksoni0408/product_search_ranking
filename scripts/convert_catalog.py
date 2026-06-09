"""Convert data/products.csv to data/catalog/v1/catalog.jsonl.

Reads the pre-supplied products.csv, maps each row through ProductRecord.from_csv_row(),
derives the taxonomy category key from the path string, and writes a JSONL file that the
indexer and feature pipeline consume.

Usage:
    python scripts/convert_catalog.py [--catalog data/products.csv] [--out data/catalog/v1/catalog.jsonl]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from product_search.config import load_yaml
from product_search.schemas import ProductRecord


def build_path_to_key(taxonomy: dict) -> dict[str, str]:
    """Return {full_path_string: taxonomy_key} for category matching."""
    return {info["path"]: key for key, info in taxonomy.items()}


def convert_row(row: dict, path_to_key: dict[str, str]) -> dict | None:
    """Convert one CSV row to a canonical catalog dict.  Returns None on parse error."""
    try:
        record = ProductRecord.from_csv_row(row)
    except Exception as exc:
        print(f"[SKIP] id={row.get('id')}: {exc}", file=sys.stderr)
        return None

    cat_path_str = row.get("category", "").strip()
    category_key = path_to_key.get(cat_path_str) or record.category.lower().replace(" ", "_")

    return {
        "product_id": record.product_id,
        "title": record.title,
        "brand": record.brand,
        "category": category_key,
        "category_display": cat_path_str,
        "category_path": record.category_path,
        "description": record.description,
        "attributes": record.attributes,
        "price": record.price,
        "currency": record.currency,
        "rating": record.rating,
        "num_ratings": record.num_ratings,
        "num_orders_30d": record.num_orders_30d,
        "in_stock": record.in_stock,
        "created_at": record.created_at.isoformat(),
        "image_url": record.image_url,
        # Keep search_text for ES indexing convenience
        "search_text": row.get("search_text", ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert products.csv → catalog.jsonl")
    parser.add_argument("--catalog", default="data/products.csv")
    parser.add_argument("--taxonomy", default="config/taxonomy.yaml")
    parser.add_argument("--out", default="data/catalog/v1/catalog.jsonl")
    args = parser.parse_args()

    src = Path(args.catalog)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    taxonomy = load_yaml(Path(args.taxonomy)).get("categories", {})
    path_to_key = build_path_to_key(taxonomy)

    accepted = skipped = 0
    rows: list[dict] = []

    with open(src, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            doc = convert_row(row, path_to_key)
            if doc is None:
                skipped += 1
            else:
                rows.append(doc)
                accepted += 1

    if skipped / max(accepted + skipped, 1) > 0.01:
        print(f"ERROR: rejection rate {skipped/(accepted+skipped):.1%} > 1%", file=sys.stderr)
        sys.exit(1)

    with open(out, "w", encoding="utf-8") as f:
        for doc in rows:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    # Compute content hash for MANIFEST
    content_hash = hashlib.sha256(out.read_bytes()).hexdigest()

    data_root = out.parents[2] if len(out.parents) >= 3 else Path("data")
    manifest_path = data_root / "MANIFEST.json"
    manifest: dict = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())

    manifest.setdefault("files", {})["catalog"] = {
        "path": str(out),
        "format": "jsonl",
        "rows": accepted,
        "sha256": content_hash,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": str(src),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    print(f"Written {accepted} products to {out}  (skipped {skipped})")
    print(f"MANIFEST updated: {manifest_path}")


if __name__ == "__main__":
    main()
