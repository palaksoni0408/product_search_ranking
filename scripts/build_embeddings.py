"""Pre-compute product embeddings and save to feature_store/embeddings/v1/.

Reads data/catalog/v1/catalog.jsonl, encodes each product with all-MiniLM-L6-v2,
and saves two embedding matrices:
  - full: title + description (space-joined)
  - title: title only

Usage:
    python scripts/build_embeddings.py [--catalog ...] [--out ...] [--model ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from product_search.features.semantic import SemanticExtractor
from product_search.features.store import save_embeddings


def _load_catalog(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _make_texts(record: dict) -> tuple[str, str]:
    title = record.get("title") or ""
    desc = record.get("description") or ""
    full = f"{title}. {desc}".strip() if desc else title
    return full, title


def main() -> None:
    parser = argparse.ArgumentParser(description="Build product embeddings")
    parser.add_argument("--catalog", default="data/catalog/v1/catalog.jsonl")
    parser.add_argument("--out", default="feature_store/embeddings/v1")
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    catalog_path = Path(args.catalog)
    if not catalog_path.exists():
        print(f"ERROR: {catalog_path} not found. Run convert_catalog.py first.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading catalog from {catalog_path} ...")
    records = _load_catalog(catalog_path)
    print(f"  {len(records)} products loaded")

    product_ids = [r["product_id"] for r in records]
    full_texts, title_texts = zip(*(_make_texts(r) for r in records))

    print(f"Loading model: {args.model} ...")
    enc = SemanticExtractor(args.model)

    print("Encoding full texts ...")
    full_matrix = enc.encode(list(full_texts), batch_size=args.batch_size)
    print(f"  full_matrix: {full_matrix.shape}")

    print("Encoding title texts ...")
    title_matrix = enc.encode(list(title_texts), batch_size=args.batch_size)
    print(f"  title_matrix: {title_matrix.shape}")

    out_dir = Path(args.out)
    save_embeddings(out_dir, product_ids, full_matrix, title_matrix, model_name=args.model)
    print(f"Embeddings saved to {out_dir}/")
    print(f"  Files: embeddings_full.npy, embeddings_title.npy, index.json")


if __name__ == "__main__":
    main()
