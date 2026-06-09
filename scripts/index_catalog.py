"""Index catalog.jsonl into Elasticsearch.

Creates the products_v1 index with the configured mapping, bulk-indexes
all products, then points the `products` alias to products_v1.
Idempotent: safe to re-run (existing index is preserved; new docs are upserted).

Usage:
    python scripts/index_catalog.py [--catalog data/catalog/v1/catalog.jsonl]
                                    [--index products_v1] [--alias products]
                                    [--es-host http://localhost:9200]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from product_search.config import get_settings
from product_search.retrieval.es_client import ESClient


def _load_catalog(path: Path) -> list[dict]:
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Index catalog.jsonl → Elasticsearch")
    parser.add_argument("--catalog", default="data/catalog/v1/catalog.jsonl")
    parser.add_argument("--mapping", default="config/es_mapping.json")
    parser.add_argument("--index", default="products_v1")
    parser.add_argument("--alias", default="products")
    parser.add_argument("--es-host", default=None)
    parser.add_argument("--batch-size", type=int, default=500)
    args = parser.parse_args()

    settings = get_settings()
    es_host = args.es_host or settings.es.host

    catalog_path = Path(args.catalog)
    if not catalog_path.exists():
        print(f"ERROR: {catalog_path} not found. Run convert_catalog.py first.", file=sys.stderr)
        sys.exit(1)

    client = ESClient(es_host, username=settings.es.username, password=settings.es.password)

    # Wait for ES to be healthy (up to 60s)
    for attempt in range(12):
        if client.health():
            break
        print(f"Waiting for Elasticsearch... ({attempt + 1}/12)")
        time.sleep(5)
    else:
        print("ERROR: Elasticsearch not healthy after 60s", file=sys.stderr)
        sys.exit(1)

    print(f"Connected to Elasticsearch at {es_host}")

    # Create index if absent
    mapping_path = Path(args.mapping)
    client.create_index(args.index, mapping_path)

    # Disable refresh during bulk load
    client.set_refresh_interval(args.index, "-1")

    # Bulk index
    docs = _load_catalog(catalog_path)
    print(f"Indexing {len(docs)} products in batches of {args.batch_size}...")

    success, errors = client.bulk_index(
        args.index, docs, id_field="product_id", chunk_size=args.batch_size
    )

    # Restore refresh
    client.set_refresh_interval(args.index, "1s")
    client.refresh(args.index)

    indexed = client.doc_count(args.index)
    print(f"Indexed: success={success}, errors={errors}, total_in_index={indexed}")

    if errors > 0:
        print(f"WARNING: {errors} bulk errors occurred", file=sys.stderr)

    # Swap alias
    client.swap_alias(args.alias, args.index)
    print(f"Alias '{args.alias}' → '{args.index}'")


if __name__ == "__main__":
    main()
