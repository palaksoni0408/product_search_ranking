"""Docker bootstrap job for preparing Elasticsearch and feature artifacts."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
CONFIG_DIR = Path(os.environ.get("CONFIG_DIR", "/config"))
FEATURE_STORE_DIR = Path(os.environ.get("FEATURE_STORE_DIR", "/feature_store"))
ES_HOST = os.environ.get("ES_HOST", "http://elasticsearch:9200")


def _run(args: list[str]) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, cwd=str(APP_DIR), check=True)


def main() -> None:
    catalog_csv = DATA_DIR / "products.csv"
    catalog_jsonl = DATA_DIR / "catalog" / "v1" / "catalog.jsonl"
    taxonomy_yaml = CONFIG_DIR / "taxonomy.yaml"
    mapping_json = CONFIG_DIR / "es_mapping.json"
    popularity_json = FEATURE_STORE_DIR / "popularity" / "v1" / "popularity.json"
    embeddings_index = FEATURE_STORE_DIR / "embeddings" / "v1" / "index.json"

    if catalog_csv.exists():
        _run([
            sys.executable,
            "scripts/convert_catalog.py",
            "--catalog",
            str(catalog_csv),
            "--taxonomy",
            str(taxonomy_yaml),
            "--out",
            str(catalog_jsonl),
        ])
    elif not catalog_jsonl.exists():
        raise FileNotFoundError(
            f"Neither {catalog_csv} nor {catalog_jsonl} exists; cannot bootstrap catalog"
        )

    _run([
        sys.executable,
        "scripts/index_catalog.py",
        "--catalog",
        str(catalog_jsonl),
        "--mapping",
        str(mapping_json),
        "--es-host",
        ES_HOST,
    ])

    _run([
        sys.executable,
        "scripts/build_popularity.py",
        "--catalog",
        str(catalog_jsonl),
        "--out",
        str(popularity_json),
    ])

    if os.environ.get("SKIP_EMBEDDINGS", "").lower() in {"1", "true", "yes"}:
        print("Skipping embeddings because SKIP_EMBEDDINGS is set", flush=True)
    elif embeddings_index.exists():
        print(f"Embeddings already present: {embeddings_index}", flush=True)
    else:
        _run([
            sys.executable,
            "scripts/build_embeddings.py",
            "--catalog",
            str(catalog_jsonl),
            "--out",
            str(embeddings_index.parent),
        ])

    print("Bootstrap complete", flush=True)


if __name__ == "__main__":
    main()
