"""Batch feature extraction for LTR training data.

For each (query, product) judgment in each split:
  1. Parse query through RuleBasedQueryUnderstanding → QueryPlan
  2. Look up full product doc from catalog → Candidate source
  3. Build 18-feature vector via FeatureBuilder
  4. Assemble label + feature matrix

Output per split (data/features/v1/{split}.npz):
  X      — (n, 18) float32 feature matrix (NaN = missing value, fine for LightGBM)
  y      — (n,) int32 relevance labels (0-3)
  qids   — (n,) int32 consecutive query IDs (0, 0, ..., 1, 1, ...) within split
  groups — (n_queries,) int32 number of docs per query (LightGBM group file)

Also writes:
  data/features/v1/feature_names.json — ordered list of the 18 feature names

Usage:
    python scripts/extract_features.py [--splits-dir ...] [--catalog ...] [--out ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from product_search.features.feature_builder import FeatureBuilder
from product_search.query_understanding.rule_based import RuleBasedQueryUnderstanding
from product_search.schemas import Candidate


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_catalog(path: Path) -> dict[str, dict]:
    """Load catalog as {product_id: doc} dict."""
    catalog: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                doc = json.loads(line)
                catalog[doc["product_id"]] = doc
    return catalog


def extract_split(
    judgments: list[dict],
    catalog: dict[str, dict],
    qu: RuleBasedQueryUnderstanding,
    builder: FeatureBuilder,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract features for one split.

    Returns (X, y, qids, groups) arrays.
    """
    # Group by query, preserving order
    by_query: dict[str, list[dict]] = defaultdict(list)
    seen_queries: list[str] = []
    for j in judgments:
        q = j["query"]
        if q not in by_query:
            seen_queries.append(q)
        by_query[q].append(j)

    all_X: list[np.ndarray] = []
    all_y: list[int] = []
    all_qids: list[int] = []
    groups: list[int] = []

    missing = 0

    for qid_int, query in enumerate(seen_queries):
        plan = qu.parse(query)
        query_judgments = by_query[query]

        candidates: list[Candidate] = []
        labels: list[int] = []

        for j in query_judgments:
            pid = j["product_id"]
            doc = catalog.get(pid)
            if doc is None:
                missing += 1
                continue
            cand = Candidate(
                product_id=pid,
                bm25_score=float(j.get("bm25_score") or 0.0),
                source=doc,
            )
            candidates.append(cand)
            labels.append(int(j["label"]))

        if not candidates:
            continue

        X_query = builder.build_matrix(plan, candidates)
        all_X.append(X_query)
        all_y.extend(labels)
        all_qids.extend([qid_int] * len(candidates))
        groups.append(len(candidates))

    if missing:
        print(
            f"  [{split_name}] WARNING: {missing} judgments skipped (product not in catalog)",
            file=sys.stderr,
        )

    if not all_X:
        raise RuntimeError(f"No features extracted for split '{split_name}'")

    X = np.vstack(all_X).astype(np.float32)
    y = np.array(all_y, dtype=np.int32)
    qids = np.array(all_qids, dtype=np.int32)
    grp = np.array(groups, dtype=np.int32)
    return X, y, qids, grp


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch feature extraction for LTR")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--catalog", default="data/catalog/v1/catalog.jsonl")
    parser.add_argument("--config-dir", default="config")
    parser.add_argument("--feature-store", default="feature_store")
    parser.add_argument("--out", default="data/features/v1")
    args = parser.parse_args()

    splits_dir = Path(args.splits_dir)
    catalog_path = Path(args.catalog)
    config_dir = Path(args.config_dir)
    feature_store_dir = Path(args.feature_store)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Validate inputs
    for p in (splits_dir, catalog_path):
        if not p.exists():
            print(f"ERROR: {p} not found", file=sys.stderr)
            sys.exit(1)

    print("Loading catalog ...")
    catalog = _load_catalog(catalog_path)
    print(f"  {len(catalog)} products loaded")

    print("Initialising query understanding ...")
    qu = RuleBasedQueryUnderstanding.from_config(config_dir)

    print("Initialising feature builder ...")
    builder = FeatureBuilder.from_config(config_dir, feature_store_dir, load_models=True)
    print(f"  {builder.n_features} features, schema_version={builder.schema_version}")

    # Write feature name manifest once
    feature_names_path = out_dir / "feature_names.json"
    feature_names_path.write_text(
        json.dumps({"features": builder.feature_names, "schema_version": builder.schema_version})
    )

    # Process each split
    for split_name in ("train", "val", "test"):
        split_path = splits_dir / f"{split_name}.jsonl"
        if not split_path.exists():
            print(f"  Skipping {split_name} (not found: {split_path})")
            continue

        judgments = _load_jsonl(split_path)
        print(f"\nExtracting {split_name}: {len(judgments)} judgments ...")

        X, y, qids, groups = extract_split(judgments, catalog, qu, builder, split_name)

        out_path = out_dir / f"{split_name}.npz"
        np.savez_compressed(str(out_path), X=X, y=y, qids=qids, groups=groups)

        n_queries = len(groups)
        print(
            f"  {split_name}: {n_queries} queries, {len(y)} docs -> {out_path}"
        )
        print(
            f"  label dist: " +
            ", ".join(f"{lv}={int((y == lv).sum())}" for lv in range(4))
        )

    print(f"\nFeature extraction complete. Files in {out_dir}/")


if __name__ == "__main__":
    main()
