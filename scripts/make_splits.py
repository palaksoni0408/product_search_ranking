"""Create query-level train/val/test splits from judgment JSONL.

Splits at the query level to prevent leakage: every judgment for a given
query lands in exactly one split.

Output:
  data/splits/train.jsonl  — 70% of queries
  data/splits/val.jsonl    — 15% of queries
  data/splits/test.jsonl   — 15% of queries
  data/splits/split_index.json — metadata: query lists + counts per split

Usage:
    python scripts/make_splits.py [--judgments ...] [--out-dir ...] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Query-level train/val/test split")
    parser.add_argument("--judgments", default="data/judgments/v1/judgments.jsonl")
    parser.add_argument("--out-dir", default="data/splits")
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    judgments_path = Path(args.judgments)
    if not judgments_path.exists():
        print(f"ERROR: {judgments_path} not found. Run generate_judgments.py first.", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out_dir)

    rows = _load_jsonl(judgments_path)
    if not rows:
        print("ERROR: no judgments loaded", file=sys.stderr)
        sys.exit(1)

    # Group judgments by query
    by_query: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_query[row["query"]].append(row)

    queries = sorted(by_query.keys())  # deterministic order before shuffle
    rng = random.Random(args.seed)
    rng.shuffle(queries)

    n = len(queries)
    n_train = round(n * args.train_frac)
    n_val = round(n * args.val_frac)
    # test gets the remainder to avoid rounding loss
    n_test = n - n_train - n_val

    if n_test < 1:
        print("ERROR: not enough queries for a test split", file=sys.stderr)
        sys.exit(1)

    train_queries = queries[:n_train]
    val_queries = queries[n_train : n_train + n_val]
    test_queries = queries[n_train + n_val :]

    splits: dict[str, list[str]] = {
        "train": train_queries,
        "val": val_queries,
        "test": test_queries,
    }

    for split_name, split_queries in splits.items():
        split_rows: list[dict] = []
        for q in split_queries:
            split_rows.extend(by_query[q])
        _write_jsonl(out_dir / f"{split_name}.jsonl", split_rows)
        print(f"  {split_name}: {len(split_queries)} queries, {len(split_rows)} judgments")

    # Write split index for traceability
    index = {
        "seed": args.seed,
        "train_frac": args.train_frac,
        "val_frac": args.val_frac,
        "splits": {
            name: {
                "queries": q_list,
                "n_queries": len(q_list),
                "n_judgments": sum(len(by_query[q]) for q in q_list),
            }
            for name, q_list in splits.items()
        },
    }
    index_path = out_dir / "split_index.json"
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False))

    total_q = len(queries)
    print(f"Split index written to {index_path}  ({total_q} total queries)")


if __name__ == "__main__":
    main()
