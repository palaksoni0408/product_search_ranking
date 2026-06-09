"""Convert data/training_data.csv to structured judgment JSONL.

Validates each row, deduplicates (query, product_id) pairs, and writes
data/judgments/v1/judgments.jsonl.  Each output line is:

  {"query": "...", "product_id": "...", "label": 2, "bm25_score": 14.5}

Usage:
    python scripts/generate_judgments.py [--input ...] [--out ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from product_search.schemas import Judgment

_VALID_LABELS = {0, 1, 2, 3}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate judgment JSONL from training CSV")
    parser.add_argument("--input", default="data/training_data.csv")
    parser.add_argument("--out", default="data/judgments/v1/judgments.jsonl")
    args = parser.parse_args()

    src = Path(args.input)
    out = Path(args.out)

    if not src.exists():
        print(f"ERROR: {src} not found", file=sys.stderr)
        sys.exit(1)

    out.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    skipped = dup = 0

    with open(src, newline="", encoding="utf-8") as f:
        for lineno, row in enumerate(csv.DictReader(f), start=2):
            try:
                label = int(row["label"])
            except (KeyError, ValueError):
                print(f"[SKIP] line {lineno}: invalid label {row.get('label')!r}", file=sys.stderr)
                skipped += 1
                continue

            if label not in _VALID_LABELS:
                print(f"[SKIP] line {lineno}: label {label} out of range 0-3", file=sys.stderr)
                skipped += 1
                continue

            query = row.get("query", "").strip()
            product_id = str(row.get("product_id", "")).strip()
            if not query or not product_id:
                skipped += 1
                continue

            key = (query, product_id)
            if key in seen:
                dup += 1
                continue
            seen.add(key)

            try:
                bm25_score = float(row.get("bm25_score") or 0.0)
            except ValueError:
                bm25_score = 0.0

            judgment = Judgment(
                query=query,
                product_id=product_id,
                label=label,
                bm25_score=bm25_score,
            )
            rows.append(judgment.model_dump())

    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    unique_queries = len({r["query"] for r in rows})
    print(f"Written {len(rows)} judgments ({unique_queries} queries) to {out}")
    if skipped:
        print(f"  Skipped {skipped} invalid rows", file=sys.stderr)
    if dup:
        print(f"  Dropped {dup} duplicate (query, product_id) pairs")


if __name__ == "__main__":
    main()
