"""Extract unique queries from data/training_data.csv → data/queries/v1/queries.jsonl.

Each output record includes the query string and how many candidate judgments it has.

Usage:
    python scripts/extract_queries.py [--training data/training_data.csv] [--out data/queries/v1/queries.jsonl]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract queries → queries.jsonl")
    parser.add_argument("--training", default="data/training_data.csv")
    parser.add_argument("--out", default="data/queries/v1/queries.jsonl")
    args = parser.parse_args()

    src = Path(args.training)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    query_counts: Counter[str] = Counter()
    with open(src, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            query_counts[row["query"].strip()] += 1

    with open(out, "w", encoding="utf-8") as f:
        for i, (query, count) in enumerate(query_counts.most_common()):
            record = {
                "query_id": f"Q{i:04d}",
                "query": query,
                "num_judgments": count,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Written {len(query_counts)} unique queries to {out}")


if __name__ == "__main__":
    main()
