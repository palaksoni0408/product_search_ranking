"""Offline evaluation of BM25 vs LTR ranking on val and test splits.

Reads pre-built feature npz files and the trained LTR model, computes
NDCG@5/10/20, Precision@10, Recall@10, and MRR for each system, and
writes a JSON report to reports/eval_results.json.

Usage:
    python scripts/run_eval.py [--features-dir ...] [--ltr-model ...] [--out ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from product_search.eval.evaluator import Evaluator
from product_search.ranking.ltr_model import LTRModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline ranking evaluation")
    parser.add_argument("--features-dir", default="data/features/v1")
    parser.add_argument("--ltr-model", default="models/ltr/v1")
    parser.add_argument("--out", default="reports/eval_results.json")
    args = parser.parse_args()

    features_dir = Path(args.features_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Load LTR model
    ltr_dir = Path(args.ltr_model)
    ltr_model = None
    if ltr_dir.exists():
        try:
            ltr_model = LTRModel.load(ltr_dir)
            print(f"LTR model loaded from {ltr_dir}  (schema_v{ltr_model.schema_version})")
        except Exception as exc:
            print(f"WARNING: could not load LTR model: {exc}", file=sys.stderr)
    else:
        print(f"WARNING: LTR model not found at {ltr_dir}, evaluating BM25 only",
              file=sys.stderr)

    evaluator = Evaluator(k_values=[5, 10, 20])
    report: dict = {}

    for split in ("val", "test"):
        split_path = features_dir / f"{split}.npz"
        if not split_path.exists():
            print(f"  Skipping {split} (not found)")
            continue

        print(f"\nEvaluating {split} split ...")
        split_report = evaluator.evaluate_split(split_path, ltr_model=ltr_model)
        report[split] = split_report

        # Pretty-print summary
        for system, sys_report in split_report["systems"].items():
            n10 = sys_report["per_k"]["@10"]
            print(
                f"  [{split}/{system}]  "
                f"NDCG@10={n10['ndcg']:.4f}  "
                f"P@10={n10['precision']:.4f}  "
                f"MRR={sys_report['mrr']:.4f}"
            )

    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nEvaluation report written to {out}")


if __name__ == "__main__":
    main()
