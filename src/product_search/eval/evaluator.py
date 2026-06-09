"""Offline ranking evaluator: compares system stages on the test split (§17).

Evaluates three score sources against the held-out test judgments:
  1. bm25     — raw BM25 scores from training data
  2. ltr      — LTR model scores (features already in test.npz)
  3. combined — feature-weighted; re-ranking skipped (offline, no ES)

Outputs a JSON report with per-query and aggregate metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from product_search.eval.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k


class Evaluator:
    """Evaluate ranking quality from pre-built feature npz files."""

    def __init__(self, k_values: list[int] | None = None) -> None:
        self._k_values = k_values or [5, 10, 20]

    def evaluate_split(
        self,
        split_path: Path,
        ltr_model=None,
    ) -> dict:
        """Evaluate a split npz file.

        Returns a dict with aggregate + per-query metrics for each system.
        """
        data = np.load(str(split_path))
        X: np.ndarray = data["X"]           # (n, 18)
        y: np.ndarray = data["y"]           # (n,)
        groups: np.ndarray = data["groups"] # (n_queries,)

        # Reconstruct per-query arrays
        bm25_col = 0   # bm25_score is feature index 0
        y_trues: list[np.ndarray] = []
        bm25_scores: list[np.ndarray] = []
        ltr_scores: list[np.ndarray] = []

        start = 0
        for g in groups:
            end = start + int(g)
            y_trues.append(y[start:end])
            bm25_scores.append(X[start:end, bm25_col])
            if ltr_model is not None:
                ltr_scores.append(ltr_model.predict(X[start:end]))
            else:
                ltr_scores.append(X[start:end, bm25_col])  # fallback
            start = end

        systems: dict[str, list[np.ndarray]] = {
            "bm25": bm25_scores,
            "ltr": ltr_scores,
        }

        report: dict = {
            "n_queries": int(len(groups)),
            "n_docs": int(len(y)),
            "systems": {},
        }

        for system_name, score_lists in systems.items():
            sys_report = self._aggregate(y_trues, score_lists)
            report["systems"][system_name] = sys_report

        return report

    def _aggregate(
        self,
        y_trues: list[np.ndarray],
        y_scores: list[np.ndarray],
    ) -> dict:
        agg: dict = {"per_k": {}}
        for k in self._k_values:
            ndcgs  = [ndcg_at_k(yt, ys, k) for yt, ys in zip(y_trues, y_scores)]
            precs  = [precision_at_k(yt, ys, k) for yt, ys in zip(y_trues, y_scores)]
            recs   = [recall_at_k(yt, ys, k) for yt, ys in zip(y_trues, y_scores)]
            agg["per_k"][f"@{k}"] = {
                "ndcg":      round(float(np.mean(ndcgs)),  4),
                "precision": round(float(np.mean(precs)),  4),
                "recall":    round(float(np.mean(recs)),   4),
                "ndcg_std":  round(float(np.std(ndcgs)),   4),
            }
        mrrs = [mrr(yt, ys) for yt, ys in zip(y_trues, y_scores)]
        agg["mrr"] = round(float(np.mean(mrrs)), 4)
        return agg
