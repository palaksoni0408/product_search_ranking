"""Ranking evaluation metrics (§17).

All functions operate on a single query's labels and scores.
Use the Evaluator class for multi-query aggregation.

Supported metrics:
  ndcg_at_k   — Normalised Discounted Cumulative Gain
  precision_at_k
  recall_at_k  — fraction of relevant docs in top-k vs total relevant
  mrr          — Mean Reciprocal Rank (first relevant result)
"""

from __future__ import annotations

import math

import numpy as np


def dcg_at_k(labels: np.ndarray, k: int) -> float:
    """DCG@k for a single ranked list (labels in predicted rank order)."""
    n = min(k, len(labels))
    if n == 0:
        return 0.0
    gains = np.asarray(labels[:n], dtype=float)
    discounts = np.log2(np.arange(2, n + 2, dtype=float))
    return float(np.sum((2.0 ** gains - 1.0) / discounts))


def ndcg_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k: int = 10,
) -> float:
    """NDCG@k for a single query.

    y_true:  relevance labels (any order)
    y_score: predicted scores (same order as y_true)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)

    # Predicted order: highest score first
    pred_order = y_true[np.argsort(y_score)[::-1]]
    ideal_order = np.sort(y_true)[::-1]

    idcg = dcg_at_k(ideal_order, k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(pred_order, k) / idcg


def precision_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k: int = 10,
    relevant_threshold: int = 1,
) -> float:
    """Precision@k: fraction of top-k docs that are relevant."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    top_k_labels = y_true[np.argsort(y_score)[::-1][:k]]
    return float(np.mean(top_k_labels >= relevant_threshold))


def recall_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k: int = 10,
    relevant_threshold: int = 1,
) -> float:
    """Recall@k: fraction of all relevant docs retrieved in top-k."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n_relevant = int((y_true >= relevant_threshold).sum())
    if n_relevant == 0:
        return 0.0
    top_k_labels = y_true[np.argsort(y_score)[::-1][:k]]
    return float((top_k_labels >= relevant_threshold).sum()) / n_relevant


def mrr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    relevant_threshold: int = 1,
) -> float:
    """Reciprocal rank of the first relevant document."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    ranked_labels = y_true[np.argsort(y_score)[::-1]]
    for rank, label in enumerate(ranked_labels, start=1):
        if label >= relevant_threshold:
            return 1.0 / rank
    return 0.0


def mean_metric(
    y_true_list: list[np.ndarray],
    y_score_list: list[np.ndarray],
    metric_fn,
    **kwargs,
) -> float:
    """Average a metric function over a list of (y_true, y_score) query pairs."""
    values = [
        metric_fn(yt, ys, **kwargs)
        for yt, ys in zip(y_true_list, y_score_list)
    ]
    return float(np.mean(values)) if values else 0.0
