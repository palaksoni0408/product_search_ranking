"""Unit tests for ranking evaluation metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from product_search.eval.metrics import (
    dcg_at_k,
    mean_metric,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


class TestDcgAtK:
    def test_perfect_ranking(self):
        # labels already in best order
        labels = np.array([3, 2, 1, 0])
        result = dcg_at_k(labels, k=4)
        expected = (2**3 - 1)/math.log2(2) + (2**2 - 1)/math.log2(3) + (2**1 - 1)/math.log2(4) + 0
        assert result == pytest.approx(expected)

    def test_zero_labels(self):
        assert dcg_at_k(np.zeros(5), k=5) == pytest.approx(0.0)

    def test_k_larger_than_list(self):
        labels = np.array([2, 1])
        result = dcg_at_k(labels, k=10)
        expected = dcg_at_k(labels, k=2)
        assert result == pytest.approx(expected)

    def test_empty_list(self):
        assert dcg_at_k(np.array([]), k=5) == 0.0


class TestNdcgAtK:
    def test_perfect_prediction(self):
        # Score in order of decreasing label → perfect NDCG
        y_true = np.array([3, 1, 2, 0])
        y_score = np.array([4, 2, 3, 1])   # rank: 3→2→1→0 labels
        assert ndcg_at_k(y_true, y_score, k=4) == pytest.approx(1.0)

    def test_worst_prediction(self):
        # Score in reverse order of label → worst NDCG
        y_true = np.array([3, 2, 1, 0])
        y_score = np.array([1, 2, 3, 4])   # scores reversed
        val = ndcg_at_k(y_true, y_score, k=4)
        assert val < 1.0
        assert val >= 0.0

    def test_all_irrelevant(self):
        y_true = np.zeros(5)
        y_score = np.arange(5, dtype=float)
        assert ndcg_at_k(y_true, y_score, k=5) == pytest.approx(0.0)

    def test_single_relevant_at_top(self):
        y_true = np.array([3, 0, 0, 0])
        y_score = np.array([4, 1, 2, 3])
        # Best result at rank 1 → NDCG = 1.0
        assert ndcg_at_k(y_true, y_score, k=4) == pytest.approx(1.0)

    def test_single_relevant_at_bottom(self):
        y_true = np.array([3, 0, 0, 0])
        y_score = np.array([1, 2, 3, 4])   # relevant item scored lowest
        val = ndcg_at_k(y_true, y_score, k=4)
        assert 0.0 < val < 1.0


class TestPrecisionAtK:
    def test_all_relevant(self):
        y_true = np.array([2, 2, 2, 2])
        y_score = np.array([4, 3, 2, 1])
        assert precision_at_k(y_true, y_score, k=4) == pytest.approx(1.0)

    def test_half_relevant(self):
        y_true = np.array([2, 0, 2, 0])
        y_score = np.array([4, 3, 2, 1])  # order: 2, 0, 2, 0
        # top-2: labels [2, 0] → 1 relevant → P@2 = 0.5
        assert precision_at_k(y_true, y_score, k=2) == pytest.approx(0.5)

    def test_threshold(self):
        y_true = np.array([3, 2, 1, 0])
        y_score = np.array([4, 3, 2, 1])
        # threshold=2: relevant = {3,2} → top-2 both relevant → P@2=1.0
        assert precision_at_k(y_true, y_score, k=2, relevant_threshold=2) == pytest.approx(1.0)


class TestRecallAtK:
    def test_full_recall(self):
        y_true = np.array([1, 0, 0, 0])
        y_score = np.array([4, 3, 2, 1])  # only relevant item at top
        assert recall_at_k(y_true, y_score, k=1) == pytest.approx(1.0)

    def test_zero_recall(self):
        y_true = np.array([0, 0, 1])
        y_score = np.array([4, 3, 2])   # relevant item ranked last
        assert recall_at_k(y_true, y_score, k=1) == pytest.approx(0.0)

    def test_no_relevant_docs(self):
        y_true = np.zeros(4)
        y_score = np.array([4, 3, 2, 1])
        assert recall_at_k(y_true, y_score, k=4) == pytest.approx(0.0)


class TestMrr:
    def test_first_result_relevant(self):
        y_true = np.array([2, 0, 0])
        y_score = np.array([3, 2, 1])
        assert mrr(y_true, y_score) == pytest.approx(1.0)

    def test_second_result_relevant(self):
        y_true = np.array([0, 2, 0])
        y_score = np.array([3, 2, 1])
        assert mrr(y_true, y_score) == pytest.approx(0.5)

    def test_no_relevant(self):
        y_true = np.zeros(3)
        y_score = np.array([3, 2, 1])
        assert mrr(y_true, y_score) == pytest.approx(0.0)


class TestMeanMetric:
    def test_averages_over_queries(self):
        yt_list = [np.array([1, 0]), np.array([0, 1])]
        ys_list = [np.array([2, 1]), np.array([2, 1])]
        # first query: relevant at rank 1 → ndcg=1.0
        # second query: relevant at rank 2 → ndcg<1.0
        result = mean_metric(yt_list, ys_list, ndcg_at_k, k=2)
        assert 0.0 < result < 1.0

    def test_empty_list(self):
        assert mean_metric([], [], ndcg_at_k, k=10) == 0.0
