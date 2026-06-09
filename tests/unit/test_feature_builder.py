"""Unit tests for FeatureBuilder (without heavy ML models)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from product_search.features.feature_builder import FeatureBuilder
from product_search.schemas import Candidate, QueryFilters, QueryPlan

CONFIG_DIR = Path("config")
FEATURE_STORE_DIR = Path("feature_store")  # may not exist; load_models=False skips I/O


def _builder() -> FeatureBuilder:
    return FeatureBuilder.from_config(CONFIG_DIR, FEATURE_STORE_DIR, load_models=False)


def _plan(clean_text: str = "gaming mouse", brand: str | None = None, category: str | None = None) -> QueryPlan:
    return QueryPlan(
        raw=clean_text,
        clean_text=clean_text,
        brand=brand,
        category=category,
    )


def _cand(
    product_id: str = "42",
    bm25_score: float = 8.0,
    price: float = 1500.0,
    rating: float = 4.2,
    num_ratings: int = 200,
    category: str = "mouse",
) -> Candidate:
    return Candidate(
        product_id=product_id,
        bm25_score=bm25_score,
        source={
            "product_id": product_id,
            "title": "Logitech G502 gaming mouse",
            "brand": "Logitech",
            "category": category,
            "price": price,
            "rating": rating,
            "num_ratings": num_ratings,
            "num_orders_30d": 50,
            "in_stock": True,
        },
    )


class TestFeatureBuilderInit:
    def test_from_config_no_models(self):
        b = _builder()
        assert b.n_features == 18

    def test_feature_names_match_yaml_order(self):
        b = _builder()
        expected_first_five = [
            "bm25_score", "bm25_title", "title_exact_match",
            "query_term_coverage", "query_len",
        ]
        assert b.feature_names[:5] == expected_first_five

    def test_schema_version_is_one(self):
        b = _builder()
        assert b.schema_version == 1

    def test_check_schema_version_ok(self):
        b = _builder()
        b.check_schema_version(1)  # should not raise

    def test_check_schema_version_mismatch(self):
        from product_search.api.errors import FeatureSchemaError
        b = _builder()
        with pytest.raises(FeatureSchemaError):
            b.check_schema_version(99)


class TestBuildMatrix:
    def test_shape(self):
        b = _builder()
        matrix = b.build_matrix(_plan(), [_cand(), _cand("43")])
        assert matrix.shape == (2, 18)
        assert matrix.dtype == np.float32

    def test_empty_candidates(self):
        b = _builder()
        matrix = b.build_matrix(_plan(), [])
        assert matrix.shape == (0, 18)

    def test_bm25_score_in_matrix(self):
        b = _builder()
        matrix = b.build_matrix(_plan(), [_cand(bm25_score=9.5)])
        idx = b.feature_names.index("bm25_score")
        assert matrix[0, idx] == pytest.approx(9.5)

    def test_in_stock_default(self):
        b = _builder()
        matrix = b.build_matrix(_plan(), [_cand()])
        idx = b.feature_names.index("in_stock")
        assert matrix[0, idx] == pytest.approx(1.0)

    def test_semantic_features_are_nan_without_model(self):
        b = _builder()
        matrix = b.build_matrix(_plan(), [_cand()])
        sem_idx = b.feature_names.index("semantic_sim")
        sem_t_idx = b.feature_names.index("semantic_sim_title")
        assert math.isnan(matrix[0, sem_idx])
        assert math.isnan(matrix[0, sem_t_idx])

    def test_bm25_title_nan_when_absent(self):
        b = _builder()
        matrix = b.build_matrix(_plan(), [_cand()])
        idx = b.feature_names.index("bm25_title")
        assert math.isnan(matrix[0, idx])


class TestBuildVector:
    def test_is_1d(self):
        b = _builder()
        vec = b.build_vector(_plan(), _cand())
        assert vec.ndim == 1
        assert len(vec) == 18

    def test_matches_matrix_row(self):
        b = _builder()
        cand = _cand()
        vec = b.build_vector(_plan(), cand)
        matrix = b.build_matrix(_plan(), [cand])
        np.testing.assert_array_equal(vec, matrix[0])


class TestBuildRecords:
    def test_returns_list_of_dicts(self):
        b = _builder()
        records = b.build_records(_plan(), [_cand(), _cand("43")])
        assert len(records) == 2
        assert isinstance(records[0], dict)

    def test_dict_has_all_features(self):
        b = _builder()
        records = b.build_records(_plan(), [_cand()])
        assert set(records[0].keys()) == set(b.feature_names)

    def test_bm25_score_correct(self):
        b = _builder()
        records = b.build_records(_plan(), [_cand(bm25_score=7.7)])
        assert records[0]["bm25_score"] == pytest.approx(7.7)
