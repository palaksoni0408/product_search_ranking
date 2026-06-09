"""Unit tests for LTRModel wrapper."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from product_search.api.errors import FeatureSchemaError, ModelLoadError
from product_search.ranking.ltr_model import LTRModel

_MODEL_DIR = Path("models/ltr/v1")


@pytest.fixture(scope="module")
def trained_model() -> LTRModel:
    if not (_MODEL_DIR / "model.lgb").exists():
        pytest.skip("LTR model not trained (run train_ltr.py first)")
    return LTRModel.load(_MODEL_DIR)


class TestLTRModelLoad:
    def test_loads_successfully(self, trained_model):
        assert trained_model is not None

    def test_feature_count(self, trained_model):
        assert trained_model.n_features == 18

    def test_schema_version(self, trained_model):
        assert trained_model.schema_version == 1

    def test_feature_names_populated(self, trained_model):
        assert "bm25_score" in trained_model.feature_names
        assert trained_model.feature_names[0] == "bm25_score"

    def test_missing_model_file_raises(self, tmp_path):
        (tmp_path / "metadata.json").write_text(
            json.dumps({"feature_schema_version": 1, "feature_names": ["x"]})
        )
        with pytest.raises(ModelLoadError, match="not found"):
            LTRModel.load(tmp_path)

    def test_missing_metadata_raises(self, tmp_path):
        # Create a dummy model file but no metadata
        (tmp_path / "model.lgb").write_text("dummy")
        with pytest.raises(ModelLoadError):
            LTRModel.load(tmp_path)


class TestLTRModelPredict:
    def test_predict_shape(self, trained_model):
        X = np.random.rand(5, 18).astype(np.float32)
        X[:, 8:10] = np.nan  # semantic features NaN
        scores = trained_model.predict(X)
        assert scores.shape == (5,)
        assert scores.dtype == np.float32

    def test_predict_single_row(self, trained_model):
        X = np.random.rand(18).astype(np.float32)
        scores = trained_model.predict(X)
        assert scores.shape == (1,)

    def test_predict_all_nan_column(self, trained_model):
        X = np.full((3, 18), np.nan, dtype=np.float32)
        # Only bm25_score non-NaN
        X[:, 0] = [10.0, 5.0, 1.0]
        scores = trained_model.predict(X)
        # Higher bm25 → higher score
        assert scores[0] >= scores[2]


class TestLTRModelSchemaCheck:
    def test_matching_version_ok(self, trained_model):
        trained_model.check_schema_version(1)  # no exception

    def test_mismatch_raises(self, trained_model):
        with pytest.raises(FeatureSchemaError):
            trained_model.check_schema_version(99)


class TestLTRModelSaveLoad:
    def test_roundtrip(self, trained_model, tmp_path):
        trained_model.save(tmp_path)
        assert (tmp_path / "model.lgb").exists()
        assert (tmp_path / "metadata.json").exists()

        reloaded = LTRModel.load(tmp_path)
        assert reloaded.schema_version == trained_model.schema_version
        assert reloaded.feature_names == trained_model.feature_names

        X = np.random.rand(3, 18).astype(np.float32)
        np.testing.assert_allclose(
            trained_model.predict(X),
            reloaded.predict(X),
            rtol=1e-5,
        )
