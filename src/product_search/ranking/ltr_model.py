"""LightGBM LambdaMART wrapper for Learning-To-Rank.

Handles model save/load, feature schema version checking, and batch scoring.
The model object is intentionally thin — hyperparameter choices live in the
training script, not here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from product_search.api.errors import FeatureSchemaError, ModelLoadError


class LTRModel:
    """Thin wrapper around a trained LightGBM ranker."""

    def __init__(
        self,
        booster: Any,               # lightgbm.Booster
        feature_names: list[str],
        schema_version: int,
        metadata: dict | None = None,
    ) -> None:
        self._booster = booster
        self._feature_names = feature_names
        self._schema_version = schema_version
        self._metadata: dict = metadata or {}

    # ── Schema / introspection ────────────────────────────────────────────────

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    @property
    def schema_version(self) -> int:
        return self._schema_version

    @property
    def n_features(self) -> int:
        return len(self._feature_names)

    def check_schema_version(self, expected: int) -> None:
        if self._schema_version != expected:
            raise FeatureSchemaError(
                f"LTR model feature_schema_version={self._schema_version}, "
                f"pipeline expects {expected}"
            )

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return relevance scores for each row in X.

        X: (n, n_features) float32/float64 — NaN values are handled natively
        by LightGBM.  Higher score → more relevant.
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self._booster.predict(X).astype(np.float32)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, model_dir: Path) -> None:
        """Save model binary + metadata JSON to model_dir."""
        model_dir.mkdir(parents=True, exist_ok=True)
        self._booster.save_model(str(model_dir / "model.lgb"))
        meta = {
            "feature_schema_version": self._schema_version,
            "feature_names": self._feature_names,
            **self._metadata,
        }
        (model_dir / "metadata.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False)
        )

    @classmethod
    def load(cls, model_dir: Path) -> "LTRModel":
        """Load model from model_dir; raises ModelLoadError on failure."""
        try:
            import lightgbm as lgb  # type: ignore[import]
        except ImportError as e:
            raise ModelLoadError("lightgbm not installed") from e

        model_path = model_dir / "model.lgb"
        meta_path = model_dir / "metadata.json"

        if not model_path.exists():
            raise ModelLoadError(f"LTR model not found: {model_path}")
        if not meta_path.exists():
            raise ModelLoadError(f"LTR metadata not found: {meta_path}")

        try:
            booster = lgb.Booster(model_file=str(model_path))
            meta = json.loads(meta_path.read_text())
        except Exception as exc:
            raise ModelLoadError(f"Failed to load LTR model: {exc}") from exc

        return cls(
            booster=booster,
            feature_names=meta.get("feature_names", []),
            schema_version=int(meta.get("feature_schema_version", 1)),
            metadata={k: v for k, v in meta.items()
                      if k not in ("feature_names", "feature_schema_version")},
        )
