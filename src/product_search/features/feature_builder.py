"""FeatureBuilder: assembles the 18-feature vector for LTR and serving.

Feature order is the contract defined in config/features.yaml.
A mismatch between the schema version in config and the trained model raises
FeatureSchemaError at load time (checked by the pipeline).

Usage (serving):
    builder = FeatureBuilder.from_config(Path("config"), Path("feature_store"))
    matrix = builder.build_matrix(plan, candidates)  # (n, 18) float32

Usage (offline feature extraction):
    rows = builder.build_records(plan, candidates)    # list[dict]
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from product_search.api.errors import FeatureSchemaError
from product_search.config import load_yaml
from product_search.features.lexical import build_lexical_features
from product_search.features.popularity import build_popularity_features
from product_search.features.semantic import SemanticExtractor
from product_search.features.store import (
    EmbeddingStore,
    PopularityStats,
    load_embeddings,
    load_popularity,
)
from product_search.schemas import Candidate, QueryPlan


class FeatureBuilder:
    """Assembles the complete feature vector from lexical, semantic, and popularity signals."""

    # Relative paths within feature_store_dir
    _EMB_DIR_TEMPLATE = "embeddings/v1"
    _POP_PATH_TEMPLATE = "popularity/v1/popularity.json"

    def __init__(
        self,
        feature_names: list[str],
        feature_defaults: list[float],
        schema_version: int,
        semantic: SemanticExtractor | None,
        emb_store: EmbeddingStore | None,
        pop_stats: PopularityStats | None,
    ) -> None:
        self._feature_names = feature_names
        self._feature_defaults = feature_defaults
        self._schema_version = schema_version
        self._semantic = semantic
        self._emb_store = emb_store
        self._pop_stats = pop_stats
        # Build lookup: feature_name -> column index
        self._name_to_idx: dict[str, int] = {n: i for i, n in enumerate(feature_names)}

    @classmethod
    def from_config(
        cls,
        config_dir: Path,
        feature_store_dir: Path,
        model_name: str = "all-MiniLM-L6-v2",
        load_models: bool = True,
    ) -> "FeatureBuilder":
        """Build a FeatureBuilder from config directory and feature store.

        load_models: set False during unit tests to skip heavy I/O.
        """
        features_cfg = load_yaml(config_dir / "features.yaml")
        schema_version = int(features_cfg.get("feature_schema_version", 1))
        features = features_cfg.get("features", [])

        names: list[str] = []
        defaults: list[float] = []
        for f in features:
            names.append(f["name"])
            raw_default = f.get("default", 0.0)
            if raw_default != raw_default or (isinstance(raw_default, float) and math.isnan(raw_default)):
                defaults.append(float("nan"))
            else:
                try:
                    defaults.append(float(raw_default))
                except (TypeError, ValueError):
                    defaults.append(float("nan"))

        # Load semantic extractor (lazy — model loaded on first encode call)
        semantic = SemanticExtractor(model_name) if load_models else None

        # Load embedding store if present
        emb_store: EmbeddingStore | None = None
        emb_dir = feature_store_dir / cls._EMB_DIR_TEMPLATE
        if load_models and (emb_dir / "index.json").exists():
            try:
                emb_store = load_embeddings(emb_dir)
            except Exception:
                pass  # embeddings not yet built; semantic features will be NaN

        # Load popularity stats if present
        pop_stats: PopularityStats | None = None
        pop_path = feature_store_dir / cls._POP_PATH_TEMPLATE
        if load_models and pop_path.exists():
            try:
                pop_stats = load_popularity(pop_path)
            except Exception:
                pass

        return cls(names, defaults, schema_version, semantic, emb_store, pop_stats)

    # ── Schema accessors ──────────────────────────────────────────────────────

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    @property
    def n_features(self) -> int:
        return len(self._feature_names)

    @property
    def schema_version(self) -> int:
        return self._schema_version

    def check_schema_version(self, expected: int) -> None:
        if self._schema_version != expected:
            raise FeatureSchemaError(
                f"feature_schema_version mismatch: config={self._schema_version}, "
                f"model expects={expected}"
            )

    # ── Public build methods ──────────────────────────────────────────────────

    def build_matrix(
        self,
        plan: QueryPlan,
        candidates: list[Candidate],
        now: datetime | None = None,
    ) -> np.ndarray:
        """Return (n_candidates, n_features) float32 matrix."""
        if not candidates:
            return np.empty((0, self.n_features), dtype=np.float32)

        # Encode query once (lazy — skip if no semantic extractor or empty query)
        query_emb: np.ndarray | None = None
        if self._semantic is not None and self._emb_store is not None and plan.clean_text.strip():
            try:
                query_emb = self._semantic.encode([plan.clean_text])[0]
            except Exception:
                query_emb = None

        n = len(candidates)
        matrix = np.full((n, self.n_features), np.nan, dtype=np.float32)

        # Fill non-NaN defaults
        for j, default in enumerate(self._feature_defaults):
            if not math.isnan(default):
                matrix[:, j] = default

        if now is None:
            now = datetime.now(timezone.utc)

        for i, cand in enumerate(candidates):
            feat = self._build_single(plan, cand, query_emb, now)
            for name, value in feat.items():
                j = self._name_to_idx.get(name)
                if j is not None:
                    matrix[i, j] = float(value) if (value is not None and value == value) else self._feature_defaults[j]

        return matrix

    def build_vector(
        self,
        plan: QueryPlan,
        candidate: Candidate,
        now: datetime | None = None,
    ) -> np.ndarray:
        """Return 1D float32 feature vector for a single candidate."""
        return self.build_matrix(plan, [candidate], now)[0]

    def build_records(
        self,
        plan: QueryPlan,
        candidates: list[Candidate],
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Return list of feature dicts (for offline training data assembly)."""
        matrix = self.build_matrix(plan, candidates, now)
        return [
            {name: float(matrix[i, j]) for j, name in enumerate(self._feature_names)}
            for i in range(len(candidates))
        ]

    # ── Private helpers ───────────────────────────────────────────────────────

    def _build_single(
        self,
        plan: QueryPlan,
        candidate: Candidate,
        query_emb: np.ndarray | None,
        now: datetime,
    ) -> dict[str, float]:
        lex = build_lexical_features(plan, candidate)
        sem = self._build_semantic(query_emb, candidate.product_id)
        pop = build_popularity_features(candidate.source, plan, self._pop_stats, now)
        return {**lex, **sem, **pop}

    def _build_semantic(
        self,
        query_emb: np.ndarray | None,
        product_id: str,
    ) -> dict[str, float]:
        nan = float("nan")
        if query_emb is None or self._emb_store is None:
            return {"semantic_sim": nan, "semantic_sim_title": nan}

        full_emb, title_emb = self._emb_store.get(product_id)
        sem_full = self._semantic.cosine_sim(query_emb, full_emb) if full_emb is not None else nan
        sem_title = self._semantic.cosine_sim(query_emb, title_emb) if title_emb is not None else nan
        return {"semantic_sim": sem_full, "semantic_sim_title": sem_title}
