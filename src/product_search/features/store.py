"""Feature store: load/save pre-computed product embeddings and popularity stats.

Directory layout (relative to feature_store_dir):
  embeddings/v1/
    embeddings_full.npy    — (N, D) float32, L2-normalised full-text embeddings
    embeddings_title.npy   — (N, D) float32, L2-normalised title embeddings
    index.json             — {"product_ids": [...], "model": "...", "dim": D}
  popularity/v1/
    popularity.json        — global stats + per-category price p99
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ── Embedding store ───────────────────────────────────────────────────────────

@dataclass
class EmbeddingStore:
    id_to_idx: dict[str, int]
    full_embeddings: np.ndarray   # (N, D) float32 — L2-normalised
    title_embeddings: np.ndarray  # (N, D) float32 — L2-normalised

    def get(self, product_id: str) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return (full_emb, title_emb) for a product_id, or (None, None) if missing."""
        idx = self.id_to_idx.get(product_id)
        if idx is None:
            return None, None
        return self.full_embeddings[idx], self.title_embeddings[idx]

    @property
    def size(self) -> int:
        return len(self.id_to_idx)


def save_embeddings(
    dir_path: Path,
    product_ids: list[str],
    full_matrix: np.ndarray,
    title_matrix: np.ndarray,
    model_name: str = "all-MiniLM-L6-v2",
) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    np.save(str(dir_path / "embeddings_full.npy"), full_matrix.astype(np.float32))
    np.save(str(dir_path / "embeddings_title.npy"), title_matrix.astype(np.float32))
    index = {
        "product_ids": product_ids,
        "model": model_name,
        "dim": int(full_matrix.shape[1]),
        "count": len(product_ids),
    }
    (dir_path / "index.json").write_text(json.dumps(index, indent=2))


def load_embeddings(dir_path: Path) -> EmbeddingStore:
    index = json.loads((dir_path / "index.json").read_text())
    full = np.load(str(dir_path / "embeddings_full.npy"), mmap_mode="r")
    title = np.load(str(dir_path / "embeddings_title.npy"), mmap_mode="r")
    id_to_idx = {pid: i for i, pid in enumerate(index["product_ids"])}
    return EmbeddingStore(
        id_to_idx=id_to_idx,
        full_embeddings=full,
        title_embeddings=title,
    )


# ── Popularity stats ──────────────────────────────────────────────────────────

@dataclass
class PopularityStats:
    """Catalog-level statistics for popularity feature computation."""

    global_mean_rating: float = 3.5
    bayesian_C: float = 50.0          # Bayesian smoothing constant (prior weight)
    cat_price_p99: dict[str, float] = field(default_factory=dict)  # taxonomy_key -> p99 price


def save_popularity(path: Path, stats: PopularityStats) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "global_mean_rating": stats.global_mean_rating,
        "bayesian_C": stats.bayesian_C,
        "cat_price_p99": stats.cat_price_p99,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def load_popularity(path: Path) -> PopularityStats:
    data = json.loads(path.read_text())
    return PopularityStats(
        global_mean_rating=data["global_mean_rating"],
        bayesian_C=data["bayesian_C"],
        cat_price_p99=data["cat_price_p99"],
    )
