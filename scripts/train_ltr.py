"""Train a LightGBM LambdaMART Learning-To-Rank model.

Reads feature matrices from data/features/v1/{train,val,test}.npz,
trains a lambdarank model, evaluates NDCG@10 on val and test, and
saves the model to models/ltr/v1/.

Usage:
    python scripts/train_ltr.py [--features-dir ...] [--out ...] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def _load_split(features_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X, y, groups) for a split npz file."""
    d = np.load(str(features_dir / f"{split}.npz"))
    return d["X"], d["y"], d["groups"]


def _ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, groups: np.ndarray, k: int = 10) -> float:
    """Compute mean NDCG@k across queries."""
    ndcgs: list[float] = []
    start = 0
    for g in groups:
        end = start + int(g)
        yt = y_true[start:end].astype(float)
        ys = y_score[start:end]
        start = end

        # Ideal DCG
        ideal_order = np.sort(yt)[::-1][:k]
        idcg = float(np.sum((2 ** ideal_order - 1) / np.log2(np.arange(2, len(ideal_order) + 2))))
        if idcg == 0:
            ndcgs.append(0.0)
            continue

        # Predicted DCG
        pred_order = yt[np.argsort(ys)[::-1][:k]]
        dcg = float(np.sum((2 ** pred_order - 1) / np.log2(np.arange(2, len(pred_order) + 2))))
        ndcgs.append(dcg / idcg)

    return float(np.mean(ndcgs)) if ndcgs else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightGBM LambdaMART LTR model")
    parser.add_argument("--features-dir", default="data/features/v1")
    parser.add_argument("--feature-names", default="data/features/v1/feature_names.json")
    parser.add_argument("--out", default="models/ltr/v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--num-leaves", type=int, default=31)
    args = parser.parse_args()

    try:
        import lightgbm as lgb  # type: ignore[import]
    except ImportError:
        print("ERROR: lightgbm not installed. Run: pip install lightgbm", file=sys.stderr)
        sys.exit(1)

    features_dir = Path(args.features_dir)
    for split in ("train", "val", "test"):
        p = features_dir / f"{split}.npz"
        if not p.exists():
            print(f"ERROR: {p} not found. Run extract_features.py first.", file=sys.stderr)
            sys.exit(1)

    # Load feature metadata
    feat_meta = json.loads(Path(args.feature_names).read_text())
    feature_names: list[str] = feat_meta["features"]
    schema_version: int = int(feat_meta.get("schema_version", 1))

    # Load splits
    print("Loading feature matrices ...")
    X_train, y_train, groups_train = _load_split(features_dir, "train")
    X_val,   y_val,   groups_val   = _load_split(features_dir, "val")
    X_test,  y_test,  groups_test  = _load_split(features_dir, "test")

    print(f"  train: {X_train.shape[0]} docs, {len(groups_train)} queries")
    print(f"  val:   {X_val.shape[0]} docs, {len(groups_val)} queries")
    print(f"  test:  {X_test.shape[0]} docs, {len(groups_test)} queries")

    # Build LightGBM datasets
    train_ds = lgb.Dataset(
        X_train, label=y_train, group=groups_train.tolist(),
        feature_name=feature_names, free_raw_data=False,
    )
    val_ds = lgb.Dataset(
        X_val, label=y_val, group=groups_val.tolist(),
        feature_name=feature_names, free_raw_data=False,
        reference=train_ds,
    )

    params: dict = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [5, 10],
        "learning_rate": args.learning_rate,
        "num_leaves": args.num_leaves,
        "min_child_samples": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "lambdarank_truncation_level": 20,
        "verbose": -1,
        "seed": args.seed,
    }

    print("\nTraining LambdaMART ...")
    callbacks = [
        lgb.log_evaluation(period=50),
        lgb.early_stopping(stopping_rounds=30, verbose=True),
    ]

    booster = lgb.train(
        params,
        train_ds,
        num_boost_round=args.n_estimators,
        valid_sets=[train_ds, val_ds],
        valid_names=["train", "val"],
        callbacks=callbacks,
    )

    best_iter = int(booster.best_iteration)
    print(f"\nBest iteration: {best_iter}")

    # ── Evaluation ────────────────────────────────────────────────────────────
    print("\nEvaluating ...")
    val_scores  = booster.predict(X_val)
    test_scores = booster.predict(X_test)

    val_ndcg10  = _ndcg_at_k(y_val,  val_scores,  groups_val,  k=10)
    test_ndcg10 = _ndcg_at_k(y_test, test_scores, groups_test, k=10)
    val_ndcg5   = _ndcg_at_k(y_val,  val_scores,  groups_val,  k=5)
    test_ndcg5  = _ndcg_at_k(y_test, test_scores, groups_test, k=5)

    print(f"  val  NDCG@5={val_ndcg5:.4f}  NDCG@10={val_ndcg10:.4f}")
    print(f"  test NDCG@5={test_ndcg5:.4f}  NDCG@10={test_ndcg10:.4f}")

    # ── Feature importances ───────────────────────────────────────────────────
    importances = dict(zip(feature_names, booster.feature_importance(importance_type="gain")))
    top_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:10]
    print("\nTop 10 features by gain:")
    for name, imp in top_features:
        print(f"  {name:<25} {imp:.1f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    from product_search.ranking.ltr_model import LTRModel

    metadata = {
        "best_iteration": best_iter,
        "params": params,
        "n_train_docs": int(X_train.shape[0]),
        "n_train_queries": int(len(groups_train)),
        "eval": {
            "val_ndcg5":   round(val_ndcg5,   4),
            "val_ndcg10":  round(val_ndcg10,  4),
            "test_ndcg5":  round(test_ndcg5,  4),
            "test_ndcg10": round(test_ndcg10, 4),
        },
        "feature_importances": {k: float(v) for k, v in importances.items()},
    }

    model = LTRModel(booster, feature_names, schema_version, metadata)
    out_dir = Path(args.out)
    model.save(out_dir)
    print(f"\nModel saved to {out_dir}/")
    print(f"  val NDCG@10: {val_ndcg10:.4f}  |  test NDCG@10: {test_ndcg10:.4f}")


if __name__ == "__main__":
    main()
