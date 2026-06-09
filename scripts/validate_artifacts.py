"""Pre-flight artifact check run by the API container before uvicorn starts.

Exits non-zero with a clear message when required model/feature files are
missing, so the container restarts instead of silently serving degraded results.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> None:
    models_dir = Path(os.environ.get("MODELS_DIR", "models"))
    feature_store_dir = Path(os.environ.get("FEATURE_STORE_DIR", "feature_store"))
    ltr_version = os.environ.get("LTR_MODEL_VERSION", "v1")

    required: list[tuple[Path, str]] = [
        (
            models_dir / "ltr" / ltr_version / "model.lgb",
            "LTR model — run: python scripts/train_ltr.py",
        ),
        (
            feature_store_dir / "popularity" / "v1" / "popularity.json",
            "Popularity stats — run: python scripts/build_popularity.py",
        ),
    ]

    missing = [(p, hint) for p, hint in required if not p.exists()]
    if missing:
        print("ERROR: required artifacts missing:", file=sys.stderr)
        for path, hint in missing:
            print(f"  {path}  →  {hint}", file=sys.stderr)
        print(
            "\nFor Docker: ensure ./models and ./feature_store are populated "
            "and mounted as volumes, or run the bootstrap service first.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Artifact check passed.")


if __name__ == "__main__":
    main()
