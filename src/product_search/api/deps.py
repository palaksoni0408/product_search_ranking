"""FastAPI dependency providers.

The pipeline singleton is stored on app.state during lifespan startup
and injected into route handlers via these dependencies.
"""

from __future__ import annotations

from typing import Any

from fastapi import Request


def get_pipeline(request: Request) -> Any:
    """Return the SearchPipeline singleton from app state.

    Returns None if the pipeline has not been initialised (Phase 0 / stubs).
    Phase 8 will set request.app.state.pipeline before this is called live.
    """
    return getattr(request.app.state, "pipeline", None)
