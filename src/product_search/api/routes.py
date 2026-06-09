"""API route definitions."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from product_search.api.deps import get_pipeline
from product_search.schemas import (
    QueryUnderstandingInfo,
    SearchRequest,
    SearchResponse,
    StageLatency,
)

router = APIRouter()


@router.get("/health/live", tags=["ops"])
async def liveness() -> dict:
    """Liveness probe — returns 200 as long as the process is running."""
    return {"status": "ok"}


@router.get("/health/ready", tags=["ops"])
async def readiness(request: Request) -> JSONResponse:
    """Readiness probe — returns 503 until pipeline and ES are healthy.

    Orchestrators (k8s, compose depends_on: service_healthy) use this to
    gate traffic; liveness uses /health/live.
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    es_ok = False
    ltr_ok = False
    ce_ok = False

    if pipeline is not None:
        es_ok = getattr(pipeline, "es_healthy", False)
        ltr_ok = getattr(pipeline, "ltr_loaded", False)
        ce_ok = getattr(pipeline, "ce_loaded", False)

    ready = pipeline is not None and es_ok
    body = {
        "status": "ready" if ready else "not_ready",
        "dependencies": {
            "elasticsearch": "ok" if es_ok else "not_ready",
            "ltr_model": "ok" if ltr_ok else "not_loaded",
            "cross_encoder": "ok" if ce_ok else "not_loaded",
        },
    }
    return JSONResponse(status_code=200 if ready else 503, content=body)


@router.get("/health", tags=["ops"])
async def health(request: Request) -> JSONResponse:
    """Combined health check — backwards-compatible alias for /health/ready."""
    return await readiness(request)


@router.get("/api/v1/search", tags=["search"])
def get_search(
    q: str,
    page: int = 1,
    size: int = 20,
    pipeline=Depends(get_pipeline),
) -> SearchResponse:
    """Search endpoint — GET form (§13.1)."""
    request = SearchRequest(query=q, page=page, size=size)
    return _run_search(request, pipeline)


@router.post("/api/v1/search", tags=["search"])
def post_search(
    request: SearchRequest,
    pipeline=Depends(get_pipeline),
) -> SearchResponse:
    """Search endpoint — POST form with rich body (§13.2)."""
    return _run_search(request, pipeline)


@router.get("/api/v1/explain", tags=["search"])
def get_explain(
    q: str,
    page: int = 1,
    size: int = 20,
    pipeline=Depends(get_pipeline),
) -> SearchResponse:
    """Search + per-stage latency breakdown (§13.1)."""
    from product_search.schemas import SearchOptions
    request = SearchRequest(query=q, page=page, size=size,
                            options=SearchOptions(debug=True))
    return _run_search(request, pipeline)


def _run_search(request: SearchRequest, pipeline) -> SearchResponse:
    """Dispatch to real pipeline or return a stub when not yet initialized."""
    if pipeline is None:
        return SearchResponse(
            request_id=str(uuid.uuid4()),
            query=request.query,
            query_understanding=QueryUnderstandingInfo(),
            stage_latency_ms=StageLatency(),
        )
    return pipeline.search(request)
