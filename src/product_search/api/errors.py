"""Typed exception classes and FastAPI exception handlers (§13.4).

HTTP mapping:
  ConfigError        → 500 (startup; should not reach clients)
  UpstreamError      → 503
  ModelLoadError     → 500 (startup fail-fast) / 503 (runtime degradation)
  FeatureSchemaError → 500 (startup fail-fast)
  RateLimited        → 429
  Unhandled          → 500
"""

from __future__ import annotations

import uuid

from fastapi import Request
from fastapi.responses import JSONResponse

# Avoid circular import: schemas imports from this module, so define the
# minimal response shape inline here and import full schemas in handlers.


class ConfigError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class UpstreamError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ModelLoadError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class FeatureSchemaError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class RateLimited(Exception):
    def __init__(self, retry_after: int = 60) -> None:
        super().__init__("Rate limit exceeded")
        self.retry_after = retry_after


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", uuid.uuid4()))


def _error_body(request_id: str, code: str, message: str) -> dict:
    return {"request_id": request_id, "error": {"code": code, "message": message}}


async def upstream_error_handler(request: Request, exc: UpstreamError) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content=_error_body(_request_id(request), "UPSTREAM_UNAVAILABLE", exc.message),
    )


async def rate_limited_handler(request: Request, exc: RateLimited) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        headers={"Retry-After": str(exc.retry_after)},
        content=_error_body(_request_id(request), "RATE_LIMITED", "Too many requests"),
    )


async def internal_error_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content=_error_body(_request_id(request), "INTERNAL", "Internal server error"),
    )
