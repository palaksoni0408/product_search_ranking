"""Request-level middleware: request ID injection, timing, rate limiting."""

from __future__ import annotations

import time
import uuid
from collections import defaultdict

from fastapi import FastAPI, Request
from starlette.middleware.base import BaseHTTPMiddleware

from product_search.api.errors import RateLimited


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Inject a UUID request_id into request state and response headers."""

    async def dispatch(self, request: Request, call_next):
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response


class TimingMiddleware(BaseHTTPMiddleware):
    """Record total wall-clock latency in the X-Response-Time-Ms response header."""

    async def dispatch(self, request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.1f}"
        return response


class _TokenBucket:
    """Per-worker in-process token bucket.

    Primary rate limiting is enforced at the nginx layer (limit_req_zone in
    nginx.conf). This is a second-line defence for direct API access that
    bypasses nginx (internal callers, load tests against port 8000).

    NOT accurate across multiple uvicorn workers: each worker holds its own
    bucket, so the effective limit is rate_per_min × WORKERS when nginx is
    not in front. For exact cross-worker limiting, replace with a Redis-backed
    implementation (e.g. redis-py INCR + EXPIRE).
    """

    def __init__(self, rate_per_min: int) -> None:
        self._rate = rate_per_min / 60.0
        self._capacity = float(rate_per_min)
        self._buckets: dict[str, tuple[float, float]] = defaultdict(
            lambda: (self._capacity, time.monotonic())
        )

    def allow(self, key: str) -> bool:
        tokens, last = self._buckets[key]
        now = time.monotonic()
        tokens = min(tokens + self._rate * (now - last), self._capacity)
        if tokens >= 1.0:
            self._buckets[key] = (tokens - 1.0, now)
            return True
        self._buckets[key] = (tokens, now)
        return False


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Second-line rate limiter (nginx is primary). One bucket per worker process."""

    def __init__(self, app, rate_per_min: int) -> None:
        super().__init__(app)
        self._limiter = _TokenBucket(rate_per_min)

    async def dispatch(self, request: Request, call_next):
        ip = request.client.host if request.client else "unknown"
        if not self._limiter.allow(ip):
            raise RateLimited(retry_after=60)
        return await call_next(request)


def setup_middleware(app: FastAPI, rate_per_min: int = 60) -> None:
    """Register all middleware on the FastAPI app (order: outermost first)."""
    app.add_middleware(RateLimitMiddleware, rate_per_min=rate_per_min)
    app.add_middleware(TimingMiddleware)
    app.add_middleware(RequestIDMiddleware)
