"""FastAPI application factory."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import make_asgi_app

from product_search.api.errors import (
    RateLimited,
    UpstreamError,
    internal_error_handler,
    rate_limited_handler,
    upstream_error_handler,
)
from product_search.api.middleware import setup_middleware
from product_search.api.routes import router
from product_search.config import get_settings
from product_search.logging_setup import configure_logging, get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup health checks, model loading, shutdown cleanup."""
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info(
        "startup",
        log_level=settings.log_level,
        es_host=settings.es.host,
        feature_schema_version=settings.feature_schema_version,
        ltr_version=settings.models.ltr.version,
        rerank_enabled=settings.serving.enable_rerank,
    )

    try:
        from product_search.pipeline.search_pipeline import SearchPipeline

        config_path = Path(os.environ.get("CONFIG_PATH", "config/config.yaml"))
        config_dir = config_path.parent if config_path.exists() else Path("config")
        base_dir = Path(".")
        app.state.pipeline = SearchPipeline.from_config(config_dir, base_dir)
        logger.info("startup_complete", pipeline="ready")
    except Exception as exc:
        logger.warning("pipeline_startup_failed", error=str(exc))
        app.state.pipeline = None

    yield

    logger.info("shutdown")


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    settings = get_settings()

    # Gate interactive docs in production; always expose in dev (LOG_LEVEL DEBUG).
    expose_docs = settings.log_level.upper() == "DEBUG"
    app = FastAPI(
        title="Product Search Ranking API",
        description="Multi-stage BM25 → LTR → Cross-Encoder search pipeline",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if expose_docs else None,
        redoc_url="/redoc" if expose_docs else None,
    )

    # CORS: driven by CORS_ORIGINS env var (comma-separated list).
    # Defaults to no extra origins so same-origin nginx proxy works out of the box.
    raw_origins = os.environ.get("CORS_ORIGINS", "")
    allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
    if allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=allowed_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-Request-ID"],
            expose_headers=["X-Request-ID", "X-Response-Time-Ms"],
        )

    setup_middleware(app, rate_per_min=settings.rate_limit_per_min)

    app.add_exception_handler(UpstreamError, upstream_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(RateLimited, rate_limited_handler)       # type: ignore[arg-type]
    app.add_exception_handler(Exception, internal_error_handler)

    app.include_router(router)

    # Prometheus /metrics endpoint (separate ASGI app, no middleware overlap)
    metrics_app = make_asgi_app()
    app.mount("/metrics", metrics_app)

    return app


# Module-level app instance for uvicorn / Docker CMD
app = create_app()
