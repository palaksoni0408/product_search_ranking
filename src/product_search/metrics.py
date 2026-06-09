"""Prometheus metric singletons (§18.2).

All metrics are defined once here; import and use in serving code.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, Summary

SEARCH_REQUESTS = Counter(
    "search_requests_total",
    "Total search requests",
    ["status", "degraded"],
)

SEARCH_LATENCY = Histogram(
    "search_latency_seconds",
    "Search latency by pipeline stage",
    ["stage"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0],
)

RETRIEVAL_CANDIDATES = Histogram(
    "retrieval_candidates",
    "Number of candidates returned by retrieval",
    buckets=[0, 5, 10, 20, 50, 100, 200, 500],
)

RERANK_INVOCATIONS = Counter(
    "rerank_invocations_total",
    "Total re-rank invocations",
    ["bypassed"],
)

CIRCUIT_BREAKER_STATE = Gauge(
    "circuit_breaker_state",
    "Circuit breaker state: 0=closed (healthy), 1=open (bypassing)",
    ["breaker"],
)

ZERO_RESULT = Counter(
    "zero_result_total",
    "Total searches that returned zero results",
)

ES_ERRORS = Counter(
    "es_errors_total",
    "Total Elasticsearch transport errors",
)

MODEL_SCORE = Summary(
    "model_score",
    "Score distribution by pipeline stage",
    ["stage"],
)


def observe_stage(stage: str, seconds: float) -> None:
    """Record latency for a pipeline stage."""
    SEARCH_LATENCY.labels(stage=stage).observe(seconds)


def inc_request(status: str, degraded: bool) -> None:
    """Increment the request counter with outcome labels."""
    SEARCH_REQUESTS.labels(status=status, degraded=str(degraded).lower()).inc()
