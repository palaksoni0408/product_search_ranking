"""Locust load test for the Product Search API.

Simulates realistic search traffic using queries from the training set.
Measures p50/p95/p99 latency and error rate under load.

Usage:
    # Install: pip install locust
    # Headless: locust --headless -u 20 -r 2 --run-time 60s --host http://localhost:8000
    # Web UI:   locust --host http://localhost:8000
"""

from __future__ import annotations

import random

from locust import HttpUser, between, task

# Representative queries drawn from training data
_QUERIES = [
    "wireless gaming mouse under 2000",
    "mechanical keyboard bluetooth",
    "noise cancelling headphones",
    "laptop under 50000",
    "4k monitor 144hz",
    "smartphone under 15000",
    "office chair ergonomic",
    "mirrorless camera",
    "smartwatch fitness tracker",
    "bluetooth speaker portable",
    "gaming mouse Logitech",
    "mechanical keyboard Razer",
    "headphones Sony",
    "laptop Dell",
    "monitor Samsung",
    "wireless mouse",
    "keyboard under 1000",
    "headphones above 5000",
    "laptop between 40000 and 60000",
    "gaming mouse 2000 dpi",  # unit guard test
]

_PRICE_FILTERS = [
    {},
    {"price_max": 2000},
    {"price_max": 5000},
    {"price_min": 1000, "price_max": 10000},
    {"price_min": 500},
]


class SearchUser(HttpUser):
    """Simulates a user performing product searches."""

    wait_time = between(0.5, 2.0)  # think time between requests

    @task(8)
    def search_post(self):
        """POST /api/v1/search — primary search flow."""
        query = random.choice(_QUERIES)
        price_filter = random.choice(_PRICE_FILTERS)
        payload = {
            "query": query,
            "page": 1,
            "size": 20,
            "filters": price_filter,
            "options": {"enable_rerank": True},
        }
        with self.client.post(
            "/api/v1/search",
            json=payload,
            catch_response=True,
            name="/api/v1/search",
        ) as resp:
            if resp.status_code == 200:
                data = resp.json()
                if "results" not in data:
                    resp.failure("Response missing 'results' key")
            elif resp.status_code == 503:
                resp.failure("Service unavailable (ES down?)")
            else:
                resp.failure(f"HTTP {resp.status_code}")

    @task(2)
    def search_get(self):
        """GET /api/v1/search — simple GET form."""
        query = random.choice(_QUERIES)
        self.client.get(
            "/api/v1/search",
            params={"q": query, "size": 10},
            name="/api/v1/search (GET)",
        )

    @task(1)
    def health_check(self):
        """GET /health — liveness probe."""
        with self.client.get("/health", catch_response=True, name="/health") as resp:
            if resp.status_code != 200:
                resp.failure(f"Health check failed: {resp.status_code}")
