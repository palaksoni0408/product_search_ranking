"""Integration tests for Elasticsearch retrieval.

Requires a running Elasticsearch instance.  Marked with @pytest.mark.integration
and skipped automatically unless --integration flag is passed or ES is reachable.

Run with:
    pytest tests/integration/ -v -m integration
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from product_search.retrieval.es_client import ESClient
from product_search.retrieval.es_retriever import ESRetriever, RetrieverConfig
from product_search.schemas import QueryFilters, QueryPlan

ES_HOST = "http://localhost:9200"
FIXTURE_INDEX = "test_products_fixture"

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def es_client():
    client = ESClient(ES_HOST)
    if not client.health():
        pytest.skip("Elasticsearch not reachable — skipping integration tests")
    return client


@pytest.fixture(scope="module")
def indexed_fixture(es_client: ESClient):
    """Index the mini catalog fixture and yield; clean up after tests."""
    mapping_path = Path("config/es_mapping.json")
    fixture_path = Path("tests/fixtures/mini_catalog.jsonl")

    if not fixture_path.exists():
        pytest.skip("mini_catalog.jsonl fixture not found")

    # Create index
    if es_client.index_exists(FIXTURE_INDEX):
        es_client._es.indices.delete(index=FIXTURE_INDEX)

    es_client.create_index(FIXTURE_INDEX, mapping_path)

    docs = []
    with open(fixture_path) as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))

    es_client.bulk_index(FIXTURE_INDEX, docs, refresh=True)
    yield FIXTURE_INDEX

    es_client._es.indices.delete(index=FIXTURE_INDEX, ignore_unavailable=True)


class TestESRetrieval:
    def test_basic_search_returns_results(self, es_client, indexed_fixture):
        retriever = ESRetriever(es_client, indexed_fixture)
        plan = QueryPlan(raw="mouse", clean_text="mouse")
        candidates = retriever.retrieve(plan, k=10)
        assert len(candidates) > 0

    def test_price_filter_respected(self, es_client, indexed_fixture):
        retriever = ESRetriever(es_client, indexed_fixture)
        plan = QueryPlan(
            raw="mouse under 2000",
            clean_text="mouse",
            filters=QueryFilters(price_max=2000.0),
        )
        candidates = retriever.retrieve(plan, k=20)
        for c in candidates:
            price = c.source.get("price", 0)
            assert price <= 2000.0, f"Product {c.product_id} price {price} > 2000"

    def test_in_stock_filter(self, es_client, indexed_fixture):
        retriever = ESRetriever(es_client, indexed_fixture)
        plan = QueryPlan(raw="mouse", clean_text="mouse", filters=QueryFilters(in_stock=True))
        candidates = retriever.retrieve(plan, k=20)
        for c in candidates:
            assert c.source.get("in_stock", True) is True

    def test_bm25_scores_populated(self, es_client, indexed_fixture):
        retriever = ESRetriever(es_client, indexed_fixture)
        plan = QueryPlan(raw="gaming mouse", clean_text="gaming mouse")
        candidates = retriever.retrieve(plan, k=5)
        assert all(c.bm25_score > 0 for c in candidates)

    def test_relaxation_fires_on_over_constrained(self, es_client, indexed_fixture):
        retriever = ESRetriever(
            es_client, indexed_fixture,
            RetrieverConfig(min_candidates=50)  # force relaxation
        )
        plan = QueryPlan(
            raw="mouse under 1",
            clean_text="mouse",
            filters=QueryFilters(price_max=1.0),  # impossible price
        )
        # Should not raise; may return 0 results but must not crash
        candidates = retriever.retrieve(plan, k=10)
        assert isinstance(candidates, list)
