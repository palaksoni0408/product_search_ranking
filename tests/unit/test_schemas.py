"""Unit tests for schemas.py — ProductRecord, SearchRequest, QueryFilters, etc."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from product_search.schemas import (
    ProductRecord,
    QueryFilters,
    SearchRequest,
    SearchFilters,
    SearchOptions,
)


class TestProductRecordFromCsvRow:
    def test_basic_conversion(self, sample_csv_row):
        record = ProductRecord.from_csv_row(sample_csv_row)
        assert record.product_id == "101"
        assert record.title == "Logitech G502 Hero Wireless Gaming Mouse"
        assert record.brand == "Logitech"
        assert record.price == 1899.0
        assert record.rating == 4.5
        assert record.num_ratings == 1284

    def test_category_leaf_extracted(self, sample_csv_row):
        record = ProductRecord.from_csv_row(sample_csv_row)
        assert record.category == "Mice"

    def test_category_path_built(self, sample_csv_row):
        record = ProductRecord.from_csv_row(sample_csv_row)
        assert record.category_path == [
            "Electronics",
            "Computers",
            "Accessories",
            "Input Devices",
            "Mice",
        ]

    def test_defaults_for_missing_fields(self):
        row = {
            "id": "999",
            "title": "Generic Product",
            "brand": "",
            "description": "",
            "category": "Electronics > Gadgets",
            "price": "500",
            "rating": "",
            "review_count": "",
            "search_text": "",
        }
        record = ProductRecord.from_csv_row(row)
        assert record.in_stock is True
        assert record.currency == "INR"
        assert record.num_orders_30d == 0
        assert record.rating is None
        assert record.brand is None


class TestProductRecordValidation:
    def test_negative_price_rejected(self):
        with pytest.raises(ValidationError):
            ProductRecord(
                product_id="1",
                title="Test",
                category="mouse",
                category_path=["mouse"],
                price=-1.0,
            )

    def test_blank_title_rejected(self):
        with pytest.raises(ValidationError):
            ProductRecord(
                product_id="1",
                title="   ",
                category="mouse",
                category_path=["mouse"],
                price=100.0,
            )

    def test_rating_out_of_range(self):
        with pytest.raises(ValidationError):
            ProductRecord(
                product_id="1",
                title="Test",
                category="mouse",
                category_path=["mouse"],
                price=100.0,
                rating=6.0,
            )


class TestQueryFilters:
    def test_valid_price_range(self):
        f = QueryFilters(price_min=100.0, price_max=2000.0)
        assert f.price_min == 100.0
        assert f.price_max == 2000.0

    def test_inverted_price_range_rejected(self):
        with pytest.raises(ValidationError):
            QueryFilters(price_min=3000.0, price_max=1000.0)

    def test_only_max(self):
        f = QueryFilters(price_max=2000.0)
        assert f.price_min is None


class TestSearchRequest:
    def test_defaults(self):
        req = SearchRequest(query="wireless mouse under 2000")
        assert req.page == 1
        assert req.size == 20
        assert req.options.enable_rerank is True

    def test_query_sanitized(self):
        req = SearchRequest(query="  wireless mouse  ")
        assert req.query == "wireless mouse"

    def test_control_chars_stripped(self):
        req = SearchRequest(query="wireless\x00mouse")
        assert "\x00" not in req.query

    def test_query_too_long_rejected(self):
        with pytest.raises(ValidationError):
            SearchRequest(query="x" * 300)

    def test_empty_query_rejected(self):
        with pytest.raises(ValidationError):
            SearchRequest(query="   ")

    def test_deep_paging_rejected(self):
        with pytest.raises(ValidationError):
            SearchRequest(query="mouse", page=100, size=50)  # 5000 > 1000

    def test_max_page_size_50(self):
        with pytest.raises(ValidationError):
            SearchRequest(query="mouse", size=51)

    def test_price_filter_validated(self):
        with pytest.raises(ValidationError):
            SearchRequest(
                query="mouse",
                filters=SearchFilters(price_min=5000.0, price_max=1000.0),
            )


class TestAPIHealth:
    def test_liveness_always_200(self, test_client):
        resp = test_client.get("/health/live")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_readiness_503_without_pipeline(self, test_client):
        # Without a real ES + pipeline, /health/ready must return 503.
        resp = test_client.get("/health/ready")
        assert resp.status_code == 503
        data = resp.json()
        assert data["status"] == "not_ready"
        assert "elasticsearch" in data["dependencies"]

    def test_health_alias_matches_readiness(self, test_client):
        # /health is a backwards-compatible alias — should return same status code.
        alias = test_client.get("/health")
        ready = test_client.get("/health/ready")
        assert alias.status_code == ready.status_code

    def test_docs_hidden_without_debug(self, test_client):
        # /docs is gated behind LOG_LEVEL=DEBUG in production.
        resp = test_client.get("/docs")
        assert resp.status_code == 404
