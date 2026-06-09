"""Shared pytest fixtures for all test tiers."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from product_search.config import get_settings


@pytest.fixture(autouse=True)
def clear_settings_cache():
    """Ensure each test gets a fresh settings instance."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def test_client():
    """FastAPI TestClient with the full app (no real ES or models)."""
    from product_search.api.app import create_app
    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


@pytest.fixture
def sample_csv_row():
    return {
        "id": "101",
        "title": "Logitech G502 Hero Wireless Gaming Mouse",
        "brand": "Logitech",
        "description": "High-performance wireless gaming mouse.",
        "category": "Electronics > Computers > Accessories > Input Devices > Mice",
        "price": "1899.0",
        "rating": "4.5",
        "review_count": "1284",
        "search_text": "Logitech G502 Hero Wireless Gaming Mouse Logitech",
    }


@pytest.fixture
def sample_product(sample_csv_row):
    from product_search.schemas import ProductRecord
    return ProductRecord.from_csv_row(sample_csv_row)
