"""Pydantic models for all data and API contracts.

ProductRecord accepts the CSV data format (numeric id, hierarchical category path).
API schemas follow the SDD §13 contract.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


# ── Internal data models ──────────────────────────────────────────────────────

class ProductRecord(BaseModel):
    """Canonical product record; used at indexing, feature building, and serving."""

    product_id: str
    title: str = Field(min_length=3, max_length=300)
    brand: str | None = None
    category: str                       # leaf category token
    category_path: list[str]            # root→leaf list
    description: str | None = None
    attributes: dict[str, Any] = {}
    price: float = Field(ge=0.0, le=1_000_000.0)
    currency: str = "INR"
    rating: float | None = Field(default=None, ge=0.0, le=5.0)
    num_ratings: int | None = Field(default=None, ge=0)
    num_orders_30d: int = Field(default=0, ge=0)
    in_stock: bool = True
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    image_url: str | None = None

    @field_validator("title")
    @classmethod
    def title_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("title must not be blank")
        return v.strip()

    @field_validator("created_at")
    @classmethod
    def not_future(cls, v: datetime) -> datetime:
        now = datetime.now(tz=v.tzinfo or timezone.utc)
        if v > now:
            raise ValueError("created_at must not be in the future")
        return v

    @classmethod
    def from_csv_row(cls, row: dict[str, Any]) -> "ProductRecord":
        """Convert a row from products.csv into a ProductRecord.

        Handles the hierarchical category path string and numeric id.
        """
        raw_category = row.get("category", "")
        path_parts = [p.strip() for p in raw_category.split(">")]
        leaf = path_parts[-1] if path_parts else raw_category

        return cls(
            product_id=str(row["id"]),
            title=str(row.get("title", "")),
            brand=row.get("brand") or None,
            category=leaf,
            category_path=path_parts,
            description=row.get("description") or None,
            price=float(row.get("price", 0)),
            rating=float(row["rating"]) if row.get("rating") else None,
            num_ratings=int(row["review_count"]) if row.get("review_count") else None,
            in_stock=True,
        )


class Judgment(BaseModel):
    """Training label record — one (query, product) pair with graded relevance."""

    query: str
    product_id: str
    label: int = Field(ge=0, le=3)
    bm25_score: float = 0.0


class Candidate(BaseModel):
    """Product retrieved from Elasticsearch, before ranking."""

    product_id: str
    bm25_score: float
    source: dict[str, Any]          # raw ES _source fields
    bm25_title: float | None = None  # optional title-only BM25 sub-score


# ── Query understanding models ────────────────────────────────────────────────

class QueryFilters(BaseModel):
    """Hard filter constraints extracted from or overridden in the query."""

    price_min: float | None = None
    price_max: float | None = None
    in_stock: bool = True

    @model_validator(mode="after")
    def price_range_valid(self) -> "QueryFilters":
        if self.price_min is not None and self.price_max is not None:
            if self.price_min > self.price_max:
                raise ValueError("price_min must be ≤ price_max")
        return self


class QueryPlan(BaseModel):
    """Structured result of query understanding; consumed by retrieval + features."""

    raw: str
    clean_text: str
    must_terms: list[str] = []
    intent: str = "product_search"   # product_search | navigational | informational | empty
    category: str | None = None
    brand: str | None = None
    attributes: dict[str, str] = {}
    filters: QueryFilters = QueryFilters()
    confidence: dict[str, float] = {}


# ── API request / response schemas ───────────────────────────────────────────

class SearchFilters(BaseModel):
    """Explicit filter overrides from the API caller (merged into QueryPlan.filters)."""

    price_min: float | None = None
    price_max: float | None = None
    category: str | None = None
    brand: str | None = None
    in_stock_only: bool = True

    @model_validator(mode="after")
    def price_range_valid(self) -> "SearchFilters":
        if self.price_min is not None and self.price_max is not None:
            if self.price_min > self.price_max:
                raise ValueError("price_min must be ≤ price_max")
        return self


class SearchOptions(BaseModel):
    enable_rerank: bool = True
    rerank_top_m: int = Field(default=20, ge=1, le=50)
    retrieve_k: int = Field(default=100, ge=10, le=500)
    blend_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    debug: bool = False


class SearchRequest(BaseModel):
    """POST /api/v1/search request body (§13.2)."""

    query: str = Field(min_length=1, max_length=256)
    page: int = Field(default=1, ge=1)
    size: int = Field(default=20, ge=1, le=50)
    filters: SearchFilters = SearchFilters()
    options: SearchOptions = SearchOptions()

    @field_validator("query")
    @classmethod
    def sanitize_query(cls, v: str) -> str:
        v = v.strip()
        # Remove control characters and collapse whitespace
        v = re.sub(r"[\x00-\x1f\x7f]", "", v)
        v = re.sub(r"\s+", " ", v)
        if not v:
            raise ValueError("query is empty after sanitization")
        return v

    @model_validator(mode="after")
    def deep_paging_guard(self) -> "SearchRequest":
        if self.page * self.size > 1000:
            raise ValueError("page * size must be ≤ 1000 (deep-paging guard)")
        return self


class ScoredResult(BaseModel):
    """A single product in the search response."""

    product_id: str
    title: str
    brand: str | None = None
    category: str
    price: float
    currency: str = "INR"
    rating: float | None = None
    image_url: str | None = None
    score: float
    rank: int


class StageLatency(BaseModel):
    """Per-stage latency breakdown in milliseconds."""

    query_understanding: float = 0.0
    retrieval: float = 0.0
    features: float = 0.0
    ltr: float = 0.0
    rerank: float = 0.0
    total: float = 0.0


class QueryUnderstandingInfo(BaseModel):
    """Parsed query intent surfaced in the API response."""

    category: str | None = None
    brand: str | None = None
    attributes: dict[str, str] = {}
    filters: QueryFilters = QueryFilters()


class SearchResponse(BaseModel):
    """POST /api/v1/search response body (§13.3)."""

    request_id: str
    query: str
    query_understanding: QueryUnderstandingInfo
    total_candidates: int = 0
    page: int = 1
    size: int = 20
    results: list[ScoredResult] = []
    stage_latency_ms: StageLatency = StageLatency()
    degraded: bool = False
    degradation_reason: str | None = None


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: dict[str, str] | None = None


class ErrorResponse(BaseModel):
    """Standardized error response (§13.4)."""

    request_id: str
    error: ErrorDetail
