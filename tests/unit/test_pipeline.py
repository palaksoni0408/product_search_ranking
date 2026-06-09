"""Unit tests for SearchPipeline (components mocked — no ES or model required)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from product_search.pipeline.search_pipeline import SearchPipeline, _merge_api_filters
from product_search.schemas import (
    Candidate,
    QueryFilters,
    QueryPlan,
    SearchFilters,
    SearchOptions,
    SearchRequest,
    SearchResponse,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_candidate(pid: str, bm25: float = 5.0) -> Candidate:
    return Candidate(
        product_id=pid,
        bm25_score=bm25,
        source={
            "product_id": pid,
            "title": f"Product {pid}",
            "brand": "TestBrand",
            "category": "mouse",
            "price": 1500.0,
            "rating": 4.0,
            "num_ratings": 100,
            "num_orders_30d": 10,
            "in_stock": True,
        },
    )


def _make_pipeline(
    candidates: list[Candidate] | None = None,
    ltr_scores: list[float] | None = None,
    ltr_raises: Exception | None = None,
    rerank_raises: Exception | None = None,
    reranker: bool = True,
) -> SearchPipeline:
    cands = [_make_candidate(str(i), float(10 - i)) for i in range(5)] if candidates is None else candidates

    qu = MagicMock()
    qu.parse.return_value = QueryPlan(raw="mouse", clean_text="mouse")

    retriever = MagicMock()
    retriever.retrieve.return_value = cands

    feature_builder = MagicMock()
    n = len(cands)
    feature_builder.build_matrix.return_value = np.zeros((n, 18), dtype=np.float32)

    ltr_model = MagicMock()
    if ltr_raises:
        ltr_model.predict.side_effect = ltr_raises
    else:
        scores = np.array(ltr_scores or [float(10 - i) for i in range(n)], dtype=np.float32)
        ltr_model.predict.return_value = scores

    mock_reranker = None
    if reranker:
        mock_reranker = MagicMock()
        if rerank_raises:
            mock_reranker.rerank.side_effect = rerank_raises
        else:
            mock_reranker.rerank.return_value = [(c, float(10 - i)) for i, c in enumerate(cands)]

    es_client = MagicMock()
    es_client.health.return_value = "green"

    return SearchPipeline(
        qu=qu,
        retriever=retriever,
        feature_builder=feature_builder,
        ltr_model=ltr_model,
        reranker=mock_reranker,
        es_client=es_client,
    )


class TestMergeApiFilters:
    def test_api_price_max_overrides_qu(self):
        plan = QueryPlan(
            raw="mouse",
            clean_text="mouse",
            filters=QueryFilters(price_max=5000.0),
        )
        api = SearchFilters(price_max=2000.0)
        merged = _merge_api_filters(plan, api)
        assert merged.filters.price_max == 2000.0

    def test_api_brand_overrides_qu(self):
        plan = QueryPlan(raw="mouse", clean_text="mouse", brand="Logitech")
        api = SearchFilters(brand="Razer")
        merged = _merge_api_filters(plan, api)
        assert merged.brand == "Razer"

    def test_qu_brand_kept_when_api_empty(self):
        plan = QueryPlan(raw="mouse", clean_text="mouse", brand="Logitech")
        api = SearchFilters()
        merged = _merge_api_filters(plan, api)
        assert merged.brand == "Logitech"


class TestPipelineSearch:
    def test_returns_search_response(self):
        pipeline = _make_pipeline()
        req = SearchRequest(query="gaming mouse")
        resp = pipeline.search(req)
        assert isinstance(resp, SearchResponse)

    def test_results_not_empty(self):
        pipeline = _make_pipeline()
        resp = pipeline.search(SearchRequest(query="gaming mouse"))
        assert len(resp.results) > 0

    def test_result_rank_starts_at_one(self):
        pipeline = _make_pipeline()
        resp = pipeline.search(SearchRequest(query="mouse"))
        assert resp.results[0].rank == 1

    def test_total_candidates_populated(self):
        cands = [_make_candidate(str(i)) for i in range(10)]
        pipeline = _make_pipeline(candidates=cands)
        resp = pipeline.search(SearchRequest(query="mouse"))
        assert resp.total_candidates == 10

    def test_pagination_page2(self):
        cands = [_make_candidate(str(i), float(20 - i)) for i in range(30)]
        pipeline = _make_pipeline(candidates=cands, reranker=False)
        req = SearchRequest(query="mouse", page=2, size=5)
        resp = pipeline.search(req)
        assert len(resp.results) == 5
        assert resp.results[0].rank == 6

    def test_stage_latency_populated(self):
        pipeline = _make_pipeline()
        resp = pipeline.search(SearchRequest(query="mouse"))
        assert resp.stage_latency_ms.total > 0

    def test_query_understanding_info_populated(self):
        qu = MagicMock()
        qu.parse.return_value = QueryPlan(
            raw="logitech mouse",
            clean_text="mouse",
            category="mouse",
            brand="Logitech",
        )
        pipeline = _make_pipeline()
        pipeline._qu = qu
        resp = pipeline.search(SearchRequest(query="logitech mouse"))
        assert resp.query_understanding.brand == "Logitech"
        assert resp.query_understanding.category == "mouse"


class TestGracefulDegradation:
    def test_ltr_fail_falls_back_to_bm25(self):
        pipeline = _make_pipeline(ltr_raises=RuntimeError("model broken"), reranker=False)
        resp = pipeline.search(SearchRequest(query="mouse"))
        assert resp.degraded is True
        assert resp.degradation_reason == "ltr_failed"
        assert len(resp.results) > 0  # still returns results via BM25

    def test_rerank_fail_falls_back_to_ltr(self):
        pipeline = _make_pipeline(rerank_raises=RuntimeError("ce broken"))
        resp = pipeline.search(SearchRequest(query="mouse", options=SearchOptions(enable_rerank=True)))
        assert resp.degraded is True
        assert resp.degradation_reason == "rerank_failed"
        assert len(resp.results) > 0

    def test_no_candidates_returns_empty(self):
        pipeline = _make_pipeline(candidates=[])
        resp = pipeline.search(SearchRequest(query="xyzzy"))
        assert resp.results == []
        assert resp.total_candidates == 0

    def test_rerank_disabled_skips_reranker(self):
        pipeline = _make_pipeline()
        req = SearchRequest(query="mouse", options=SearchOptions(enable_rerank=False))
        resp = pipeline.search(req)
        pipeline._reranker.rerank.assert_not_called()
        assert resp.degraded is False


class TestHealthProperties:
    def test_es_healthy_true(self):
        pipeline = _make_pipeline()
        assert pipeline.es_healthy is True

    def test_ltr_loaded_true(self):
        pipeline = _make_pipeline()
        assert pipeline.ltr_loaded is True

    def test_ltr_loaded_false_when_none(self):
        pipeline = _make_pipeline()
        pipeline._ltr = None
        assert pipeline.ltr_loaded is False
