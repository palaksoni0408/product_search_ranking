"""Multi-stage search pipeline: QU → BM25 → Features → LTR → Re-rank (§5).

Graceful degradation cascade:
  rerank fail  → fall back to LTR order,   degraded=True
  LTR fail     → fall back to BM25 order,  degraded=True
  ES fail      → re-raise UpstreamError → 503
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import numpy as np

from product_search.api.errors import ModelLoadError, UpstreamError
from product_search.features.feature_builder import FeatureBuilder
from product_search.metrics import (
    RERANK_INVOCATIONS,
    RETRIEVAL_CANDIDATES,
    ZERO_RESULT,
    inc_request,
    observe_stage,
)
from product_search.logging_setup import get_logger
from product_search.query_understanding.rule_based import RuleBasedQueryUnderstanding
from product_search.ranking.ltr_model import LTRModel
from product_search.ranking.reranker import CrossEncoderReranker
from product_search.retrieval.es_client import ESClient
from product_search.retrieval.es_retriever import ESRetriever
from product_search.schemas import (
    Candidate,
    QueryFilters,
    QueryPlan,
    QueryUnderstandingInfo,
    SearchRequest,
    SearchResponse,
    ScoredResult,
    StageLatency,
)

logger = get_logger(__name__)


def _ms(start: float) -> float:
    return (time.monotonic() - start) * 1000.0


def _merge_api_filters(plan: QueryPlan, api_filters) -> QueryPlan:
    """Override QU-extracted values with explicit API filter params."""
    price_min = api_filters.price_min if api_filters.price_min is not None else plan.filters.price_min
    price_max = api_filters.price_max if api_filters.price_max is not None else plan.filters.price_max
    try:
        merged_filters = QueryFilters(
            price_min=price_min,
            price_max=price_max,
            in_stock=api_filters.in_stock_only,
        )
    except Exception:
        merged_filters = plan.filters

    category = api_filters.category or plan.category
    brand = api_filters.brand or plan.brand

    return plan.model_copy(update={
        "filters": merged_filters,
        "category": category,
        "brand": brand,
    })


def _make_scored_result(candidate: Candidate, score: float, rank: int) -> ScoredResult:
    src = candidate.source
    return ScoredResult(
        product_id=candidate.product_id,
        title=str(src.get("title") or ""),
        brand=src.get("brand"),
        category=str(src.get("category") or ""),
        price=float(src.get("price") or 0.0),
        currency=str(src.get("currency") or "INR"),
        rating=float(src["rating"]) if src.get("rating") is not None else None,
        image_url=src.get("image_url"),
        score=round(float(score), 6),
        rank=rank,
    )


class SearchPipeline:
    """Coordinates the full multi-stage search flow."""

    def __init__(
        self,
        qu: RuleBasedQueryUnderstanding,
        retriever: ESRetriever,
        feature_builder: FeatureBuilder,
        ltr_model: LTRModel | None,
        reranker: CrossEncoderReranker | None,
        es_client: ESClient,
    ) -> None:
        self._qu = qu
        self._retriever = retriever
        self._feature_builder = feature_builder
        self._ltr = ltr_model
        self._reranker = reranker
        self._es_client = es_client

    # ── Health properties (read by /health route) ────────────────────────────

    @property
    def es_healthy(self) -> bool:
        try:
            return self._es_client.health() in ("green", "yellow")
        except Exception:
            return False

    @property
    def ltr_loaded(self) -> bool:
        return self._ltr is not None

    @property
    def ce_loaded(self) -> bool:
        return self._reranker is not None and self._reranker.is_loaded()

    # ── Main search method ────────────────────────────────────────────────────

    def search(self, request: SearchRequest) -> SearchResponse:
        t0 = time.monotonic()
        request_id = str(uuid.uuid4())
        degraded = False
        degradation_reason: str | None = None

        # 1. Query understanding
        t_qu = time.monotonic()
        plan = self._qu.parse(request.query)
        plan = _merge_api_filters(plan, request.filters)
        qu_ms = _ms(t_qu)

        logger.debug(
            "qu_complete",
            query=request.query,
            intent=plan.intent,
            category=plan.category,
            brand=plan.brand,
        )

        # 2. Retrieval (ES fail → 503, no degradation)
        t_ret = time.monotonic()
        candidates: list[Candidate] = self._retriever.retrieve(
            plan, k=request.options.retrieve_k
        )
        ret_ms = _ms(t_ret)

        RETRIEVAL_CANDIDATES.observe(len(candidates))
        observe_stage("retrieval", ret_ms / 1000.0)
        logger.debug("retrieval_complete", n_candidates=len(candidates))

        if not candidates:
            ZERO_RESULT.inc()
            inc_request("ok", False)
            return self._empty_response(
                request, request_id, plan, qu_ms, ret_ms
            )

        # 3. Feature extraction
        t_feat = time.monotonic()
        X = self._feature_builder.build_matrix(plan, candidates)
        feat_ms = _ms(t_feat)

        # 4. LTR scoring (fail → BM25 order)
        t_ltr = time.monotonic()
        ltr_ms = 0.0
        if self._ltr is not None:
            try:
                ltr_scores = self._ltr.predict(X)
            except Exception as exc:
                logger.warning("ltr_failed_fallback_bm25", error=str(exc))
                ltr_scores = np.array([c.bm25_score for c in candidates], dtype=np.float32)
                degraded = True
                degradation_reason = "ltr_failed"
        else:
            ltr_scores = np.array([c.bm25_score for c in candidates], dtype=np.float32)

        ltr_ms = _ms(t_ltr)
        observe_stage("ltr", ltr_ms / 1000.0)

        # Sort by LTR and take top-M for re-ranking
        top_m = request.options.rerank_top_m
        sorted_idx = np.argsort(ltr_scores)[::-1]
        top_idx = sorted_idx[:top_m]
        top_candidates = [candidates[i] for i in top_idx]
        top_scores = ltr_scores[top_idx].tolist()

        # Also keep remaining candidates (beyond top_m) in LTR order
        rest_idx = sorted_idx[top_m:]
        rest_candidates = [candidates[i] for i in rest_idx]
        rest_scores = ltr_scores[rest_idx].tolist()

        # 5. Re-ranking (fail → LTR order)
        t_rerank = time.monotonic()
        rerank_ms = 0.0
        if request.options.enable_rerank and self._reranker is not None:
            try:
                reranked = self._reranker.rerank(request.query, top_candidates)
                top_candidates = [c for c, _ in reranked]
                top_scores = [float(s) for _, s in reranked]
                RERANK_INVOCATIONS.labels(bypassed="false").inc()
            except Exception as exc:
                logger.warning("rerank_failed_fallback_ltr", error=str(exc))
                RERANK_INVOCATIONS.labels(bypassed="true").inc()
                if not degraded:
                    degraded = True
                    degradation_reason = "rerank_failed"
        else:
            RERANK_INVOCATIONS.labels(bypassed="true").inc()

        rerank_ms = _ms(t_rerank)
        observe_stage("rerank", rerank_ms / 1000.0)

        # 6. Merge top + rest and paginate
        all_candidates = top_candidates + rest_candidates
        all_scores = top_scores + rest_scores

        offset = (request.page - 1) * request.size
        page_slice = slice(offset, offset + request.size)
        page_candidates = all_candidates[page_slice]
        page_scores = all_scores[page_slice]

        results = [
            _make_scored_result(c, s, rank)
            for rank, (c, s) in enumerate(zip(page_candidates, page_scores), start=offset + 1)
        ]

        total_ms = _ms(t0)
        observe_stage("total", total_ms / 1000.0)
        inc_request("ok", degraded)
        logger.info(
            "search_complete",
            query=request.query,
            n_candidates=len(candidates),
            n_results=len(results),
            degraded=degraded,
            total_ms=round(total_ms, 1),
        )

        return SearchResponse(
            request_id=request_id,
            query=request.query,
            query_understanding=QueryUnderstandingInfo(
                category=plan.category,
                brand=plan.brand,
                attributes=plan.attributes,
                filters=plan.filters,
            ),
            total_candidates=len(candidates),
            page=request.page,
            size=request.size,
            results=results,
            stage_latency_ms=StageLatency(
                query_understanding=round(qu_ms, 2),
                retrieval=round(ret_ms, 2),
                features=round(feat_ms, 2),
                ltr=round(ltr_ms, 2),
                rerank=round(rerank_ms, 2),
                total=round(total_ms, 2),
            ),
            degraded=degraded,
            degradation_reason=degradation_reason,
        )

    def _empty_response(
        self,
        request: SearchRequest,
        request_id: str,
        plan: QueryPlan,
        qu_ms: float,
        ret_ms: float,
    ) -> SearchResponse:
        return SearchResponse(
            request_id=request_id,
            query=request.query,
            query_understanding=QueryUnderstandingInfo(
                category=plan.category,
                brand=plan.brand,
                attributes=plan.attributes,
                filters=plan.filters,
            ),
            total_candidates=0,
            page=request.page,
            size=request.size,
            results=[],
            stage_latency_ms=StageLatency(
                query_understanding=round(qu_ms, 2),
                retrieval=round(ret_ms, 2),
                total=round(qu_ms + ret_ms, 2),
            ),
        )

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_config(cls, config_dir: Path, base_dir: Path) -> "SearchPipeline":
        """Build a fully-wired pipeline from config files.

        LTR model failure is non-fatal: logged and pipeline falls back to BM25.
        Cross-encoder is initialized lazily (loaded on first rerank call).
        """
        from product_search.config import get_settings, load_yaml

        settings = get_settings()

        # Query understanding
        qu = RuleBasedQueryUnderstanding.from_config(config_dir)

        # ES client + retriever
        es_client = ESClient(
            host=settings.es.host,
            username=settings.es.username,
            password=settings.es.password,
        )
        retriever = ESRetriever(
            client=es_client,
            index_name=settings.es.index,
        )

        # Feature builder
        feature_store_dir = base_dir / settings.paths.feature_store_dir
        feature_builder = FeatureBuilder.from_config(
            config_dir, feature_store_dir, load_models=True
        )

        # LTR model (non-fatal if not found)
        ltr_model: LTRModel | None = None
        ltr_dir = base_dir / settings.paths.models_dir / "ltr" / settings.models.ltr.version
        try:
            ltr_model = LTRModel.load(ltr_dir)
            ltr_model.check_schema_version(settings.feature_schema_version)
            logger.info("ltr_model_loaded", path=str(ltr_dir))
        except (ModelLoadError, FileNotFoundError) as exc:
            logger.warning("ltr_model_not_loaded", reason=str(exc))

        # Cross-encoder (lazy-loaded on first use)
        reranker: CrossEncoderReranker | None = None
        if settings.serving.enable_rerank:
            reranker = CrossEncoderReranker(
                model_name=settings.models.cross_encoder.base_model_id
            )
            logger.info(
                "reranker_initialized",
                model=settings.models.cross_encoder.base_model_id,
            )

        return cls(
            qu=qu,
            retriever=retriever,
            feature_builder=feature_builder,
            ltr_model=ltr_model,
            reranker=reranker,
            es_client=es_client,
        )
