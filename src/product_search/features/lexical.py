"""Lexical feature extraction.

Pure functions over (QueryPlan, Candidate) — no I/O, no ML models.

Features produced (in schema order):
  bm25_score, bm25_title, title_exact_match, query_term_coverage,
  query_len, title_len, brand_match, category_match
"""

from __future__ import annotations

from product_search.schemas import Candidate, QueryPlan


def build_lexical_features(plan: QueryPlan, candidate: Candidate) -> dict[str, float]:
    source = candidate.source
    title = (source.get("title") or "").lower().strip()
    clean_query = plan.clean_text.lower().strip()

    query_tokens = set(clean_query.split()) if clean_query else set()
    title_tokens = set(title.split())

    # BM25 scores come directly from ES retrieval
    bm25_score = float(candidate.bm25_score)
    bm25_title = (
        float(candidate.bm25_title)
        if candidate.bm25_title is not None
        else float("nan")
    )

    # Exact match: clean query equals title (after lowercasing)
    title_exact_match = 1.0 if (clean_query and clean_query == title) else 0.0

    # Coverage: fraction of query tokens found in title tokens
    if query_tokens:
        query_term_coverage = len(query_tokens & title_tokens) / len(query_tokens)
    else:
        query_term_coverage = 0.0

    query_len = float(len(plan.clean_text.split())) if plan.clean_text.strip() else 0.0
    title_len = float(len(title.split()))

    # Brand match: plan detected a brand and it appears in the product brand
    prod_brand = (source.get("brand") or "").lower()
    plan_brand = (plan.brand or "").lower()
    brand_match = 1.0 if (plan_brand and prod_brand and plan_brand == prod_brand) else 0.0

    # Category match: plan detected a category and it equals the product's taxonomy key
    plan_cat = (plan.category or "").lower()
    prod_cat = (source.get("category") or "").lower()
    category_match = 1.0 if (plan_cat and prod_cat and plan_cat == prod_cat) else 0.0

    return {
        "bm25_score": bm25_score,
        "bm25_title": bm25_title,
        "title_exact_match": title_exact_match,
        "query_term_coverage": query_term_coverage,
        "query_len": query_len,
        "title_len": title_len,
        "brand_match": brand_match,
        "category_match": category_match,
    }
