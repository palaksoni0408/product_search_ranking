# Product Search Ranking System EKKT6K

A production-grade multi-stage search ranking pipeline inspired by large-scale e-commerce search.

```
Query → Rule-based QU → BM25 Retrieval (ES) → Feature Extraction → LambdaMART LTR → Cross-Encoder Re-rank → API Response
```

## Architecture

| Stage | Component | Notes |
|---|---|---|
| Query Understanding | Rule-based NLP | Price extraction, brand/category detection, attribute matching |
| Retrieval | Elasticsearch 8 BM25 | Multi-field boosting, hard filters, relaxation ladder |
| Feature Engineering | 18-feature vector | Lexical + semantic (MiniLM) + popularity + business signals |
| LTR Ranking | LightGBM LambdaMART | Trained on graded relevance judgments |
| Re-ranking | Cross-Encoder (ms-marco-MiniLM) | Top-20 candidates re-scored with full attention |
| API | FastAPI + Pydantic v2 | Structured logging, Prometheus metrics, rate limiting |
| Frontend | Vanilla JS + nginx | QU badge display, per-stage latency strip |

## Project Layout

```
├── config/              # YAML config: ES, features, taxonomy, brands, attributes
├── data/                # products.csv, training_data.csv → catalog, judgments, splits
├── feature_store/       # Pre-computed embeddings + popularity stats
├── frontend/            # Static search UI (nginx-served)
├── load_tests/          # Locust load test
├── models/              # Trained LTR model (models/ltr/v1/)
├── reports/             # Data quality + eval results
├── scripts/             # All build/train/eval scripts
├── src/product_search/  # Library code
│   ├── api/             # FastAPI app, routes, middleware, deps
│   ├── eval/            # Metrics, offline evaluator
│   ├── features/        # Feature store, extractors, FeatureBuilder
│   ├── pipeline/        # SearchPipeline (wires all stages)
│   ├── query_understanding/
│   ├── ranking/         # LTRModel, CrossEncoderReranker
│   └── retrieval/       # ESClient, ESRetriever, filters
└── tests/               # Unit + integration tests
```

## Quick Start (Docker)

**Requirements:** Docker + Docker Compose, 4 GB RAM for Elasticsearch.

```bash
# 1. Build and start all services (ES, bootstrap indexer, API, frontend)
docker compose up --build

# Frontend:  http://localhost
# API docs:  http://localhost:8000/docs
# Metrics:   http://localhost:8000/metrics
```

The `bootstrap` container automatically runs `convert_catalog.py`, `index_catalog.py`, `build_popularity.py`, and `build_embeddings.py` before the API starts.

First startup can take several minutes because Docker installs Python dependencies
and the bootstrap job may download the sentence-transformer model for embeddings.
For a faster BM25/LTR-only boot, skip embedding generation and disable the
cross-encoder reranker:

```bash
SKIP_EMBEDDINGS=1 ENABLE_RERANK=false docker compose up --build
```

Useful Docker checks:

```bash
docker compose ps
docker compose logs -f bootstrap
curl http://localhost:8000/health
curl "http://localhost:8000/api/v1/search?q=gaming%20mouse"
```

To stop services:

```bash
docker compose down
```

To remove the Elasticsearch volume and force a fresh re-index:

```bash
docker compose down -v
```

## Local Development Setup

```bash
# Install dependencies
pip install -e ".[dev]"

# Run data pipeline (one-time)
python scripts/convert_catalog.py
python scripts/data_quality.py
python scripts/build_popularity.py

# Build embeddings (downloads ~90 MB model on first run)
python scripts/build_embeddings.py

# Start Elasticsearch
docker run -d -p 9200:9200 \
  -e discovery.type=single-node \
  -e xpack.security.enabled=false \
  docker.elastic.co/elasticsearch/elasticsearch:8.13.4

# Index catalog
python scripts/index_catalog.py

# Start API
uvicorn product_search.api.app:app --reload

# Open frontend
python -m http.server 3000 --directory frontend
# then visit http://localhost:3000
```

## Training the LTR Model

```bash
# 1. Generate training data
python scripts/extract_queries.py
python scripts/generate_judgments.py
python scripts/make_splits.py

# 2. Extract features (requires catalog + popularity stats)
python scripts/extract_features.py

# 3. Train LambdaMART
python scripts/train_ltr.py

# Output: models/ltr/v1/model.lgb  (NDCG@10 ~0.79 on val)
```

## Evaluation Results

| System | Val NDCG@10 | Val MRR | Test NDCG@10 |
|--------|------------|---------|-------------|
| BM25   | 0.523      | 0.740   | 0.634       |
| LTR    | **0.791**  | **1.000** | **0.639** |

Trained on 38 queries × 100 candidates each. Semantic features (NaN until `build_embeddings.py` is run) are expected to further improve ranking once pre-computed.

## Running Tests

```bash
# Unit tests only (fast, no external dependencies)
pytest tests/unit/ --no-cov

# Full suite with coverage gate (80%)
pytest

# Integration tests (requires Elasticsearch running)
pytest tests/integration/ -m integration
```

## Load Testing

```bash
pip install locust
# Headless 60-second run at 20 concurrent users
locust --headless -u 20 -r 2 --run-time 60s \
       --host http://localhost:8000 \
       -f load_tests/locustfile.py
```

## Feature Schema

18 features in schema order (`config/features.yaml`, version 1):

| # | Feature | Group | Description |
|---|---------|-------|-------------|
| 1 | bm25_score | lexical | Full-text BM25 from ES |
| 2 | bm25_title | lexical | Title-only BM25 sub-score |
| 3 | title_exact_match | lexical | Query == title (0/1) |
| 4 | query_term_coverage | lexical | Fraction of query tokens in title |
| 5 | query_len | lexical | Token count of clean query |
| 6 | title_len | lexical | Token count of product title |
| 7 | brand_match | lexical | QU brand == product brand (0/1) |
| 8 | category_match | lexical | QU category == product taxonomy key (0/1) |
| 9 | semantic_sim | semantic | Cosine sim: query ↔ full-text embedding |
| 10 | semantic_sim_title | semantic | Cosine sim: query ↔ title embedding |
| 11 | rating | popularity | Product rating (0–5) |
| 12 | num_ratings_log | popularity | log1p(num_ratings) |
| 13 | orders_30d_log | popularity | log1p(orders last 30 days) |
| 14 | bayesian_rating | popularity | Bayesian-smoothed rating |
| 15 | in_stock | business | In-stock flag (0/1) |
| 16 | price_norm | business | price / category_p99_price |
| 17 | price_fit | business | Penalty when price outside query budget |
| 18 | recency_days | business | Days since product creation |

## Graceful Degradation

The pipeline degrades gracefully without surfacing errors to users:

```
ES down          → 503 (no degradation, fail fast)
LTR model fail   → BM25 order, degraded=true in response
Re-rank fail     → LTR order, degraded=true in response
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CONFIG_PATH` | `config/config.yaml` | Path to master config YAML |
| `ES_HOST` | `http://localhost:9200` | Elasticsearch host URL |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `WORKERS` | `1` | Uvicorn worker count |
