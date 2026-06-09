.PHONY: install install-dev lint type-check test test-unit test-integration \
        generate index embed populate-store label split features \
        train eval serve demo clean \
        up-prod down-prod logs-prod

PYTHON := python
SRC := src
DATA_DIR := data
MODELS_DIR := models
FEATURE_STORE := feature_store

# ── Setup ──────────────────────────────────────────────────────────────────────
install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements-dev.txt
	pip install -e .

# ── Code quality ───────────────────────────────────────────────────────────────
lint:
	ruff check $(SRC) scripts tests

format:
	ruff format $(SRC) scripts tests

type-check:
	mypy $(SRC)

# ── Tests ──────────────────────────────────────────────────────────────────────
test:
	pytest tests/ -v

test-unit:
	pytest tests/unit/ -v

test-integration:
	pytest tests/integration/ -v -m integration

test-pipeline:
	pytest tests/pipeline/ -v

# ── Data pipeline ──────────────────────────────────────────────────────────────
generate:
	$(PYTHON) scripts/generate_catalog.py
	$(PYTHON) scripts/generate_queries.py
	$(PYTHON) scripts/data_quality.py

index:
	$(PYTHON) scripts/index_catalog.py

embed:
	$(PYTHON) scripts/build_embeddings.py

populate-store:
	$(PYTHON) scripts/build_popularity.py

label:
	$(PYTHON) scripts/generate_judgments.py

split:
	$(PYTHON) scripts/make_splits.py

features:
	$(PYTHON) scripts/extract_features.py

# ── Training ───────────────────────────────────────────────────────────────────
train:
	$(PYTHON) scripts/train_ltr.py

finetune:
	$(PYTHON) scripts/finetune_cross_encoder.py

tune:
	$(PYTHON) scripts/tune_ltr.py

# ── Evaluation ─────────────────────────────────────────────────────────────────
eval:
	$(PYTHON) scripts/run_eval.py

error-analysis:
	$(PYTHON) scripts/error_analysis.py

# ── Serving ────────────────────────────────────────────────────────────────────
serve:
	uvicorn product_search.api.app:app --reload --host 0.0.0.0 --port 8000

serve-prod:
	uvicorn product_search.api.app:app --host 0.0.0.0 --port 8000 --workers 2

# ── Docker ─────────────────────────────────────────────────────────────────────
up:
	docker compose up -d

up-obs:
	docker compose -f docker-compose.yml -f docker-compose.obs.yml up -d

# Production stack (requires .env with DOMAIN and ES_PASSWORD set)
up-prod:
	docker compose -f docker-compose.yml -f docker-compose.prod.yml -f docker-compose.caddy.yml up -d --build

down-prod:
	docker compose -f docker-compose.yml -f docker-compose.prod.yml -f docker-compose.caddy.yml down

logs-prod:
	docker compose -f docker-compose.yml -f docker-compose.prod.yml -f docker-compose.caddy.yml logs -f

down:
	docker compose down

build:
	docker compose build

# ── One-command demo ───────────────────────────────────────────────────────────
demo: install generate index embed populate-store label split features train eval serve

# ── Cleanup ────────────────────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache .mypy_cache htmlcov .coverage

retrain: features train eval
