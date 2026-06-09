# Multi-stage build — supports linux/amd64 and linux/arm64 (Oracle Cloud).
# BUILDPLATFORM: host arch (used for the build stage to avoid emulation overhead).
# TARGETPLATFORM: destination arch (used for the runtime stage).
# Pin digest for reproducibility:
#   docker pull python:3.11-slim && docker inspect --format '{{index .RepoDigests 0}}' python:3.11-slim
ARG BUILDPLATFORM
ARG TARGETPLATFORM

FROM --platform=${BUILDPLATFORM} python:3.11-slim AS builder

WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


FROM --platform=${TARGETPLATFORM} python:3.11-slim AS runtime

# Non-root user for security (§15.4)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash appuser

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source and pre-flight validator
COPY src/ src/
COPY config/ config/
COPY scripts/validate_artifacts.py scripts/validate_artifacts.py

RUN chown -R appuser:appuser /app
USER appuser

ENV PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health/ready')"

CMD ["sh", "-c", "python scripts/validate_artifacts.py && uvicorn product_search.api.app:app --host 0.0.0.0 --port 8000 --workers ${WORKERS:-2}"]
