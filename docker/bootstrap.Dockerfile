# One-shot bootstrap job: index catalog + build embeddings if absent, then exit 0
# Supports linux/amd64 and linux/arm64 (Oracle Cloud ARM).
# Pin digest for reproducibility: docker inspect --format '{{index .RepoDigests 0}}' python:3.11-slim
ARG TARGETPLATFORM
FROM --platform=${TARGETPLATFORM} python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash appuser
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY config/ config/
COPY scripts/ scripts/

RUN chown -R appuser:appuser /app
USER appuser

ENV PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Volumes expected: /data, /models, /feature_store, /config
ENTRYPOINT ["python", "scripts/bootstrap.py"]
