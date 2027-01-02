FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    SHADOWSENSE_MANIFEST=manifests/smoke_manifest.parquet \
    SHADOWSENSE_MODELS_DIR=artifacts/runs \
    SHADOWSENSE_ARTIFACTS_DIR=artifacts

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libexpat1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY api ./api
COPY scripts ./scripts

RUN pip install --upgrade pip && \
    pip install --extra-index-url https://download.pytorch.org/whl/cpu -e . && \
    mkdir -p artifacts/runs artifacts/exports && \
    python scripts/init_demo_container.py

EXPOSE 7860

CMD ["sh", "-c", "test -f /app/artifacts/runs/baseline_unet_b1_f100_s42/best.pt || python scripts/init_demo_container.py; uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
