# =============================================================================
# Dockerfile — Marketing Propensity Real-Time Inference Service (FastAPI)
#
# Build:
#   docker build -t marketing-propensity:latest .
#
# Run locally:
#   docker run -p 5000:5000 \
#     -e MODEL_VERSION=1 \
#     -v $(pwd)/models:/app/models \
#     marketing-propensity:latest
#
# In Azure (pull model from Blob at startup):
#   docker run -p 5000:5000 \
#     -e BLOB_ACCOUNT_NAME=<storage-account> \
#     -e BLOB_CONTAINER_NAME=models \
#     -e BLOB_MODEL_NAME=model.pkl \
#     -e MODEL_VERSION=<version> \
#     marketing-propensity:latest
# =============================================================================

FROM python:3.10-slim

# Security: run as non-root user
RUN groupadd -r appuser && useradd -r -g appuser appuser

WORKDIR /app

# Install dependencies in a separate layer for Docker cache efficiency
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir \
         fastapi>=0.109.0 \
         uvicorn>=0.25.0 \
         pydantic>=2.5.0 \
         azure-identity>=1.15.0

# Copy application source only (data/, models/model.pkl, venv/ excluded via .dockerignore)
COPY src/ ./src/

# Pre-create models/ directory so the container can write the downloaded model
RUN mkdir -p models outputs && chown -R appuser:appuser /app

USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')"

CMD ["uvicorn", "src.serve.app:app", "--host", "0.0.0.0", "--port", "5000", "--workers", "2"]