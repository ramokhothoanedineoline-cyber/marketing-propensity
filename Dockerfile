# =============================================================================
# Dockerfile — Marketing Propensity Batch Scoring Image
#
# This image is NOT used for real-time inference.
# It packages the batch scoring environment for use with Azure Container
# Registry and Azure ML batch jobs.
#
# Build:
#   az acr build --registry <ACR_NAME> --image marketing-propensity:latest .
# =============================================================================

FROM python:3.10-slim

# Security: run as non-root user
RUN groupadd -r appuser && useradd -r -g appuser appuser

WORKDIR /app

# Install only the ML + Azure dependencies needed for batch scoring/training
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY src/ ./src/

# Pre-create output directories
RUN mkdir -p models outputs && chown -R appuser:appuser /app

USER appuser

# Default: run batch scoring.
# Override at runtime with docker run --rm ... python src/train.py
CMD ["python", "src/score_batch.py"]