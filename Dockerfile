# Production Dockerfile for DermaAI Flask backend on Google Cloud Run (CPU-only)
FROM python:3.13-slim

ARG CONVNEXT_MODEL_URL=https://github.com/manjunath-2007/DermaAI-Skin-Cancer-Classification/releases/download/v1.0.0-icsacs2026/convnext_tiny_best.pt
ARG CONVNEXT_SHA256=7ba76f6e54b0082c7602d3a411717545c16faae979b14cdf05c5ec49f5ed16ac

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    CONVNEXT_DEVICE=cpu \
    DERMA_DEBUG=false \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TF_ENABLE_ONEDNN_OPTS=0 \
    TF_CPP_MIN_LOG_LEVEL=3

# Minimal OS libraries required by OpenCV headless and PyTorch/NumPy OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first for better Docker layer caching
COPY requirements-cloudrun.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-cloudrun.txt

# Copy production application code and required runtime assets only
COPY app.py config.py domain.py inference.py quality.py ./
COPY templates/ ./templates/
COPY static/ ./static/
COPY model/ ./model/
COPY results/convnext_tiny/domain_reference.npy ./results/convnext_tiny/domain_reference.npy
COPY results/convnext_tiny/domain_reference_meta.json ./results/convnext_tiny/domain_reference_meta.json
COPY scripts/download_model.py ./scripts/download_model.py

# Reuse scripts/download_model.py to fetch and SHA-256 verify the primary checkpoint
ENV CONVNEXT_MODEL_URL=${CONVNEXT_MODEL_URL} \
    CONVNEXT_SHA256=${CONVNEXT_SHA256}
RUN python scripts/download_model.py

# Run as non-root user
RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080

# Single worker avoids duplicating the ConvNeXt-Tiny model in RAM.
CMD ["sh", "-c", "exec gunicorn app:app --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 2 --timeout 300 --graceful-timeout 30 --access-logfile - --error-logfile -"]
