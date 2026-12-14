FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    MODEL_CACHE=/models \
    LLM_PROVIDER=groq \
    EMBED_PROVIDER=fastembed \
    MAX_UPLOAD_MB=10 \
    MAX_DOCUMENTS=10 \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

# Install libraries first: Docker caches this layer, so rebuilds are fast when only code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding model while building, so the app starts fast
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/models')"

COPY documind ./documind
COPY static ./static

# Run as a normal user (uid 1000, which Hugging Face expects), not root
RUN useradd --create-home --uid 1000 appuser && mkdir -p /data && chown -R appuser /data /models
USER appuser

EXPOSE 8000
CMD ["sh", "-c", "uvicorn documind.api:app --host 0.0.0.0 --port ${PORT:-8000}"]