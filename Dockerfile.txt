FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    OLLAMA_URL=http://ollama:11434

WORKDIR /app

# Install libraries first: Docker caches this layer, so rebuilds are fast when only code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY documind ./documind
COPY static ./static

# Run as a normal user, not root (security best practice)
RUN useradd --create-home appuser && mkdir -p /data && chown appuser /data
USER appuser

EXPOSE 8000
CMD ["uvicorn", "documind.api:app", "--host", "0.0.0.0", "--port", "8000"]