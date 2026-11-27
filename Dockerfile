FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

RUN useradd --create-home appuser && chown appuser /app
USER appuser

# Download the embedding model at build time so the first request isn't slow.
RUN python -c "from chromadb.api.types import DefaultEmbeddingFunction; DefaultEmbeddingFunction()(['warm up'])"

COPY --chown=appuser app ./app
COPY --chown=appuser data/sample_docs ./data/sample_docs
RUN mkdir -p data/chroma

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
