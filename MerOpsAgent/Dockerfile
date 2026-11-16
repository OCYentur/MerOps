FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    WEB_HOST=0.0.0.0 \
    WEB_PORT=8080

WORKDIR /app

COPY pyproject.toml README.md ./
COPY agent ./agent
COPY knowledge ./knowledge
COPY data/catalog.json ./data/catalog.json
COPY data/gmail_seed.json ./data/gmail_seed.json

RUN pip install --no-cache-dir -e .

VOLUME ["/app/data"]

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=4).status == 200 else 1)"

CMD ["python", "-m", "agent.main", "web"]
