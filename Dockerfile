FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    DEODOR_DB_PATH=/app/data/refinery_deodor.sqlite3 \
    DEODOR_HOST=0.0.0.0 \
    DEODOR_PORT=8080

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY config ./config
COPY src ./src
COPY docs ./docs
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 8080

HEALTHCHECK --interval=20s --timeout=3s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2)" || exit 1

CMD ["python3", "-m", "deodor_trans_opt", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/app/data/refinery_deodor.sqlite3"]
