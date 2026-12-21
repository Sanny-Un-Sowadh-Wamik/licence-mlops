FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN pip install uv==0.9.0
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app/src \
    MLFLOW_TRACKING_URI=http://mlflow:5000 MODEL_ALIAS=champion SERVING_FEATURES=/data/serving_features.parquet PREDICTION_LOG=/data/prediction_log.jsonl
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=5 CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')"
USER 10001
CMD ["uvicorn", "licmlops.serve:app", "--host", "0.0.0.0", "--port", "8000"]
