# ---- Stage 1: install dependencies and check the promotion gate ----
FROM python:3.12.15-slim-trixie AS builder
WORKDIR /build

# Copy requirements first so this layer is cached until dependencies change
COPY requirements-api.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements-api.txt

# Only a model that passed Student 1's promotion gate may be packaged
COPY promotion_result.json .
COPY models/iris_model.joblib models/
RUN python -c "import json,sys; r=json.load(open('promotion_result.json')); \
print('Promotion status:', r.get('status')); \
sys.exit(0 if r.get('status')=='APPROVED' else 'Model is not APPROVED, refusing to build the image')"

# ---- Stage 2: a small runtime image, no build tools, not root ----
FROM python:3.12.15-slim-trixie
ARG GIT_SHA=local
LABEL org.opencontainers.image.title="iris-api" \
      org.opencontainers.image.description="AI381 MLOps project: Iris classification API (FastAPI)" \
      org.opencontainers.image.source="https://github.com/SKINNy2k/-mlops-project" \
      org.opencontainers.image.revision="${GIT_SHA}"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 10001 app
WORKDIR /app

COPY --from=builder /install /usr/local
COPY --from=builder /build/models/ models/
COPY --from=builder /build/promotion_result.json .
COPY mlflow_config.py .
COPY app_s2/ app_s2/

USER 10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"]
CMD ["uvicorn", "app_s2.main:app", "--host", "0.0.0.0", "--port", "8000"]
