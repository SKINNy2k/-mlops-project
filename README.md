# Iris Classification Service — AI381 MLOps Project

A production-style machine learning service for three-class Iris classification. The project combines model training and evaluation, MLflow experiment tracking, a metric-based promotion gate, a validated FastAPI inference service, automated testing, containerization, CI security checks, and Kubernetes deployment with GitOps.

## Project quick start

### Deploy to Kubernetes (minikube)

Start minikube:

```bash
minikube start --cpus=2 --memory=4096
```

Deploy the application:

```bash
kubectl apply -k k8s/
kubectl -n mlops rollout status deployment/iris-api
minikube service iris-api -n mlops --url
```

Use the URL printed by minikube to run the reliability checks:

```bash
bash scripts/reliability_test.sh <url>
```

The Kubernetes manifests create the `mlops` namespace, ConfigMap, two-replica Deployment, Service, and PodDisruptionBudget. The Deployment uses the image tag produced by CI and pinned by the GitOps workflow.

### Run the published Docker image

Without Kubernetes, run the published image directly:

```bash
docker run --rm -p 8000:8000 ghcr.io/skinny2k/mlops-project:latest
```

The API is then available at `http://localhost:8000`. Interactive API documentation is available at `http://localhost:8000/docs`.

## Project documentation

| Document | Description |
|---|---|
| [Deployment Guide](docs/DEPLOYMENT.md) | Step-by-step deployment instructions |
| [Runbook](RUNBOOK.md) | Troubleshooting, deployment, and rollback procedures |
| [Architecture](docs/ARCHITECTURE.md) | System architecture diagram |
| [Cost Analysis](COST.md) | Project cost analysis |
| [Observability & SRE](docs/OBSERVABILITY.md) | Part 2 Role 4: MLflow traces, Grafana dashboard, SLO and alerts |

---

# Student 1 — ML Pipeline & MLflow

## Overview

This component trains and evaluates a three-class Iris classifier, tracks experiments with MLflow, and applies a metric-based model promotion gate.

### Dataset and model

- Dataset: Scikit-learn Iris dataset — 150 samples, 4 numerical features, and 3 species.
- Split: Stratified 80% training / 20% testing, with `random_state=42`.
- Pipeline: `StandardScaler` followed by `LogisticRegression(max_iter=200)`.

### Main files

- `train.py`: trains the classifier, calculates evaluation metrics, and logs the model and artifacts.
- `evaluate.py`: evaluates the saved model.
- `mlflow_config.py`: configures portable SQLite tracking and artifact paths.
- `track_existing_model.py`: evaluates and tracks the existing saved model without retraining.
- `promotion_gate.py`: checks model metrics and records an APPROVED or REJECTED decision in MLflow.
- `models/iris_model.joblib`: trained model consumed by the API.
- `tests/`: unit tests for evaluation and the promotion gate.
- `mlflow.db`, `mlruns/`: experiment metadata and logged artifacts from the supplied run.

### Run the ML pipeline

Run these commands from the `student1/` directory:

```bash
python -m pip install -r requirements.txt
python train.py
python evaluate.py
python track_existing_model.py
python -m pytest -q
```

`train.py` creates a new training run. `track_existing_model.py` evaluates and logs the already-saved model; it does not retrain it.

### Model promotion policy

A model is approved only when both conditions are met:

- Accuracy >= 0.90
- Macro F1 >= 0.90

If a baseline F1 score is supplied, the new model must also exceed it. The decision is saved in `promotion_result.json` and recorded as MLflow run tags.

The promotion gate records an approval decision; it does not register or deploy a model to a production serving environment.

### Model input order

The model expects features in this order:

```text
[sepal_length, sepal_width, petal_length, petal_width]
```

Example:

```python
import joblib

model = joblib.load("models/iris_model.joblib")
prediction = model.predict([[5.1, 3.5, 1.4, 0.2]])
print(prediction)
```

---

# Student 2 — FastAPI & Testing

## Overview

This component exposes the approved Iris classification model through a REST API built with FastAPI. It validates incoming prediction data, returns structured prediction results, checks service health, and uses automated tests to verify API behavior.

### API implementation

The API is implemented in `app_s2/`:

- `main.py`: creates the FastAPI application and defines the `/health` and `/predict` endpoints.
- `schemas.py`: defines Pydantic request and response models.
- `model_loader.py`: loads the trained model only when `promotion_result.json` contains an APPROVED status. It also checks that the promotion result and model file exist.

### API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Returns the service health status and whether the model is loaded. |
| POST | `/predict` | Accepts four Iris measurements and returns the predicted class and class name. |

The prediction request contains four numerical features: `sepal_length`, `sepal_width`, `petal_length`, and `petal_width`.

Pydantic validation rejects non-finite values, zero or negative measurements, missing fields, and unexpected extra fields. Invalid requests receive HTTP 422 responses. Prediction failures are handled with an HTTP 500 response.

### Example prediction request

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

Example response:

```json
{
  "prediction": 0,
  "class_name": "setosa"
}
```

The class mapping is:

| Prediction | Iris species |
|---|---|
| 0 | setosa |
| 1 | versicolor |
| 2 | virginica |

### Automated API tests

The test suite is located in `tests_s2/test_api.py` and uses `pytest` with FastAPI's `TestClient`.

It contains 10 tests covering:

- Health endpoint response and model-loaded status.
- Correct predictions for setosa, versicolor, and virginica.
- Missing required features.
- Unexpected extra features.
- Negative and zero measurements.
- Invalid string input.
- Requests to an unknown endpoint.

Run the tests from the repository root:

```bash
python -m pytest -q tests_s2/
```

The implemented test suite has passed all 10 tests.

---

# Student 3 — Docker & CI/CD

## Docker implementation

- `Dockerfile`: multi-stage build using a pinned `python:3.12.15-slim-trixie` base image. The build stage installs dependencies and refuses to build unless `promotion_result.json` is APPROVED. The runtime stage uses a non-root user (UID 10001) and defines a health check on `/health`.
- `.dockerignore`: allow-list that limits the image contents to the API code, promoted model, and promotion result. MLflow databases, experiment artifacts, tests, and caches are excluded.
- `requirements-api.txt`: runtime-only dependencies, excluding MLflow and pytest. It pins `scikit-learn==1.6.1` to match the trained model.
- `scripts/smoke_test.sh` and `scripts/sample_request.json`: verify the health endpoint, a valid prediction, and rejection of invalid input with HTTP 422.
- `.trivyignore`: file for documenting reviewed and accepted vulnerability exceptions; currently empty.

## CI/CD pipeline

The workflow is defined in `.github/workflows/ci.yml`.

| Job | Trigger / dependency | Purpose |
|---|---|---|
| `test` | Every pull request and push to `main` | Runs pytest on Student 1's `tests/` and Student 2's `tests_s2/`. |
| `dependency-scan` | Every pull request and push to `main` | Runs pip-audit against packages shipped in the image. |
| `docker` | After the test and dependency-scan jobs pass | Builds the image, checks non-root execution, runs smoke and Docker health checks, scans with Trivy, and pushes to GHCR on `main` only. |

The Trivy gate checks for fixable critical vulnerabilities and leaked secrets. GitHub Actions are pinned to full commit SHAs.

Images are published to:

```text
ghcr.io/skinny2k/mlops-project:<short-sha>
ghcr.io/skinny2k/mlops-project:latest
```

### Build and run locally

Run from the repository root:

```bash
docker build -t iris-api:local .
docker run --rm -d --name iris -p 8000:8000 iris-api:local
bash scripts/smoke_test.sh http://localhost:8000
docker stop iris
```

### Pull and run the published image

```bash
docker pull ghcr.io/skinny2k/mlops-project:latest
docker run --rm -p 8000:8000 ghcr.io/skinny2k/mlops-project:latest
```

---

# Student 4 — Kubernetes, GitOps & Documentation

## Kubernetes resources

- `k8s/deployment.yaml`: deploys two replicas of the CI-built image, pinned to a commit SHA rather than `latest`. Configures rolling updates, startup/readiness/liveness probes on `/health`, CPU and memory requests/limits, ConfigMap environment variables, non-root execution, and a read-only filesystem.
- `k8s/service.yaml`: NodePort Service mapping port 80 to container port 8000, using node port 30080.
- `k8s/configmap.yaml`: provides runtime settings, including `UVICORN_LOG_LEVEL`, `UVICORN_TIMEOUT_KEEP_ALIVE`, `APP_ENV`, `MODEL_NAME`, and `MODEL_PATH`.
- `k8s/secret.example.yaml`: example reference for a GHCR pull secret. It is not applied because the image is public; credentials are never committed to Git.
- `k8s/pdb.yaml`, `k8s/namespace.yaml`, and `k8s/kustomization.yaml`: define the PodDisruptionBudget, namespace, and Kustomize resources. Apply them together with `kubectl apply -k k8s/`.

## GitOps and deployment automation

- `gitops/argocd-application.yaml`: optional Argo CD application that keeps minikube synchronized with the `k8s/` directory on `main`.
- `scripts/deploy_minikube.sh`: deploys the application to minikube.
- `scripts/reliability_test.sh`: performs reliability checks, including load/SLO checks, pod termination, rolling restart, and checks for restarts or OOM events.
- CI validation: the `k8s-validate` job renders Kustomize resources, validates Kubernetes schemas with kubeconform, and checks that the deployment image uses a SHA tag.
- GitOps CI: after an image is published on `main`, the workflow updates the image tag in `k8s/deployment.yaml` and commits the change.

## Quick deployment

```bash
minikube start --cpus=2 --memory=4096
kubectl apply -k k8s/
kubectl -n mlops rollout status deployment/iris-api
minikube service iris-api -n mlops --url
bash scripts/reliability_test.sh <url>
```

Keep the minikube service command running where required by your operating system, and use the URL it prints for the reliability test.

## Project documentation

- [Deployment Guide](docs/DEPLOYMENT.md): step-by-step deployment instructions.
- [Runbook](RUNBOOK.md): troubleshooting and operational procedures.
- [Architecture](docs/ARCHITECTURE.md): architecture diagram.
- [Cost Analysis](COST.md): cost analysis.

---

# Project 2 — Role 2: AI Agent

An Ollama-powered assistant (`agent/`) that answers natural-language questions about Iris flowers. When a user asks for a prediction, the LLM calls the existing `POST /predict` endpoint as a real tool, and the agent explains the API's actual answer. It runs as a separate service and does not change the Iris API, the model, or Role 1's Ollama deployment.

| File or folder | Purpose |
|---|---|
| `agent/` | Agent package: Ollama client, tool calling (native or JSON fallback), prediction tool, FastAPI app (`POST /agent/chat`). |
| `tests_agent/` | Unit tests (Ollama and `/predict` mocked), integration tests with the real Iris API in-process, and optional live tests. |
| `Dockerfile.agent`, `requirements-agent.txt` | Agent image (no ML libraries; predictions come from the iris-api). |
| `docker-compose.agent.yml` | Local run of iris-api and the agent, with Ollama kept external. |
| `agent-k8s/`, `gitops/agent-application.yaml` | Kubernetes manifests (namespace `ai-agent`) and optional Argo CD application. |
| `scripts/agent_demo.py` | Runs the demonstration scenarios. |

```bash
export OLLAMA_BASE_URL=http://127.0.0.1:11434 OLLAMA_MODEL=qwen3:1.7b PREDICTION_API_URL=http://127.0.0.1:8000
uvicorn agent.main:create_app --factory --port 8001
python -m pytest -v tests_agent
```

Full documentation, with architecture and sequence diagrams: [docs/AI_AGENT.md](docs/AI_AGENT.md).

---

# Part 2 · Role 4 — Observability & SRE

Every chat turn is traced in MLflow (LLM, retrieval and tool spans, tagged with the request ID),
the agent exposes Prometheus metrics on `/metrics`, and Grafana shows the golden signals, tokens,
drift and a 99% availability SLO with burn-rate alerts.

```bash
kubectl apply -k monitoring/                                   # MLflow, Prometheus, Grafana
bash scripts/observability_traffic.sh <agent-url> 3            # send demo traffic
bash scripts/simulate_fault.sh start | stop                    # simulate / repair an outage
```

Full guide and demo runbook: [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md).
