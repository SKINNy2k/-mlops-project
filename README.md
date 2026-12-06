# Iris Classification Service — AI381 MLOps Project

A production-style ML service: an Iris classifier (scikit-learn, tracked in MLflow, gated by a promotion check), served by FastAPI, built and scanned in CI, published to GHCR and deployed to Kubernetes (minikube) with GitOps.

## One-command start

With minikube running (`minikube start`):

```bash
kubectl apply -k k8s/
```

That deploys everything (namespace, ConfigMap, Deployment with 2 replicas, Service, PodDisruptionBudget) using the image CI pushed. Then open the service with `minikube service iris-api -n mlops --url` and run `bash scripts/reliability_test.sh <url>`.

Without Kubernetes, one command runs the published image:

```bash
docker run --rm -p 8000:8000 ghcr.io/skinny2k/mlops-project:latest
```

| Doc | |
|---|---|
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | step-by-step deployment |
| [RUNBOOK.md](RUNBOOK.md) | troubleshooting, deploy and rollback |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | architecture diagram |
| [COST.md](COST.md) | cost analysis |

---
# Student 1 — ML Pipeline & MLflow

## Project: Iris Flower Classification

This component trains and evaluates a three-class Iris classifier, tracks experiments with MLflow, and applies a metric-based promotion gate.

### Dataset and model
- Scikit-learn Iris dataset: 150 samples, 4 numerical features, 3 species.
- Stratified train/test split: 80% / 20%, `random_state=42`.
- Pipeline: `StandardScaler` + `LogisticRegression(max_iter=200)`.

### Files
- `train.py`: training, evaluation metrics, model/artifact logging.
- `evaluate.py`: evaluation of the saved model.
- `mlflow_config.py`: portable SQLite tracking and artifact paths.
- `track_existing_model.py`: tracks the existing model without retraining.
- `promotion_gate.py`: validates metrics and records APPROVED/REJECTED decision tags in MLflow.
- `models/iris_model.joblib`: trained model used by the downstream API.
- `tests/`: evaluation and promotion-gate unit tests.
- `mlflow.db`, `mlruns/`: experiment metadata and logged artifacts from the supplied run.

### Setup
Run these commands from this directory (`student1/`):

```bash
python -m pip install -r requirements.txt
python train.py
python evaluate.py
python track_existing_model.py
python -m pytest -q
```

`train.py` trains a new run. `track_existing_model.py` evaluates and logs the already saved model and does not retrain it.

### Promotion policy
A model is APPROVED only when Accuracy >= 0.90 and macro F1 >= 0.90. If a baseline F1 is supplied, the new model must also exceed it. The decision is saved to `promotion_result.json` and recorded as MLflow run tags. This implementation records a promotion decision; it does not register or deploy a model to a production serving environment.

### Model input order
`[sepal_length, sepal_width, petal_length, petal_width]`

```python
import joblib
model = joblib.load("models/iris_model.joblib")
prediction = model.predict([[5.1, 3.5, 1.4, 0.2]])
print(prediction)
```

---

# Student 3 — Docker & CI/CD

### Files
- `Dockerfile`: multi-stage build on a pinned `python:3.12.15-slim-trixie` base. Stage 1 installs dependencies and **refuses to build if `promotion_result.json` is not `APPROVED`**. Stage 2 is a small runtime image that runs as a non-root user (uid 10001) and has a `HEALTHCHECK` on `/health`.
- `.dockerignore`: allow-list. Only the API code, the promoted model and its promotion result reach the image; `mlflow.db`, `mlruns/`, tests and caches never do.
- `requirements-api.txt`: runtime-only dependencies for the image (no MLflow/pytest), with `scikit-learn==1.6.1` to match the trained model.
- `scripts/smoke_test.sh` + `scripts/sample_request.json`: checks `/health`, a `/predict` call and a rejected invalid input (422).
- `.github/workflows/ci.yml`: the pipeline.
- `.trivyignore`: the list of CVEs the team has reviewed and accepted (empty for now).

### Pipeline (`.github/workflows/ci.yml`)
| Job | Runs on | What it does |
|---|---|---|
| `test` | every PR and push to `main` | `pytest` on `tests/` (Student 1) and `tests_s2/` (Student 2) |
| `dependency-scan` | every PR and push to `main` | `pip-audit` on the packages that ship in the image |
| `docker` | after both pass | build, non-root check, smoke test, Docker health check, Trivy scan (report + gate on fixable CRITICAL vulns and leaked secrets), then **push to GHCR on `main` only** |

All actions are pinned to full commit SHAs. Images are published as
`ghcr.io/skinny2k/mlops-project:<short-sha>` and `:latest` (the repo name starts with `-`, which is not a valid image name).

### Run locally
```bash
docker build -t iris-api:local .
docker run --rm -d --name iris -p 8000:8000 iris-api:local
bash scripts/smoke_test.sh http://localhost:8000
docker stop iris
```

### Pull the published image
```bash
docker pull ghcr.io/skinny2k/mlops-project:latest
docker run --rm -p 8000:8000 ghcr.io/skinny2k/mlops-project:latest
```

---

# Student 4 — Kubernetes, GitOps & documentation

### Files
- `k8s/deployment.yaml`: 2 replicas of the CI-built image (pinned to the commit SHA, never `latest`), zero-downtime rolling update, startup/readiness/liveness probes on `/health`, CPU/memory requests and limits, env from the ConfigMap, non-root + read-only filesystem.
- `k8s/service.yaml`: `NodePort` Service, port 80 → container 8000, node port 30080.
- `k8s/configmap.yaml`: runtime settings as environment variables (`UVICORN_LOG_LEVEL`, `UVICORN_TIMEOUT_KEEP_ALIVE`, `APP_ENV`, `MODEL_NAME`, `MODEL_PATH`).
- `k8s/secret.example.yaml`: reference for a GHCR pull secret, not applied (the image is public; no secret ever goes in Git).
- `k8s/pdb.yaml`, `k8s/namespace.yaml`, `k8s/kustomization.yaml`: `kubectl apply -k k8s/` deploys everything into the `mlops` namespace.
- `gitops/argocd-application.yaml`: optional Argo CD app that keeps minikube in sync with `k8s/` on `main`.
- `scripts/deploy_minikube.sh`, `scripts/reliability_test.sh`: deploy + smoke test, and reliability checks (load/SLO, pod kill, rolling restart, restarts/OOM).
- CI additions in `.github/workflows/ci.yml`: `k8s-validate` (kustomize render, kubeconform schema check, "image must be a SHA tag") on every PR, and `gitops`, which after a publish on `main` writes the new tag into `k8s/deployment.yaml` and commits it.

### Docs
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md): step-by-step deployment instructions
- [RUNBOOK.md](RUNBOOK.md): troubleshooting and operations
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): architecture diagram
- [COST.md](COST.md): cost analysis

### Quick start
```bash
minikube start --cpus=2 --memory=4096
kubectl apply -k k8s/
kubectl -n mlops rollout status deployment/iris-api
minikube service iris-api -n mlops --url   # keep open on Windows/macOS; use the printed URL
bash scripts/reliability_test.sh <url>
```
