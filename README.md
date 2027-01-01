# Iris Classification — End-to-End MLOps & AI Agent Project

An end-to-end MLOps project that takes a machine-learning model from training and evaluation to a tested API, container image, Kubernetes deployment, and GitOps delivery. The extended project adds a local-LLM-powered AI agent that can call the classifier as a real tool, security guardrails, and production-style observability.

The system classifies Iris flowers into **setosa**, **versicolor**, or **virginica** from four measurements. Project 2 builds on the original Iris service rather than replacing it.

---

## Project at a glance

| Area | What the project implements |
|---|---|
| Machine learning | Scikit-learn pipeline, reproducible training, evaluation, MLflow experiment tracking, metric-based promotion gate |
| API | FastAPI prediction service with Pydantic validation and automated tests |
| Containerization | Multi-stage Docker image, non-root runtime, health check, minimal runtime dependencies |
| CI/CD & security | GitHub Actions, automated tests, dependency audit, Kubernetes manifest validation, Trivy image scan, GHCR publishing |
| Deployment | Kubernetes on Minikube, readiness/liveness/startup probes, resource limits, replicas, PodDisruptionBudget |
| GitOps | Immutable image tags, Git as deployment source of truth, optional Argo CD reconciliation |
| LLM infrastructure | Ollama served inside Kubernetes with persistent model storage; Qwen3 1.7B selected for the current configuration |
| AI agent | Natural-language Iris assistant with LLM tool calling and a real connection to `POST /predict` |
| Guardrails | Prompt-injection blocking, PII redaction, input limits, validated tool arguments, bounded tool rounds |
| Observability | MLflow traces, Prometheus metrics, Grafana dashboard, feature-drift signals, SLO and alert rules |

## Architecture

### Part 1 — Core MLOps service

```mermaid
flowchart LR
    D[(Iris dataset)] --> T[Training pipeline]
    T --> E[Evaluation]
    E --> G{Promotion gate}
    G -->|Approved| M[(Versioned model artifact)]
    M --> API[FastAPI /predict]
    API --> IMG[Docker image]
    IMG --> CI[GitHub Actions]
    CI --> REG[(GHCR)]
    REG --> K8S[Kubernetes / Minikube]
    U((User)) --> SVC[Service]
    SVC --> API
    T -.-> ML[(MLflow tracking)]
```

### Project 2 — AI agent and observability

```mermaid
flowchart LR
    U((User)) -->|POST /agent/chat| AG[AI agent]
    AG -->|LLM request| OL[Ollama · Qwen3 1.7B]
    AG -->|prediction tool| API[Iris API · POST /predict]
    API --> M[(Promoted Iris model)]
    AG -.->|chat traces and spans| ML[(MLflow)]
    PR[Prometheus] -->|scrapes /metrics| AG
    GR[Grafana] --> PR
    SEC[Role 3 guardrails] -.-> AG
```

The core classifier remains the source of truth for predictions. The agent does not load, copy, or retrain the model: it collects and validates measurements, calls the existing API, and explains the API's returned class.

---

## Repository documentation

| Document | Description |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Part 1 and Project 2 architecture diagrams and request paths |
| [Deployment guide](docs/DEPLOYMENT.md) | Deploy the core Iris API to Minikube |
| [Runbook](RUNBOOK.md) | Operational checks, troubleshooting, rollback and routine operations |
| [Cost analysis](COST.md) | Local resource use, cloud estimates and LLM benchmark methodology |
| [AI agent guide](docs/AI_AGENT.md) | Agent architecture, tool calling, configuration, tests and demo |
| [LLM infrastructure](docs/LLM_INFRA.md) | Ollama Kubernetes resources, model storage, seeding and connectivity checks |
| [Model selection](docs/MODEL_SELECTION.md) | Qwen3 and Llama 3.2 comparison, assumptions and selection rationale |
| [Observability & SRE](docs/OBSERVABILITY.md) | MLflow tracing, Prometheus metrics, Grafana, drift, SLO and alerting |

---

# Part 1 — Core MLOps pipeline

The first part of the project builds and deploys a conventional ML prediction service. The four student workstreams are integrated into one delivery path.

## Student 1 — ML pipeline and MLflow

### Dataset and model

- Dataset: Scikit-learn Iris dataset — 150 samples, 4 numerical features and 3 species.
- Split: stratified 80% training / 20% testing, with `random_state=42`.
- Pipeline: `StandardScaler` followed by `LogisticRegression(max_iter=200)`.
- Feature order: `sepal_length`, `sepal_width`, `petal_length`, `petal_width`.

### Main responsibilities

- Train and evaluate the classifier.
- Track experiments, parameters, metrics and artifacts in MLflow.
- Save the model artifact consumed by the API.
- Apply a metric-based promotion gate before the model can be used by the container build.

### Promotion policy

A model is approved only when both conditions are met:

- Accuracy >= 0.90
- Macro F1 >= 0.90

When a baseline F1 score is supplied, the candidate must also exceed it. The decision is saved in `promotion_result.json` and recorded in MLflow. The gate records an approval decision; it is not itself a model registry or production deployment.

### Main files

- `student1/train.py` — training and MLflow logging.
- `student1/evaluate.py` — model evaluation.
- `student1/mlflow_config.py` — tracking and artifact configuration.
- `student1/track_existing_model.py` — track the existing artifact without retraining.
- `student1/promotion_gate.py` — metric-based approval decision.
- `student1/models/iris_model.joblib` — model artifact consumed by the API.

Run from `student1/`:

```bash
python -m pip install -r requirements.txt
python train.py
python evaluate.py
python track_existing_model.py
python -m pytest -q
```

## Student 2 — FastAPI and testing

The prediction service is implemented in `app_s2/`. It loads the approved model and exposes a small REST interface.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service health and model-loaded status |
| `POST` | `/predict` | Predict an Iris species from four measurements |
| `GET` | `/docs` | Interactive OpenAPI documentation |

Example request:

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

The API uses Pydantic schemas to reject missing fields, unexpected extra fields, non-finite values and zero or negative measurements. Invalid requests receive HTTP 422. The model loader checks that the promotion result is approved and that the required model artifact exists.

Main files:

- `app_s2/main.py` — FastAPI application and endpoints.
- `app_s2/schemas.py` — request and response validation.
- `app_s2/model_loader.py` — approved-model loading.
- `tests_s2/test_api.py` — API behavior and validation tests.

Run API tests from the repository root:

```bash
python -m pytest -q tests_s2/
```

## Student 3 — Docker and CI/CD

### Containerization

- Multi-stage Docker build using a pinned Python base image.
- Build gate refuses to package a model unless `promotion_result.json` is `APPROVED`.
- Non-root runtime user (UID 10001).
- Runtime-only dependencies; training, MLflow and test dependencies are excluded from the API image.
- Health check against `/health`.
- `.dockerignore` allow-lists the files included in the image.

### GitHub Actions pipeline

The workflow is defined in `.github/workflows/ci.yml`.

| Job | Purpose |
|---|---|
| `test` | Run Student 1 and Student 2 test suites |
| `dependency-scan` | Audit dependencies shipped in the runtime image |
| `k8s-validate` | Render and validate Kubernetes manifests and image-tag policy |
| `docker` | Build the image, verify non-root execution, run smoke/health checks, scan with Trivy and publish on `main` |
| `gitops` | Update the Kubernetes image reference to the newly published commit-SHA tag |

The pipeline runs on pull requests and pushes to `main`. Image publishing is restricted to `main`; pull-request runs validate changes without publishing throwaway images. GitHub Actions are pinned to full commit SHAs.

Published images:

```text
ghcr.io/skinny2k/mlops-project:<short-commit-sha>
ghcr.io/skinny2k/mlops-project:latest
```

The Kubernetes Deployment uses an immutable commit-SHA image reference rather than relying on `latest`.

### Build and run locally

From the repository root:

```bash
docker build -t iris-api:local .
docker run --rm -d --name iris -p 8000:8000 iris-api:local
bash scripts/smoke_test.sh http://localhost:8000
docker stop iris
```

## Student 4 — Kubernetes, GitOps and documentation

### Kubernetes

The core service is deployed in the `mlops` namespace.

- Two API replicas behind a Kubernetes Service.
- Startup, readiness and liveness probes on `/health`.
- CPU and memory requests and limits.
- Rolling updates configured to preserve availability.
- PodDisruptionBudget with `minAvailable: 1`.
- Non-root container execution and a read-only root filesystem.
- Kustomize manifests under `k8s/`.

### GitOps

Git is the source of truth for the deployed image version. After a successful image build, CI updates the SHA-tagged image reference in `k8s/deployment.yaml`. The cluster can be updated with `kubectl apply -k k8s/` or reconciled by the optional Argo CD application in `gitops/argocd-application.yaml`.

### Deploy to Minikube

Prerequisites: Docker, Minikube, kubectl and Git.

```bash
minikube start --cpus=2 --memory=4096
kubectl apply -k k8s/
kubectl -n mlops rollout status deployment/iris-api
kubectl -n mlops get deploy,pods,svc,pdb
```

On Windows/macOS with the Docker driver, use a separate terminal and keep this command running:

```bash
minikube service iris-api -n mlops --url
```

Use the printed URL for a health check and prediction:

```bash
curl <URL>/health
curl -X POST <URL>/predict -H "Content-Type: application/json" -d @scripts/sample_request.json
```

Run the reliability checks:

```bash
bash scripts/reliability_test.sh <URL>
```

The script exercises health and prediction behavior, invalid-input rejection, load/latency checks, pod replacement and rollout behavior. See the [deployment guide](docs/DEPLOYMENT.md) for the full procedure and platform-specific notes.

---

# Project 2 — AI agent, guardrails and observability

Project 2 extends the Iris API with an LLM-powered assistant. The work is separated into four roles that integrate around the existing prediction service.

## Role 1 — LLM infrastructure

Role 1 provides the shared Ollama inference service in the dedicated `llm-infra` namespace.

### Infrastructure components

- Ollama Kubernetes Deployment.
- ClusterIP Service for in-cluster agent access.
- PersistentVolumeClaim for model storage.
- Kustomize configuration under `llm-infra/`.
- Argo CD application at `gitops/ollama-application.yaml`, configured for automated sync, pruning and self-healing.
- Resource requests/limits, health probes and container security settings.
- Model seeding workflow that copies an already available local model store into a new, empty persistent volume.

### Model selection

The current configuration uses `qwen3:1.7b`. The selection memo compares it with `llama3.2:3b` using local RTX 4060 runs, English and Arabic prompts, throughput, time to first token and estimated unit cost.

Qwen was retained for the current configuration because the measured runs showed higher mean output throughput and lower estimated cost in both tested prompts. Llama had lower mean time to first token in those runs. These are limited local measurements, not a broad language-quality evaluation or a cloud cost quote. See [Model selection](docs/MODEL_SELECTION.md) and [Cost analysis](COST.md) for the methodology and caveats.

The agent is configured through:

```text
OLLAMA_BASE_URL=http://ollama.llm-infra.svc.cluster.local:11434
OLLAMA_MODEL=qwen3:1.7b
```

The model must already exist in the Ollama store. The infrastructure scripts do not pull models automatically. See [LLM infrastructure](docs/LLM_INFRA.md) before deploying or seeding a model.

## Role 2 — AI agent and tool calling

The agent is a separate FastAPI service in the `agent/` package. It accepts natural-language messages, maintains bounded conversation history and uses Ollama to decide whether to answer directly or call a tool.

### Agent request flow

1. The user sends a message to `POST /agent/chat`.
2. The agent loads the relevant conversation history.
3. The configured Ollama model generates a response or requests the `predict_iris_species` tool.
4. The agent extracts and validates the four Iris measurements.
5. The prediction tool calls the existing Iris API's `POST /predict`.
6. The real API result is returned to the LLM for explanation, with a deterministic fallback if the explanation does not match the prediction.
7. The agent returns a structured response including tool-call status and, when available, the actual prediction.

The agent supports Ollama native tool calling and a structured-JSON fallback. It does not invent a class prediction when required measurements are missing, validation fails or the prediction API is unavailable.

### Agent endpoint

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/agent/chat` | Send a message and optionally continue a conversation |
| `GET` | `/health` | Agent process health |
| `GET` | `/health/dependencies` | Check Ollama/model and prediction API availability |
| `GET` | `/agent/tools` | Inspect the tool specification |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/docs` | Interactive API documentation |

### Run locally

Start the Iris API in one terminal:

```bash
uvicorn app_s2.main:app --port 8000
```

Make sure Ollama is running and the configured model is already installed. In another terminal, set the required environment variables and start the agent:

```bash
export OLLAMA_BASE_URL=http://127.0.0.1:11434
export OLLAMA_MODEL=qwen3:1.7b
export PREDICTION_API_URL=http://127.0.0.1:8000
uvicorn agent.main:create_app --factory --port 8001
```

On Windows PowerShell, use `$env:NAME="value"` instead of `export NAME=value`.

Send a sample chat request:

```bash
curl -X POST http://127.0.0.1:8001/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Which species has sepal length 5.1, sepal width 3.5, petal length 1.4 and petal width 0.2?"}'
```

For Docker Compose, the repository includes `docker-compose.agent.yml`. Ollama remains an external dependency:

```bash
OLLAMA_BASE_URL=http://host.docker.internal:11434 docker compose -f docker-compose.agent.yml up --build
```

Full setup, configuration, tool-calling behavior and test instructions are in [docs/AI_AGENT.md](docs/AI_AGENT.md).

## Role 3 — Agent guardrails and safe behavior

Role 3 adds request-level safeguards around the AI agent. These controls are applied before the message is passed to the LLM and are complemented by validation in the tool path.

- **Prompt-injection detection:** blocks common direct attempts to override instructions or reveal system/developer prompts.
- **PII redaction:** detects and redacts common email addresses and phone numbers before the message is sent to the LLM. This also means the downstream trace receives the redacted message.
- **Input-size limit:** rejects messages that exceed the configured maximum length.
- **Schema validation:** request bodies and prediction measurements are validated; unexpected fields and invalid values are rejected.
- **Grounded tool arguments:** the agent checks tool arguments against measurements found in the user's message and validates them before calling the prediction API.
- **Bounded tool execution:** the number of tool rounds and conversation history are limited by configuration.
- **Deterministic prediction handling:** the agent uses the API's actual prediction and avoids returning a prediction when input is missing, invalid or the service fails.

Guardrail blocks and PII redactions are exposed as Prometheus counters. These safeguards reduce common risks but are not a guarantee against every prompt-injection technique or every form of sensitive-data disclosure.

Implementation: `agent/security.py`, `agent/api/routes.py`, `agent/config.py` and the agent tool/orchestration modules.

## Role 4 — Observability and SRE

Role 4 makes the agent and its dependencies observable.

### Distributed traces with MLflow

Each chat turn creates an MLflow trace with spans for conversation-history retrieval, Ollama calls, tool execution and the Iris API request. A shared request ID links the trace to agent logs and is forwarded to the prediction API.

### Metrics with Prometheus

The agent exposes `GET /metrics`, including:

- HTTP request volume, latency and in-flight requests.
- Chat outcomes and error codes.
- Ollama request latency, token counts and outcomes.
- Tool-call and prediction-API activity.
- Dependency availability.
- Feature-input drift and prediction-class counts.
- Guardrail blocks and PII redactions.

### Grafana dashboard, SLO and alerts

The Grafana dashboard visualizes service health, traffic, errors, latency, tokens, drift and alert status. The documented chat availability SLO is **99% over 28 days**. Prometheus rules include fast and slow error-budget burn alerts, dependency-down alerts, high chat latency and input-drift alerts.

The observability stack is defined under `monitoring/` and can be deployed with:

```bash
kubectl apply -k monitoring/
```

Send demonstration traffic and inspect traces/dashboard data using:

```bash
bash scripts/observability_traffic.sh <agent-url> 3
```

The fault simulation script can scale the prediction API down and restore it for a failure-diagnosis demonstration:

```bash
bash scripts/simulate_fault.sh start
bash scripts/simulate_fault.sh stop
```

See [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md) for deployment details, trace inspection, dashboard panels, alert logic and the demo runbook.

---

## Testing and verification

Run the relevant checks from the repository root:

```bash
# Core API tests
python -m pytest -q tests_s2/

# Agent tests
python -m pytest -q tests_agent/

# Core image smoke test (after building the image)
bash scripts/smoke_test.sh http://localhost:8000
```

The CI workflow also runs the Student 1 tests, dependency auditing, Kubernetes manifest validation, Docker checks and image security scanning. Observability alert rules are tested with `promtool` in CI.

Some checks require external services or a running cluster. Unit tests with mocked dependencies do not prove that the live Ollama, agent, prediction API and monitoring stack are connected. For a live integration demonstration, verify each dependency and the agent's `/health/dependencies` endpoint in the target environment.

## Configuration and operational notes

- Do not commit secrets, credentials, local `.env` files or private registry tokens.
- The agent requires `OLLAMA_BASE_URL`, `OLLAMA_MODEL` and `PREDICTION_API_URL`; it intentionally has no implicit production service URLs.
- In Kubernetes, use service DNS names and configure each namespace independently. A ConfigMap in one namespace cannot be referenced directly from another namespace.
- Seed the Ollama PVC only when it is new and empty. Do not overwrite an existing model store.
- The model comparison's hourly compute rate is an assumption for estimating unit cost, not an actual cloud invoice.
- Check the [Runbook](RUNBOOK.md) and relevant role guide before operational changes.

## Technology stack

Python · scikit-learn · FastAPI · Pydantic · MLflow · Ollama · Qwen3 · Docker · GitHub Actions · GHCR · Trivy · Kubernetes · Minikube · Kustomize · Argo CD · Prometheus · Grafana · pytest

---

## Project scope

This repository demonstrates the integration of the machine-learning lifecycle with API engineering, containerization, CI/CD, Kubernetes, GitOps, LLM tool use, security guardrails and observability. The project is designed as an educational end-to-end system; performance figures and cost estimates are tied to the specific hardware, configurations and test procedures documented in the repository.
