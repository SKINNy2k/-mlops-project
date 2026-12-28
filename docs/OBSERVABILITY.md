# Observability and SRE (Role 4)

Role 4 makes the AI agent observable: **traces** of every chat turn (LLM, retrieval and
tool calls) in **MLflow**, **metrics** in **Prometheus**, one **Grafana** dashboard with the
golden signals, tokens and drift, and one **SLO** with **alerts**.

```mermaid
flowchart LR
    U((User)) -->|POST /agent/chat<br/>X-Request-ID| A[iris-agent<br/>ns ai-agent]
    A -->|/api/chat| O[Ollama qwen3:1.7b<br/>ns llm-infra]
    A -->|/predict tool call| P[iris-api<br/>ns mlops]
    A -.->|1 trace per chat turn| M[(MLflow :5000<br/>ns monitoring)]
    PR[Prometheus :9090<br/>SLO rules + alerts] -->|scrape /metrics every 15 s| A
    G[Grafana :3000<br/>dashboard from Git] -->|PromQL| PR
    ARGO[Argo CD] -.->|sync monitoring/| PR & G & M
```

| What | Where in the repo |
|---|---|
| Tracing (MLflow spans) | `agent/tracing.py`, used in `agent/orchestrator.py`, `agent/llm.py`, `agent/services/prediction_client.py` |
| Metrics (`GET /metrics`) | `agent/metrics.py`, `agent/main.py` (HTTP middleware), `agent/api/routes.py` (guardrails) |
| MLflow, Prometheus, Grafana | `monitoring/` (kustomize), Argo CD: `gitops/monitoring-application.yaml` |
| SLO rules and alerts (+ tests) | `monitoring/prometheus/alerts.yml`, `monitoring/prometheus/alerts_test.yml` |
| Dashboard | `monitoring/grafana/dashboards/iris-agent.json` |
| Tests | `tests_agent/unit/test_observability.py` (22 tests), `promtool test rules` in CI |
| Demo scripts (bash + curl, work in Git Bash) | `scripts/observability_traffic.sh`, `scripts/simulate_fault.sh` |

## 1. Tracing

One chat turn = one MLflow trace in experiment `iris-agent`:

```
chat_turn                       AGENT       tags: request_id, conversation_id, outcome, error_code, llm_model
├─ retrieve_conversation_history RETRIEVER  earlier turns read from the conversation store
├─ ollama.chat                  CHAT_MODEL  messages in, answer/tool call out, prompt_tokens, completion_tokens, duration
├─ tool.predict_iris_species    TOOL        arguments, status, drift scores
│  └─ iris_api.predict          HTTP        POST /predict, http.status_code, duration
└─ ollama.chat                  CHAT_MODEL  final explanation
```

* The `request_id` tag is the same `X-Request-ID` that is in every agent log line and is
  forwarded to `/predict`, so one ID connects the trace, the logs of the agent and the logs of iris-api.
  Find a trace in MLflow: **Experiments → iris-agent → Traces**, search `tags.request_id = '<id>'`.
* Failed spans have status `ERROR` and an `error` attribute (for example `prediction_service_unavailable`).
* Only the lightweight `mlflow-tracing` client is installed in the agent (not the full MLflow).
  If MLflow is down or not configured the agent keeps answering; tracing retries at most every 30 s.
  Settings: `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME` in `agent-k8s/configmap.yaml`.
* Messages are traced **after** PII redaction (Role 3), so e-mails and phone numbers do not reach MLflow.

## 2. Metrics (`GET /metrics` on the agent)

| Signal | Metric |
|---|---|
| Traffic | `agent_http_requests_total{method,path,status}` |
| Errors | `agent_chat_turns_total{outcome=success\|handled\|failed}`, `agent_chat_errors_total{code}` |
| Latency | `agent_http_request_duration_seconds`, `agent_chat_turn_duration_seconds`, `agent_llm_request_duration_seconds`, `agent_prediction_api_duration_seconds` |
| Saturation | `agent_http_requests_in_flight`, `process_cpu_seconds_total`, `process_resident_memory_bytes` |
| Tokens | `agent_llm_tokens_total{model,kind=prompt\|completion}` (Ollama `prompt_eval_count`, `eval_count`) |
| LLM / tools | `agent_llm_requests_total{model,outcome}`, `agent_tool_calls_total{tool,status}`, `agent_prediction_api_requests_total{status}` |
| Dependencies | `agent_dependency_up{dependency=ollama\|prediction_api}` (checked every 15 s in the background) |
| Drift | `agent_feature_drift_score{feature}`, `agent_prediction_input_cm{feature}`, `agent_predictions_total{class_name}` |
| Guardrails | `agent_guardrail_blocks_total{reason}`, `agent_pii_redactions_total` |

Unknown URL paths are reported as `path="other"` so a scanner cannot create thousands of time series.

### Drift

For each of the 4 features the agent keeps the last 50 inputs sent to `/predict` and computes
`drift score = |mean(last 50) − training mean| / training std`. The reference is the training split
of `train.py` (120 rows, `random_state=42`): sepal_length 5.84 ± 0.84, sepal_width 3.05 ± 0.45,
petal_length 3.77 ± 1.77, petal_width 1.21 ± 0.76 cm. A score above 1 means "the average input is more
than one standard deviation away from what the model was trained on". Output drift is shown as the
share of predicted classes (training data is 1/3 each).

## 3. SLO and alerts

**SLO (availability): 99% of chat turns are answered without a system failure, over 28 days.**

* SLI = `1 − failed turns / all turns`, from `agent_chat_turns_total`.
* `failed` = the system broke: LLM unavailable or timed out, `/predict` unreachable or returning 5xx,
  too many tool rounds, internal error.
* `handled` = the user's input was the problem (missing measurement, invalid value) and the agent
  answered correctly, so it is **not** counted against the SLO. Blocked prompt injections are not chat turns.
* Error budget = 1% of turns.

| Alert | Fires when | Severity |
|---|---|---|
| `AgentErrorBudgetBurnFast` | failed ratio > 14.4 × 1% in **both** the 5 m and 1 h windows, for 1 m | critical |
| `AgentErrorBudgetBurnSlow` | failed ratio > 6 × 1% in both the 30 m and 6 h windows, for 5 m | warning |
| `PredictionApiDown` | `agent_dependency_up{dependency="prediction_api"} == 0` for 1 m | critical |
| `OllamaDown` | Ollama unreachable or model missing for 2 m | critical |
| `AgentDown` | Prometheus cannot scrape the agent for 1 m | critical |
| `AgentChatLatencyHigh` | p95 chat latency > 120 s for 5 m (CPU inference; agent timeout is 180 s) | warning |
| `IrisInputDrift` | max drift score > 1 (with ≥ 10 samples) for 2 m | warning |

Burn rate 14.4 means the whole 28-day budget would be gone in about 2 days. Two windows: the long one
proves the problem is big, the short one proves it is still happening (so the alert also resolves fast).
The rules are unit-tested with `promtool test rules` in CI. Alerts are shown in Prometheus (**Alerts**
page) and in the Grafana **Firing alerts** panel; no Alertmanager/e-mail is configured in this local cluster.

## 4. Deploy (minikube)

The stack needs about 600 MiB more memory. Check `minikube config get memory`; 6 GB or more is comfortable.

```bash
# 1. Rebuild the agent image (it now contains tracing and /metrics) and load it into minikube
docker build -f Dockerfile.agent -t iris-agent:local .
minikube image load iris-agent:local

# 2. Observability stack, then the agent (its ConfigMap now points to MLflow)
kubectl apply -k monitoring/
kubectl apply -k agent-k8s/
kubectl -n ai-agent rollout restart deployment/iris-agent
kubectl -n monitoring get pods          # mlflow, prometheus, grafana: Running 1/1

# Optional: Argo CD keeps monitoring/ in sync with main
kubectl apply -f gitops/monitoring-application.yaml

# Optional: an admin password for editing in Grafana (viewing needs no login)
kubectl -n monitoring create secret generic grafana-admin --from-literal=password='<choose one>'
```

Open each UI (keep each terminal open on Windows/docker driver):

```bash
minikube service iris-agent -n ai-agent --url
minikube service mlflow     -n monitoring --url
minikube service prometheus -n monitoring --url
minikube service grafana    -n monitoring --url
```

## 5. Demo runbook: request → trace → failure → diagnosis

1. **Send traffic**: `bash scripts/observability_traffic.sh <agent-url> 3`. Each line prints its `request_id`.
2. **Inspect one trace**: MLflow → iris-agent → Traces → search `tags.request_id = '<id>'`. Show the
   span tree, the tokens on `ollama.chat` and the HTTP 200 on `iris_api.predict`.
3. **Grafana**: golden signals, tokens, drift are filled; SLI ≈ 100%, dependencies UP.
4. **Simulate a failure**: `bash scripts/simulate_fault.sh start` (iris-api scaled to 0; Argo CD auto-sync paused).
   Send traffic again: `bash scripts/observability_traffic.sh <agent-url> 5`.
5. **Diagnose in Grafana** (1–2 minutes later):
   * *Chat turns by outcome* and *Failed-turn ratio*: `failed` jumps over the red SLO line → the SLO is burning.
   * *Errors by code*: `prediction_service_unavailable` → the problem is the call to the model, not the LLM.
   * *Dependencies*: `prediction_api DOWN`, `ollama UP`; */predict requests by result* has no 200s.
   * *Firing alerts*: `PredictionApiDown`, `AgentErrorBudgetBurnFast`.
   * Confirm with a trace: search `tags.outcome = 'failed'` → `iris_api.predict` span is red with the
     error; then `kubectl -n mlops get pods` shows no iris-api pod.
6. **Fix**: `bash scripts/simulate_fault.sh stop`, send normal traffic, watch the ratio fall and alerts resolve.
7. *(Drift)* `bash scripts/observability_traffic.sh <agent-url> 5 --drift` sends very large flowers:
   the *Feature drift score* crosses 1 and `IrisInputDrift` fires after 2 minutes.

## 6. Design choices and trade-offs

* **MLflow for traces** (not Jaeger/Tempo): the team already uses MLflow for training runs, and MLflow
  understands LLM span types (AGENT, CHAT_MODEL, RETRIEVER, TOOL), inputs/outputs and token counts.
* **Lightweight client**: `mlflow-tracing` keeps the agent image small (the agent uses ~85 MiB of its 256 MiB limit).
* **Tracing never breaks a request**: every tracing call is guarded; a dead MLflow only loses traces.
* **Pull metrics (Prometheus) + push traces (MLflow)**: metrics answer "is something wrong and where?",
  a trace answers "what exactly happened to this request?".
* **Dependency checks in a background thread**, not on every scrape, so `/metrics` stays fast even if Ollama hangs.
* **MLflow data on `emptyDir`**: traces are lost when the pod restarts. minikube's hostPath PVCs ignore `fsGroup`,
  so a non-root MLflow could not write to them; production would use a PVC or PostgreSQL + object storage.
* **MLflow background jobs off** (`MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`): on the first deploy MLflow was
  OOMKilled at 768Mi because the server starts 9 extra job-worker processes (~2 GB). Tracing does not need them;
  with them off the server uses ~490 MiB.
* **Ratios use `or vector(0)`**: before the first failure there is no `outcome="failed"` series, so the SLI
  showed "No data" on the real cluster instead of 100%.
* **Prometheus data on `emptyDir`, 7 days**: enough for a local demo; production would use a PVC and Alertmanager.
* **Dashboard from Git** (`allowUiUpdates: false`): the dashboard is reviewed in pull requests like code (GitOps).
