# AI agent (Project 2, Role 2)

The agent is a natural-language assistant for the team's Iris classifier. It runs
as its own FastAPI service, talks to Role 1's Ollama server, and calls the
existing `POST /predict` endpoint as a real tool when a user asks for a
prediction.

> **Scope note.** The Role 2 brief describes a *customer churn* assistant. This
> repository's prediction API is the **Iris classifier** (`app_s2`), and the
> brief says to treat Role 1's API schema as the source of truth. So the agent's
> tool takes the four Iris measurements and returns the API's real
> `prediction` and `class_name`. The API has no customer ID, probability or
> risk score, so the agent never reports one.

## Contents

1. [Architecture](#1-architecture)
2. [Request flow](#2-request-flow)
3. [Ollama integration](#3-ollama-integration)
4. [Configuration](#4-configuration)
5. [Tool calling](#5-tool-calling)
6. [Extracting measurements from text](#6-extracting-measurements-from-text)
7. [Connection to `/predict`](#7-connection-to-predict)
8. [Agent HTTP API](#8-agent-http-api)
9. [Running the agent](#9-running-the-agent)
10. [Testing](#10-testing)
11. [Demonstration](#11-demonstration)
12. [Troubleshooting](#12-troubleshooting)
13. [Limitations](#13-limitations)
14. [Hand-offs to Roles 3 and 4](#14-hand-offs-to-roles-3-and-4)

## 1. Architecture

```mermaid
flowchart LR
    U((User · curl · demo script)) -->|POST /agent/chat| API

    subgraph AG["namespace ai-agent · Role 2 (new)"]
        API["FastAPI app<br/>agent/main.py · agent/api/routes.py"] --> ORCH["IrisAgent<br/>agent/orchestrator.py"]
        ORCH --> STORE[("Conversation store<br/>in memory")]
        ORCH --> STRAT{"Tool-calling strategy<br/>native · JSON fallback"}
        ORCH --> TOOL["predict_iris_species<br/>agent/tools.py"]
        TOOL --> EXT["Measurement grounding<br/>agent/extractor.py"]
        TOOL --> VAL["IrisFeatures validation<br/>app_s2/schemas.py"]
        TOOL --> PC["PredictionClient<br/>agent/services/prediction_client.py"]
    end

    subgraph LLM["namespace llm-infra · Role 1 (unchanged)"]
        OL["Ollama<br/>qwen3:1.7b"]
    end

    subgraph ML["namespace mlops · Project 1 (unchanged)"]
        IRIS["iris-api (app_s2)<br/>POST /predict"] --> MODEL[("iris_model.joblib")]
    end

    STRAT -->|"POST /api/chat"| OL
    PC -->|"POST /predict + X-Request-ID"| IRIS
```

| Module | Responsibility |
|---|---|
| `agent/config.py` | Reads and validates environment variables. No default URLs. |
| `agent/llm.py` | Ollama HTTP client: `/api/tags`, `/api/show`, `/api/chat`, timeouts, error mapping. |
| `agent/tool_calling.py` | Native Ollama tool calling, or the JSON structured-output fallback. |
| `agent/prompts.py` | System prompt and fixed reply templates. |
| `agent/guards.py` | Removes sentences that claim which measurement caused a prediction. |
| `agent/tools.py` | The `predict_iris_species` tool and the tool registry. |
| `agent/extractor.py` | Finds measurements in the user's text and checks the LLM's arguments against them. |
| `agent/domain.py` | Feature list taken from `app_s2.schemas`, labels, training ranges. |
| `agent/services/prediction_client.py` | HTTP client for `POST /predict` and `GET /health`. |
| `agent/orchestrator.py` | The agent loop (LLM decides, tool runs, result is explained). |
| `agent/conversation.py` | Bounded in-memory history for follow-up questions. |
| `agent/main.py`, `agent/api/routes.py` | FastAPI app factory and routes. |

The agent reuses Role 1's API. It never loads, retrains or copies the model.
Only `app_s2/schemas.py` (Pydantic models) is imported, so the tool and the API
always share one contract.

## 2. Request flow

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Agent as AI Agent (FastAPI + orchestrator)
    participant Ollama as Ollama (qwen3:1.7b)
    participant Tool as Prediction tool
    participant API as Role 1 Prediction API (/predict)

    User->>Agent: POST /agent/chat {"message": "sepal length 5.1 ... petal width 0.2"}
    Agent->>Ollama: POST /api/chat (system prompt, history, message, tools)
    Ollama-->>Agent: tool_calls: predict_iris_species({...})
    Agent->>Tool: run(arguments, the user's own messages)
    Tool->>Tool: ground values in the user's text, validate with IrisFeatures
    alt measurements missing or invalid
        Tool-->>Agent: needs_input / invalid_input (no API call)
        Agent-->>User: asks for the missing values
    else measurements valid
        Tool->>API: POST /predict {"sepal_length": 5.1, ...}
        alt API answers 200 with a valid body
            API-->>Tool: {"prediction": 0, "class_name": "setosa"}
            Tool-->>Agent: success + limitations
            Agent->>Ollama: POST /api/chat (+ tool result message)
            Ollama-->>Agent: explanation
            Agent->>Agent: check the explanation matches the real prediction
            Agent-->>User: explanation + structured prediction
        else unavailable, timeout, 4xx, 5xx or invalid body
            API--xTool: failure
            Tool-->>Agent: service_error
            Agent-->>User: "No prediction was made" (fixed text, no prediction)
        end
    end
```

For a general question ("What is a sepal?") the LLM answers directly in step 3
and no tool runs.

## 3. Ollama integration

The agent connects to the Ollama Deployment that Role 1 runs in `llm-infra`
(`docs/LLM_INFRA.md`). It does not start a second Ollama and never pulls models.

| Endpoint | Used for |
|---|---|
| `POST /api/show` | Once at the first chat: reads the model's `capabilities` (`tools`, `thinking`). |
| `POST /api/chat` | Every LLM step, non-streaming, `temperature 0`, `num_ctx 4096`. |
| `GET /api/tags` | `GET /health/dependencies` checks that the configured model is installed. |

Qwen3 "thinks" by default, which is slow and can use up the token budget (Role 1
found the same in `scripts/ollama_client.py`). The agent sends `think: false`
for models that support thinking, unless `OLLAMA_THINK=true`.

**Changing the model.** Set `OLLAMA_MODEL` to any model installed on the Ollama
server, for example `llama3.2:3b`, then restart the agent. In Kubernetes, edit
`agent-k8s/configmap.yaml` and run
`kubectl -n ai-agent rollout restart deployment/iris-agent`. The model must
already be seeded on the server (see `docs/LLM_INFRA.md`).

## 4. Configuration

All settings come from environment variables (`agent/config.py`). The agent
refuses to start if a required variable is missing or invalid, and the error
names the variable without echoing its value. `agent/.env.example` lists them all.

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `OLLAMA_BASE_URL` | yes | – | Ollama base URL, no path. |
| `OLLAMA_MODEL` | yes | – | Model tag, e.g. `qwen3:1.7b`. |
| `PREDICTION_API_URL` | yes | – | iris-api base URL, **without** `/predict`. |
| `AGENT_TIMEOUT` | no | `120` | Seconds to wait for one Ollama reply. |
| `PREDICTION_TIMEOUT` | no | `10` | Seconds to wait for `/predict`. |
| `AGENT_CONNECT_TIMEOUT` | no | `5` | Seconds to open a connection to either service. |
| `AGENT_TOOL_MODE` | no | `auto` | `auto`, `native` or `json` (see §5). |
| `AGENT_MAX_TOOL_ROUNDS` | no | `3` | LLM ↔ tool round trips per message. |
| `OLLAMA_TEMPERATURE` | no | `0` | Sampling temperature. |
| `OLLAMA_NUM_CTX` | no | `4096` | Context length (matches `OLLAMA_CONTEXT_LENGTH` in `llm-infra`). |
| `OLLAMA_NUM_PREDICT` | no | `512` | Maximum tokens per reply. |
| `OLLAMA_THINK` | no | `false` | Thinking mode for models that support it. |
| `AGENT_MAX_HISTORY_TURNS` | no | `10` | Turns kept per conversation. |
| `AGENT_MAX_CONVERSATIONS` | no | `500` | Conversations kept in memory. |
| `AGENT_CONVERSATION_TTL` | no | `3600` | Seconds before an idle conversation is forgotten. |
| `AGENT_MAX_MESSAGE_CHARS` | no | `2000` | Longest accepted user message. |
| `AGENT_LOG_LEVEL` | no | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`. |

**Which URL to use where.** `localhost` always means "this machine or this
container", so the right value depends on where the agent runs.

| Agent runs… | `OLLAMA_BASE_URL` | `PREDICTION_API_URL` |
|---|---|---|
| On your laptop (`uvicorn`) | `http://127.0.0.1:11434` (local Ollama) or `http://127.0.0.1:11435` (port-forward) | `http://127.0.0.1:8000` |
| In Docker Compose | `http://host.docker.internal:11434` | `http://iris-api:8000` (service name) |
| In Kubernetes | `http://ollama.llm-infra.svc.cluster.local:11434` | `http://iris-api.mlops.svc.cluster.local` (port 80) |

## 5. Tool calling

The tool is a real function the LLM can choose to call. The orchestrator only
runs what the LLM asked for.

**Tool specification** (`GET /agent/tools` returns it). The `parameters` schema is
generated from `IrisFeatures.model_json_schema()`, so it has the same fields,
`required` list, `exclusiveMinimum: 0` and `additionalProperties: false` as the API:

```json
{
  "type": "function",
  "function": {
    "name": "predict_iris_species",
    "description": "Predict the species (setosa, versicolor or virginica) of ONE specific iris flower ...",
    "parameters": {
      "type": "object",
      "properties": {
        "sepal_length": {"type": "number", "exclusiveMinimum": 0, "description": "Sepal length ... in centimetres ..."},
        "sepal_width":  {"type": "number", "exclusiveMinimum": 0, "description": "..."},
        "petal_length": {"type": "number", "exclusiveMinimum": 0, "description": "..."},
        "petal_width":  {"type": "number", "exclusiveMinimum": 0, "description": "..."}
      },
      "required": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
      "additionalProperties": false
    }
  }
}
```

**Two ways to call tools** (`agent/tool_calling.py`):

- **Native** (default when `/api/show` lists `tools`, which is the case for
  `qwen3:1.7b`). The specification goes in the `tools` field of `/api/chat`. The
  model answers with `message.tool_calls`. The result goes back as a
  `{"role": "tool", "tool_name": ..., "content": ...}` message.
- **JSON fallback** (for models without tool support). Ollama's `format` option
  forces a decision object: `{"action": "respond", "response": ...}` or
  `{"action": "call_tool", "tool_name": ..., "arguments": {...}}`. An invalid reply
  is retried once. In `auto` mode, if Ollama answers "does not support tools",
  the agent switches to this mode by itself.

**What happens to each call** (`tool_calls[].status` in the response):

| Status | Meaning | `/predict` requested | Next step |
|---|---|---|---|
| `success` | Real prediction returned and validated. | yes | LLM explains the result. |
| `needs_input` | Some measurements are missing or not in the user's text. | no | Fixed question to the user. |
| `invalid_input` | A value fails Role 1's validation (e.g. `0`, negative). | no | Fixed message to the user. |
| `service_error` | `/predict` failed (any reason). | yes | Fixed "no prediction" message. |
| `unsupported_tool` | LLM asked for a tool that does not exist. | no | Error goes back to the LLM. |
| `invalid_arguments` | Arguments were not a JSON object. | no | Error goes back to the LLM. |

**Keeping explanations honest.** After a successful call, the LLM's
explanation is kept only if it names the species the API returned and contains
no percentage (the API returns no probability). Otherwise the agent uses a fixed
explanation built from the real response. If Ollama fails after the prediction,
the same fixed explanation is returned with the prediction.

Whenever a real prediction is being discussed, in that turn or in a follow-up,
`agent/guards.py` also removes any sentence that names a measurement as the
reason for the model's decision, and adds a short note that the API gives no
explanation. In the live demo on 2026-12-27, `qwen3:1.7b` answered a "why"
follow-up with "In this case, the petal width was very small, which helped the
model distinguish setosa". That sentence is the kind this guard removes.
General questions with no prediction in the conversation are not changed.

## 6. Extracting measurements from text

The LLM reads the message and fills in the tool arguments. Before anything is
sent to `/predict`, `agent/extractor.py` checks each value against the user's own
messages in the conversation (never against assistant text or tool results):

1. **Labelled values** like "petal width 0.2 cm", `sepal_length=5.1`,
   `"sepalLength": 5.1` or "petal length of about 1.4" are authoritative. They
   correct a swapped LLM value and fill a field the LLM left out. A later message
   overrides an earlier one ("actually the petal width is 0.3").
2. **Other values** are accepted only if the same number appears in the user's
   text and has not been used for another field. Four unnamed numbers are taken
   in the model's input order (sepal length, sepal width, petal length, petal width),
   which is how the system prompt tells the LLM to map them.
3. **Millimetres** ("51 mm") are converted to centimetres.
4. **Anything else is treated as missing.** If a small model invents "typical"
   values, they are dropped and the agent asks for the measurements. It never
   guesses.

The remaining values are then validated with Role 1's `IrisFeatures` model
(finite numbers greater than 0, no extra fields), exactly as the API does.
Values outside the range of the Iris training data (for example a 9.5 cm sepal)
are allowed, but the result gets a limitation note.

## 7. Connection to `/predict`

`PredictionClient` sends exactly what the API expects and validates what comes back.

```http
POST {PREDICTION_API_URL}/predict
Content-Type: application/json
X-Request-ID: 3f2b9c0e...

{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
```

```json
{"prediction": 0, "class_name": "setosa"}
```

The response is validated with Role 1's `PredictionResponse` in strict mode (an
integer class and a non-empty name). An answer that fails validation is not
reported.

| `/predict` result | Error code | User sees |
|---|---|---|
| Connection refused, DNS failure, connect timeout | `prediction_service_unavailable` | "The prediction service is unavailable right now … No prediction was made." |
| Read timeout | `prediction_service_timeout` | "… did not answer in time … No prediction was made." |
| HTTP 400 / 422 | `prediction_request_rejected` | Field-level reasons, for example `petal_length: Input should be greater than 0`. |
| HTTP 404 | `prediction_endpoint_not_found` | "The prediction endpoint could not be found …" |
| HTTP 5xx or other | `prediction_service_error` | "The prediction service returned an error …" |
| Malformed JSON or wrong schema | `prediction_invalid_response` | "… a response I could not validate, so I will not report it." |

Full details (status codes, upstream bodies) go to the logs only.

## 8. Agent HTTP API

### `POST /agent/chat`

Request (`conversation_id` is optional; send it back for follow-up questions):

```json
{"message": "Can you predict which species this iris is? Sepal length 5.1 cm, sepal width 3.5 cm, petal length 1.4 cm and petal width 0.2 cm."}
```

Response:

```json
{
  "conversation_id": "4d31d57e488f4c0db1dbef26d1606d23",
  "response": "The model predicts Iris setosa (class 0). ...",
  "tool_called": true,
  "tool_name": "predict_iris_species",
  "tool_calls": [{
    "name": "predict_iris_species",
    "arguments": {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
    "status": "success",
    "api_called": true,
    "validated_input": {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
    "error_code": null
  }],
  "prediction": {
    "prediction": 0,
    "class_name": "setosa",
    "input": {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
    "limitations": [
      "This is a model prediction from a logistic-regression classifier trained on the Iris dataset, not a guaranteed botanical identification.",
      "The prediction API returns only the class label: no probability, confidence score or feature importance."
    ]
  },
  "missing_fields": [],
  "error": null,
  "tool_mode": "native",
  "llm_model": "qwen3:1.7b"
}
```

`prediction` comes straight from `/predict`. The `response` text is written by the
LLM, so its wording varies.

| HTTP status | When |
|---|---|
| 200 | Every answer the agent handled, including missing values, invalid values and `/predict` failures (see `error`). |
| 422 | Invalid request: blank message, unknown field, bad `conversation_id`, message too long. |
| 502 | `llm_invalid_response`: Ollama's reply could not be used. |
| 503 | `llm_unavailable` or `llm_model_not_found`. |
| 504 | `llm_timeout`. |
| 500 | `internal_error`: unexpected bug (generic message; details in logs). |

### Other endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness and readiness. Does not call Ollama or `/predict`, so the agent stays up and can explain an outage. |
| `GET /health/dependencies` | Checks Ollama (and that the model is installed) and `/predict`'s `/health`. 200 if both are ok, 503 otherwise. No URLs in the output. |
| `GET /agent/tools` | The tool specification sent to Ollama. |
| `GET /docs` | Interactive OpenAPI page. |

## 9. Running the agent

### Locally (no containers)

```bash
pip install -r requirements.txt            # already contains fastapi, uvicorn and httpx
uvicorn app_s2.main:app --port 8000        # terminal 1: the existing Iris API
kubectl -n llm-infra port-forward svc/ollama 11435:11434   # terminal 2 (or use a local Ollama on 11434)

# terminal 3: the agent
export OLLAMA_BASE_URL=http://127.0.0.1:11435
export OLLAMA_MODEL=qwen3:1.7b
export PREDICTION_API_URL=http://127.0.0.1:8000
uvicorn agent.main:create_app --factory --port 8001
```

On Windows PowerShell, use `$env:OLLAMA_BASE_URL="http://127.0.0.1:11435"` and so on.

```bash
curl -s -X POST http://127.0.0.1:8001/agent/chat -H 'Content-Type: application/json' \
  -d '{"message": "Which species has sepal length 6.5, sepal width 3.0, petal length 5.5 and petal width 2.0?"}'
```

### Docker Compose (iris-api + agent; Ollama stays external)

```bash
OLLAMA_BASE_URL=http://host.docker.internal:11434 docker compose -f docker-compose.agent.yml up --build
```

The agent is on `http://localhost:8001`, the Iris API on `http://localhost:8000`.
On Linux, a host Ollama must listen on all interfaces (`OLLAMA_HOST=0.0.0.0`) to be
reachable from containers.

`Dockerfile.agent` uses `Dockerfile.agent.dockerignore` for its build context,
so the shared `.dockerignore` of the Iris image is unchanged. This needs BuildKit,
which is the default builder in current Docker and Docker Desktop.

### Kubernetes (minikube)

The Ollama Deployment (`llm-infra`) and the iris-api (`k8s/`) must already be running.

```bash
docker build -f Dockerfile.agent -t iris-agent:local .
minikube image load iris-agent:local
kubectl apply -k agent-k8s/
kubectl -n ai-agent rollout status deployment/iris-agent
```

Verify the connection from the agent pod (the check `docs/LLM_INFRA.md` asks for):

```bash
kubectl -n ai-agent exec deploy/iris-agent -- python -c 'import os,urllib.request; print(urllib.request.urlopen(os.environ["OLLAMA_BASE_URL"]+"/api/tags",timeout=10).read().decode())'
kubectl -n ai-agent exec deploy/iris-agent -- python -c 'import urllib.request; print(urllib.request.urlopen("http://127.0.0.1:8001/health/dependencies",timeout=30).read().decode())'
```

Reach the agent from the laptop:

```bash
minikube service iris-agent -n ai-agent --url      # NodePort 30081
# or
kubectl -n ai-agent port-forward svc/iris-agent 8001:80
```

`gitops/agent-application.yaml` lets Argo CD sync `agent-k8s/` from `main`, the same
way Role 1's Ollama is managed. Apply it only after this branch is merged.

## 10. Testing

```bash
python -m pytest -v tests_agent            # 180 pass with no external services; 8 live tests skip
python -m pytest -q tests tests_s2 tests_agent   # whole repository
```

| Suite | What it covers |
|---|---|
| `tests_agent/unit/test_config.py` | Required variables, defaults, invalid values. |
| `tests_agent/unit/test_llm_client.py` | Ollama payload, tool-call parsing, timeouts, HTTP errors, malformed JSON. |
| `tests_agent/unit/test_prediction_client.py` | Request body, `X-Request-ID`, 400/404/422/500, timeouts, invalid responses. |
| `tests_agent/unit/test_extractor.py` | Extracting measurements, grounding, invented and swapped values, units. |
| `tests_agent/unit/test_tools.py` | Schema derived from Role 1, tool outcomes, limitations, training ranges. |
| `tests_agent/unit/test_tool_calling.py` | Native vs JSON choice, `think`, JSON parsing and retry. |
| `tests_agent/unit/test_orchestrator.py` | Scenarios A–E, unsupported tools, round limit, explanation checks, LLM failures. |
| `tests_agent/unit/test_agent_api.py` | HTTP status codes, validation, health endpoints, no internal details in errors. |
| `tests_agent/unit/test_conversation.py` | History, TTL, eviction. |
| `tests_agent/unit/test_guards.py` | Invented "why" sentences are removed, ordinary ones kept (includes the real demo answer). |
| `tests_agent/integration/test_agent_with_real_iris_api.py` | Agent + **Role 1's real API and model** in-process; contract test against its OpenAPI schema. |
| `tests_agent/integration/test_live_services.py` | Real Ollama + real `/predict`. Skipped unless `AGENT_LIVE_TESTS=1`. |

Ollama and the prediction API are replaced in unit tests by `httpx.MockTransport`
fakes that speak the real wire formats (`tests_agent/fakes.py`).

Live tests, with the two port-forwards open:

```bash
kubectl -n llm-infra port-forward svc/ollama 11435:11434
kubectl -n mlops port-forward svc/iris-api 8000:80

AGENT_LIVE_TESTS=1 OLLAMA_BASE_URL=http://127.0.0.1:11435 OLLAMA_MODEL=qwen3:1.7b \
PREDICTION_API_URL=http://127.0.0.1:8000 python -m pytest -v -m live tests_agent/integration
```

## 11. Demonstration

`scripts/agent_demo.py` runs the brief's scenarios and prints, for each one, the
user message, the LLM's tool decision and arguments, whether `/predict` was
requested, the real API response and the assistant's answer.

```bash
# In-process agent, using the same environment variables as above
python -m scripts.agent_demo --json-out demo_transcript.json

# Or against the deployed agent
python -m scripts.agent_demo --agent-url http://127.0.0.1:8001
```

| Scenario | Message | Expected |
|---|---|---|
| 1. Successful prediction | "Can you predict which species this iris is? Sepal length 5.1 cm, …" | Tool called, `/predict` returns `0 / setosa`, explained. |
| Follow-up | "Why did the model classify it that way?" | Uses the earlier result, no new call, no invented feature importance. |
| 2. General question | "What is the difference between a sepal and a petal?" | Answered directly, no tool call. |
| 3. Missing information | "Predict which species this flower is." | Asks for the four measurements, `/predict` not requested. |
| 4. API failure | "Classify this flower: sepal length 6.5, …" | "The prediction service is unavailable … No prediction was made." |

In-process mode simulates the outage with an unreachable URL (`--outage-url`).
Against Kubernetes, stop the API, run the scenario, then restore it:

```bash
kubectl -n mlops scale deployment/iris-api --replicas=0
python -m scripts.agent_demo --agent-url http://127.0.0.1:8001 --scenarios outage
kubectl -n mlops scale deployment/iris-api --replicas=2
```

The agent's logs show each real call, for example:

```text
INFO agent.llm request_id=882f... ollama_chat model=qwen3:1.7b tools=1 tool_calls=1 duration_ms=...
INFO agent.services.prediction_client request_id=882f... prediction_api_call path=/predict status=200 duration_ms=6
INFO agent.orchestrator request_id=882f... chat_turn ... tool_calls=['predict_iris_species'] api_called=True prediction=setosa
```

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ConfigurationError: Missing required environment variables` at start | Variables not set | Set `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `PREDICTION_API_URL`. |
| 503 `llm_unavailable` | Ollama unreachable, or `localhost` used inside a container or pod | Use the URL table in §4. Test with `curl $OLLAMA_BASE_URL/api/tags`. Check the port-forward. |
| 503 `llm_model_not_found` | Model not installed on that Ollama | `kubectl -n llm-infra exec deploy/ollama -- /bin/ollama list`. Seed it as in `docs/LLM_INFRA.md`. |
| 504 `llm_timeout` | First request loads the model, or CPU inference is slow | Retry, or raise `AGENT_TIMEOUT` (the Kubernetes ConfigMap uses 180). |
| 502 `llm_invalid_response` | The model produced an unusable reply | Retry. Try `AGENT_TOOL_MODE=json` or another installed model. |
| The tool is never called for a clear request | The small model chose not to call it | Check the log line `ollama_chat ... tool_calls=0`. Include all four values. Try `AGENT_TOOL_MODE=json` or `llama3.2:3b`. |
| `prediction_service_unavailable` | iris-api down or wrong URL | `kubectl -n mlops get pods`. In the cluster the Service port is 80, locally it is 8000. |
| `prediction_endpoint_not_found` | URL contains `/predict` or a wrong path | `PREDICTION_API_URL` is the base URL only. |
| `prediction_request_rejected` | The API's schema changed | Run `tests_agent/integration/test_agent_with_real_iris_api.py` (contract test). |
| Follow-up "forgets" the last prediction | `conversation_id` not sent, expired, or more than one replica | Send the id back. Keep `replicas: 1`. |
| `docker build -f Dockerfile.agent` says `agent/` not found | Legacy builder ignores `Dockerfile.agent.dockerignore` | Use BuildKit (`DOCKER_BUILDKIT=1`), the default in current Docker. |
| Compose agent cannot reach a host Ollama on Linux | Ollama listens on 127.0.0.1 only | Start Ollama with `OLLAMA_HOST=0.0.0.0`. |

## 13. Limitations

- **Iris, not churn.** The deployed model classifies Iris flowers. There is no
  customer ID, probability or risk score, so the agent reports none.
- **No probabilities or explanations from the model.** `/predict` returns only the
  class label. "Why" questions get general dataset facts, clearly labelled.
- **Small model.** `qwen3:1.7b` can still fail to call the tool or phrase answers
  poorly. Grounding and the explanation checks stop invented values, contradicting
  explanations and invented reasons, but they cannot force a call. The live tests measure this.
- **Grounding limits.** Numbers written as words ("five point one") are not
  recognised. In a long conversation, numbers the user gave for an earlier flower
  can be reused.
- **In-memory history.** Conversations are lost on restart and need one replica.
- **No authentication** on `/agent/chat`, the same as the iris-api. Do not expose
  the NodePort publicly.

## 14. Hand-offs to Roles 3 and 4

**Role 3 (CI, evaluation, security).** `.github/workflows/ci.yml` was not changed.
Suggested additions:

- In the `test` job: `python -m pytest -v tests tests_s2 tests_agent`. Every package
  the agent tests need is already in `requirements.txt`.
- In `dependency-scan`: `pip-audit -r requirements-agent.txt --strict --desc`
  (reported no known vulnerabilities on 2026-12-26).
- A build job for `Dockerfile.agent` (BuildKit), with the same non-root check and
  Trivy gate as the Iris image, publishing for example `ghcr.io/skinny2k/mlops-agent:<sha>`.
- For evaluation, the live tests and `scripts/agent_demo.py --json-out` give
  repeatable transcripts.

**Role 4 (tracing, dashboards).** Each request has a `request_id` (the incoming
`X-Request-ID`, or a new one). It appears in every agent log line and is forwarded
to `/predict`. Useful log events: `ollama_chat` (`duration_ms`, `eval_count`),
`prediction_api_call` (`status`, `duration_ms`), `tool_call` (`status`) and
`chat_turn` (`error`, `duration_ms`). `GET /health/dependencies` reports both
dependencies for a status panel.
