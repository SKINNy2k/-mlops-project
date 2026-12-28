# Runbook: Iris API on minikube

On-call guide for the `iris-api` service. Namespace `mlops`, Deployment/Service `iris-api`, label `app.kubernetes.io/name=iris-api`.

## Service at a glance

| | |
|---|---|
| Endpoints | `GET /health`, `POST /predict`, `GET /docs` |
| Replicas | 2 (PodDisruptionBudget keeps at least 1) |
| Image | `ghcr.io/skinny2k/mlops-project:<commit-sha>`, set in `k8s/deployment.yaml` by CI |
| SLO | 99.5 % of `/predict` requests succeed; p95 latency < 200 ms |
| Probes | startup, readiness and liveness all on `/health` |
| Owners | Student 1 model and gate · Student 2 API · Student 3 image and CI · Student 4 deployment |

## First five commands

```bash
kubectl -n mlops get deploy,pods,svc,endpoints -o wide
```

```bash
kubectl -n mlops describe deployment iris-api
```

```bash
kubectl -n mlops get events --sort-by=.lastTimestamp | tail -20
```

```bash
kubectl -n mlops logs deploy/iris-api --tail=100
```

```bash
kubectl -n mlops logs <pod> --previous
```

(`--previous` shows the log of the container that crashed before the current one.)

## Incidents

### 1. Pods in `ImagePullBackOff` / `ErrImagePull`
**Cause:** the tag in `k8s/deployment.yaml` does not exist on GHCR, the package became private, or there is no network.
**Check:** `kubectl -n mlops describe pod <pod>` (bottom, Events); the CI run summary lists the tags it pushed.
**Fix:** point the Deployment to a tag that exists (revert the commit) and apply. If the package is private, create the `ghcr-pull` secret (`k8s/secret.example.yaml`) and uncomment `imagePullSecrets`. The old pods keep serving meanwhile, because `maxUnavailable: 0`.

### 2. Pods in `CrashLoopBackOff`
**Cause:** the app fails at start, usually `RuntimeError: Could not load model` (missing model, `promotion_result.json` not `APPROVED`) or a scikit-learn version mismatch.
**Check:** `kubectl -n mlops logs <pod> --previous`.
**Fix:** roll back (see "Rollback"), then fix the model/promotion in a PR. Never edit files inside a running pod: the filesystem is read-only on purpose.

### 3. Pods `Running` but not `Ready`, Service returns errors or times out
**Check:** `kubectl -n mlops get endpoints iris-api` (empty = no Ready pod) and `kubectl -n mlops describe pod <pod>` for probe failures.
**Fix:** if `/health` is slow, look at CPU throttling (`kubectl -n mlops top pods`) and raise the CPU limit; if one pod is broken, delete it, the Deployment replaces it.

### 4. `OOMKilled` (Last State in `describe pod`)
**Cause:** memory above the 256Mi limit (normal use ~90 MiB).
**Fix:** check for a bigger model or a leak in a recent commit; roll back; raise `limits.memory` in Git only if the new usage is expected.

### 5. Latency above the SLO
**Check:** `bash scripts/reliability_test.sh <url>`, `kubectl -n mlops top pods`.
**Fix:** add replicas in `k8s/deployment.yaml` (commit + apply), or raise the CPU limit. One pod handled ~237 req/s at 0.5 CPU in testing.

### 6. Service unreachable from the laptop
**Cause (Windows/macOS):** the docker driver does not expose the node IP.
**Fix:** run `minikube service iris-api -n mlops --url` in a separate terminal and use its URL. Check that minikube is running: `minikube status`.

### 7. `gitops` CI job fails to push
**Cause:** branch protection on `main`, or a race with another push.
**Fix:** re-run the job; if protected, allow `github-actions[bot]` to push or update the tag with a small PR.

## Routine operations

**Deploy a new version** (normal path): merge a PR to `main` → CI pushes the image and commits the new tag → `git pull` and `kubectl apply -k k8s/` (or Argo CD syncs). Watch it:

```bash
kubectl -n mlops rollout status deployment/iris-api
```

**Rollback** — the GitOps way (preferred, Git stays the truth): revert the `deploy: iris-api image <sha>` commit, push, apply.

```bash
git revert <deploy-commit-sha>
```

Emergency rollback (fast, then make Git match afterwards, otherwise Argo CD will undo it):

```bash
kubectl -n mlops rollout undo deployment/iris-api
```

```bash
kubectl -n mlops rollout history deployment/iris-api
```

**Restart all pods** (e.g. after a ConfigMap change), with no downtime:

```bash
kubectl -n mlops rollout restart deployment/iris-api
```

**Change the log level:** set `UVICORN_LOG_LEVEL` in `k8s/configmap.yaml`, commit, apply, restart.

**Verify after any change:**

```bash
bash scripts/reliability_test.sh <url>
```

## Observability (Role 4, Part 2)

Dashboard, traces, SLO, alerts and the failure demo: see [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md).

| Alert | First checks |
|---|---|
| `PredictionApiDown` | `kubectl -n mlops get pods,endpoints iris-api`; Argo CD app `iris-api` synced? |
| `OllamaDown` | `kubectl -n llm-infra get pods`; `kubectl -n llm-infra logs deploy/ollama` (model pulled?) |
| `AgentErrorBudgetBurnFast` | Grafana *Errors by code* → which dependency; MLflow traces with `tags.outcome = 'failed'` |
| `AgentChatLatencyHigh` | Grafana *LLM call latency* and *Tokens per chat turn*; Ollama CPU limits |
| `IrisInputDrift` | Grafana *Feature drift score*: which feature; compare with training data; retrain if real |
