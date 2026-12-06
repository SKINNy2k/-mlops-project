# Deployment instructions (Student 4)

How to run the Iris API on **minikube** from the manifests in this repository.

## 1. Prerequisites

| Tool | Check | Install |
|---|---|---|
| Docker Desktop (or Docker Engine) | `docker version` | https://docs.docker.com/get-docker/ |
| minikube | `minikube version` | https://minikube.sigs.k8s.io/docs/start/ |
| kubectl | `kubectl version --client` | https://kubernetes.io/docs/tasks/tools/ |
| Git Bash (Windows only, to run the `.sh` scripts) | `bash --version` | comes with Git for Windows |

The image is public on GHCR, so no login or pull secret is needed.

## 2. Start minikube

```bash
minikube start --cpus=2 --memory=4096
```

```bash
minikube addons enable metrics-server
```

`metrics-server` is optional: it only powers `kubectl top pods` in the reliability test.

## 3. Deploy

```bash
git clone https://github.com/SKINNy2k/-mlops-project.git
```

```bash
cd ./-mlops-project
```

```bash
kubectl apply -k k8s/
```

```bash
kubectl -n mlops rollout status deployment/iris-api
```

```bash
kubectl -n mlops get deploy,pods,svc,pdb
```

Expected: `deployment.apps/iris-api 2/2`, two pods `Running` and `READY 1/1`, service `iris-api` of type `NodePort` with `80:30080/TCP`.

Linux users can do steps 3 and 4 in one go with `bash scripts/deploy_minikube.sh`.

## 4. Reach the service

**Linux:** the node port answers on the minikube IP.

```bash
curl http://$(minikube ip):30080/health
```

**Windows / macOS (docker driver):** the minikube node is not reachable from the host. Open a **second terminal** and keep it open:

```bash
minikube service iris-api -n mlops --url
```

It prints a URL such as `http://127.0.0.1:54321`. Use it in the first terminal:

```bash
curl http://127.0.0.1:54321/health
```

```bash
curl -X POST http://127.0.0.1:54321/predict -H "Content-Type: application/json" -d @scripts/sample_request.json
```

Expected: `{"prediction":0,"class_name":"setosa"}`. The Swagger UI is at `<URL>/docs`.

## 5. Test reliability

```bash
bash scripts/reliability_test.sh http://127.0.0.1:54321
```

(On Linux the URL argument can be left out.) The script checks:

1. smoke test: `/health`, a prediction, invalid input rejected with 422;
2. 300 predictions with zero errors and p95 latency under the SLO (200 ms);
3. **self-healing**: a pod is deleted while traffic flows; no request fails and the Deployment brings back 2/2 pods;
4. **zero-downtime rollout**: `kubectl rollout restart` while traffic flows; no request fails;
5. no container restarts or OOM kills.

It ends with `RELIABILITY: ALL CHECKS PASSED` (exit code 0) or the number of failed checks.

## 6. Which image runs, and how it gets there (GitOps)

The Deployment never uses `:latest`. It uses the short commit SHA that CI pushed:

```bash
kubectl -n mlops get deploy iris-api -o jsonpath='{.spec.template.spec.containers[0].image}'
```

Flow on every merge to `main`:

1. CI tests, scans, builds and pushes `ghcr.io/skinny2k/mlops-project:<sha>`.
2. The `gitops` job rewrites the `image:` line in `k8s/deployment.yaml` to `<sha>` and commits it (`deploy: iris-api image <sha> [skip ci]`).
3. The cluster is brought to what Git says, in one of two ways:
   - **push style (default):** `git pull` then `kubectl apply -k k8s/`;
   - **pull style (Argo CD, optional):** Argo CD polls the repo and applies `k8s/` by itself, and reverts manual edits.

Set up Argo CD once (optional):

```bash
kubectl create namespace argocd
```

```bash
kubectl apply -n argocd --server-side -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml
```

```bash
kubectl apply -f gitops/argocd-application.yaml
```

```bash
kubectl -n argocd get applications
```

`iris-api` should become `Synced` and `Healthy`. The Argo CD admin password:

```bash
kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath='{.data.password}' | base64 -d
```

UI: `kubectl -n argocd port-forward svc/argocd-server 8080:443`, then https://localhost:8080 (user `admin`).

> If `main` is protected so that only pull requests may change it, allow `github-actions[bot]` to push, or the `gitops` job's push will be refused.

## 7. Configuration

| What | Where | How to change |
|---|---|---|
| Log level, keep-alive timeout, app labels | `k8s/configmap.yaml` (`UVICORN_LOG_LEVEL`, `UVICORN_TIMEOUT_KEEP_ALIVE`, `APP_ENV`, `MODEL_NAME`, `MODEL_PATH`) | edit, commit, `kubectl apply -k k8s/`, then `kubectl -n mlops rollout restart deployment/iris-api` |
| Pod name / namespace | `POD_NAME`, `POD_NAMESPACE` from the Downward API | automatic |
| CPU / memory | `resources` in `k8s/deployment.yaml`: requests 100m / 128Mi, limits 500m / 256Mi | edit and apply |
| Replicas | `replicas: 2` in `k8s/deployment.yaml` | edit and apply (not `kubectl scale`, Git is the source of truth) |
| Registry credentials | not needed (public image). See `k8s/secret.example.yaml` if the package becomes private | `kubectl create secret docker-registry ...` |

Why those resource numbers: the container uses about **90 MiB** RAM, idle and under load. Requests of 128Mi/100m reserve that plus headroom; the 256Mi limit leaves room for a burst but kills a leak before it hurts the node. At a 0.5 CPU limit one pod served about **237 predictions/s** with p95 ≈ 89 ms in a load test.

## 8. Clean up

```bash
kubectl delete -k k8s/
```

```bash
minikube stop
```
