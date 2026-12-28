# Architecture

```mermaid
flowchart LR
    subgraph S1["Student 1 · ML pipeline"]
        D[(Iris dataset)] --> T[train.py<br/>StandardScaler + LogisticRegression]
        T --> ML[(MLflow<br/>mlflow.db + mlruns/)]
        T --> G{promotion_gate.py<br/>accuracy ≥ 0.90<br/>macro F1 ≥ 0.90}
        G -- APPROVED --> M[models/iris_model.joblib<br/>promotion_result.json]
    end

    subgraph S2["Student 2 · API"]
        A[FastAPI app_s2<br/>/health · /predict]
    end

    subgraph S3["Student 3 · CI on GitHub Actions"]
        PR[Pull request / push to main] --> TE[pytest] & PA[pip-audit] & KV[k8s-validate]
        TE & PA & KV --> B[docker build<br/>gate: refuses non-APPROVED model]
        B --> SM[non-root check · smoke test<br/>Trivy scan]
        SM -- main only --> P[(GHCR<br/>mlops-project:SHA)]
    end

    subgraph S4["Student 4 · GitOps + minikube"]
        P --> GO[gitops job<br/>writes SHA into k8s/deployment.yaml<br/>and commits]
        GO --> GIT[(Git: k8s/)]
        GIT -- "kubectl apply -k k8s/<br/>or Argo CD auto-sync" --> K
        subgraph K["minikube · namespace mlops"]
            CM[ConfigMap<br/>iris-api-config] -.env.-> P1 & P2
            SVC[Service iris-api<br/>NodePort 30080 → 8000] --> P1[Pod 1<br/>100m/128Mi → 500m/256Mi]
            SVC --> P2[Pod 2]
            PDB[PDB minAvailable 1] -.protects.-> P1 & P2
        end
    end

    M --> B
    A --> B
    U((User / curl)) --> SVC
```

## Request path

`client → minikube node :30080 → Service iris-api :80 → a Ready pod :8000 → FastAPI → scikit-learn model in memory`.
Only pods that pass the readiness probe are in the Service's endpoints, so a starting, dying or broken pod gets no traffic.

## Reliability features

| Feature | Where | What it protects against |
|---|---|---|
| 2 replicas + pod anti-affinity | `deployment.yaml` | one pod/node failure |
| RollingUpdate `maxUnavailable: 0`, `maxSurge: 1` | `deployment.yaml` | downtime during a deploy |
| startup / readiness / liveness probes on `/health` | `deployment.yaml` | traffic to unready pods, hung processes |
| `preStop` 5 s + `terminationGracePeriodSeconds: 30` | `deployment.yaml` | requests dropped while a pod shuts down |
| requests / limits | `deployment.yaml` | noisy neighbours, memory leaks |
| PodDisruptionBudget `minAvailable: 1` | `pdb.yaml` | drains taking every pod down |
| immutable SHA tags, `revisionHistoryLimit: 5` | `deployment.yaml` | "which version is running?", fast rollback |
| non-root, read-only root FS, no capabilities, seccomp, no SA token | `deployment.yaml` | container breakout / tampering |

## GitOps loop

Git is the only source of truth for what runs. CI never talks to the cluster: it only commits the new image tag to `k8s/deployment.yaml`. The cluster is then reconciled from Git, by `kubectl apply -k k8s/` or automatically by Argo CD (`gitops/argocd-application.yaml`, `selfHeal: true`). Rollback = `git revert` of the deploy commit.

## Part 2: AI agent and observability

```mermaid
flowchart LR
    U((User)) --> AG[iris-agent · ns ai-agent<br/>Role 2 agent + Role 3 guardrails]
    AG -->|LLM| OL[Ollama qwen3:1.7b · ns llm-infra<br/>Role 1]
    AG -->|tool call /predict| API[iris-api · ns mlops<br/>Part 1]
    subgraph MON["ns monitoring · Role 4"]
        MF[(MLflow<br/>traces)]
        PR[Prometheus<br/>SLO rules + alerts]
        GR[Grafana dashboard]
    end
    AG -.->|trace per chat turn| MF
    PR -->|scrape /metrics| AG
    GR --> PR
```

Details: [OBSERVABILITY.md](OBSERVABILITY.md).
