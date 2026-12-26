# Cost analysis

All numbers measured on the image `ghcr.io/skinny2k/mlops-project:130f7ed` unless marked as an estimate.
Cloud prices are list prices at the time of writing and change; check the providers' pricing pages before relying on them.

## 1. What we actually pay today: $0

| Item | Usage | Cost |
|---|---|---|
| minikube on a laptop | 1 node, 2 vCPU / 4 GB reserved for the VM | $0 (own hardware; electricity only) |
| GitHub Actions | public repository | $0 (standard runners are free for public repos) |
| GHCR image storage + pulls | public package, ~561 MB uncompressed image | $0 (free for public packages) |
| MLflow tracking | local SQLite file + `mlruns/` | $0 |
| **Total** | | **$0 / month** |

## 2. Resources the service uses

| | Per pod | 2 replicas |
|---|---|---|
| CPU request / limit | 100m / 500m | 200m / 1000m |
| Memory request / limit | 128Mi / 256Mi | 256Mi / 512Mi |
| Measured memory | ~90 MiB | ~180 MiB |
| Measured throughput at 0.5 CPU (8 concurrent clients) | ~237 req/s, p50 16 ms, p95 89 ms | ~470 req/s |

The two pods reserve only 0.2 vCPU and 256 MiB of the 2 vCPU / 4 GB minikube node, so the node is mostly the Kubernetes system itself (API server, etcd, CoreDNS ≈ 0.7 vCPU, ~1 GB).

## 3. CI cost if the repository were private (estimate)

| Job | Approx. billed minutes |
|---|---|
| test (pytest) | 2 |
| dependency-scan (pip-audit) | 1 |
| k8s-validate | 1 |
| docker build + smoke + Trivy + push | 4–5 |
| gitops | 1 |
| **Per pipeline run** | **≈ 9–10 min** |

GitHub bills each job rounded up to the minute. With ~5 runs a day for a month ≈ 1,500 min, inside the 2,000 free minutes of a GitHub Free private repository. Beyond that, Linux runners cost on the order of $0.006–0.008 per minute (≈ $0.06–0.08 per pipeline run).

## 4. If we moved it to the cloud (estimates, monthly, 730 h)

| Option | How it is priced | Estimate |
|---|---|---|
| A. One small VM (2 vCPU, 2–4 GB) running k3s/minikube | fixed VM price | ≈ $15–35 |
| B. GKE Autopilot | pay per pod request; minimum ≈ 0.25 vCPU + 0.5 GiB per pod; ≈ $0.0445 per vCPU-h, ≈ $0.0049 per GiB-h; one cluster's management fee covered by the free tier | 2 pods × (0.25 × 0.0445 + 0.5 × 0.0049) × 730 ≈ **$20** |
| C. Amazon EKS | $0.10/h control plane (≈ $73) + EC2 worker node(s) | ≈ $90–110 |
| D. Serverless containers (Cloud Run / Azure Container Apps), scale to zero | per request + per vCPU-second while serving | a few dollars at class-project traffic; can be inside free tiers |

**Cost per prediction:** on option B, 2 pods ≈ $20/month and can serve ~470 req/s. Even at only 1 % utilisation (≈ 12 million predictions a month) that is under **$0.002 per 1,000 predictions**. For this model the cost is driven by the always-on minimum, not by the work.

**Recommendation:** for a real low-traffic deployment of this model, D (scale to zero) or A is cheapest; B is the cheapest *managed Kubernetes* path and needs no changes to our manifests. C only pays off when many services share the control plane.

## 5. Levers we already pull / could pull

- **Right-sized requests** (100m / 128Mi, from measurements) instead of the common 500m / 512Mi default: 5× less reserved CPU.
- **Immutable SHA tags + `IfNotPresent`**: no repeated pulls of a 561 MB image on every restart (saves egress and start time).
- **Multi-stage, allow-listed image** (Student 3): no build tools, MLflow or tests in the image.
- **CI only publishes from `main`**: PR runs never push images, so the registry does not fill with throw-away tags.
- Possible next steps: scale to 1 replica outside working hours; HorizontalPodAutoscaler on CPU (needs metrics-server); delete old GHCR tags with a retention policy; shrink the image (scikit-learn + SciPy are most of the 561 MB); spot/preemptible nodes for non-production.

## 6. LLM infrastructure costs

The Lab 6 Qwen3 bundle measured 12.0299 output tokens/s at concurrency 1
and 12.8853 aggregate output tokens/s at concurrency 4, under 2 vCPU / 4 GiB.
At the Lab 6 assumed rate of $0.216/hour these correspond to estimated
$4.9876 and $4.6565 per million output tokens respectively. These are
local bundle measurements with a hypothetical rate, not a Project 2 cloud
bill or a measurement of this Kubernetes deployment.

For measured aggregate throughput T, estimated USD per million output tokens
is `hourly_cost × 1,000,000 / (3,600 × T)`. Excludes input tokens, idle time,
storage, networking and other charges. Use actual cluster pricing for a
deployment estimate. The Ollama pod requests 500m CPU / 2 GiB and limits
2 CPU / 4 GiB; the model PVC requests 8 GiB.

### Before/after optimization evidence

| Run | Model / context | TTFT | Output tokens/s | Estimated USD / million |
|---|---|---|---|---|
| Baseline | Qwen3 1.7B / 4096 | Pending | Pending | Pending |
| Candidate optimization | Qwen3 1.7B / 2048 | Pending | Pending | Pending |

With an approved running endpoint, use the same hardware, prompts and warmup
conditions for both runs. Compare quality as well as latency and throughput.
Reducing context can reduce memory demand, but improvement has not been
measured. Record actual results before claiming savings.

    python -m scripts.llm_compare --url http://127.0.0.1:11435 --models qwen3:1.7b --context 4096 --hourly-cost 0.216
    python -m scripts.llm_compare --url http://127.0.0.1:11435 --models qwen3:1.7b --context 2048 --hourly-cost 0.216

The $0.216/hour rate is a comparison assumption. See
`docs/MODEL_SELECTION.md` for the second-model comparison.
