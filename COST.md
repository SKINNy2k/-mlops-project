# Cost analysis

Unless noted, Iris service measurements use `ghcr.io/skinny2k/mlops-project:130f7ed`. LLM measurements identify their own environment.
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

### Context-size comparison

Measured on the existing Minikube Ollama Service on 2026-12-26 UTC with
Qwen3 1.7B. The same English and Arabic Iris prompts were used at each
context size, with temperature 0, thinking disabled, a 128-token limit and
one short warmup per context. Each row is one streamed request. TTFT is
time to the first nonblank answer content. Throughput is output tokens
divided by full request time, including prompt processing and transport.

| Context | Prompt | TTFT (s) | Elapsed (s) | Output tokens/s | Estimated USD/million |
|---|---|---:|---:|---:|---:|
| 4096 | English | 0.3996 | 6.6766 | 9.5857 | 6.2593 |
| 2048 | English | 0.4337 | 7.0284 | 9.1059 | 6.5892 |
| 4096 | Arabic | 0.6205 | 8.7159 | 8.9492 | 6.7045 |
| 2048 | Arabic | 0.6092 | 9.2423 | 8.4395 | 7.1095 |

The English and Arabic responses used 64 and 78 output tokens respectively
at both settings. The USD estimates use the assumed $0.216/hour rate and
the formula above. They exclude idle time and other charges. These are
single samples in a shared cluster, with 4096 tested first. They do not
establish a speed or cost improvement. No memory savings were measured.
Keep the current deployment setting until repeated trials and quality
checks justify a change.

To reproduce with the existing Service, keep a port-forward open in one
terminal and run the comparison in another.

    kubectl -n llm-infra port-forward svc/ollama 11435:11434
    python -m scripts.llm_compare --url http://127.0.0.1:11435 --models qwen3:1.7b --context 4096 --hourly-cost 0.216
    python -m scripts.llm_compare --url http://127.0.0.1:11435 --models qwen3:1.7b --context 2048 --hourly-cost 0.216

These commands do not warm the model. For a fair repeat, warm each context
with the same short request and repeat in alternating order.

### Project 2 live smoke measurement

On 2026-12-26 UTC, one non-streaming Qwen3 1.7B request through the
Minikube Service took 10.8788 s wall time. Ollama reported 26 output tokens,
2.924515 s generation time and 7.429067 s model load time. That is 8.8904
tokens/s during generation, or 2.3900 tokens/s end to end. This single
request is not a controlled benchmark or a TTFT measurement.

At the illustrative $0.216/hour rate, the end-to-end throughput implies
about $25.10 per million output tokens during this request. This is an
estimate that includes loading time, excludes idle and other charges, and
is not an actual bill. The context-size comparison above uses
separate streaming requests.

### Native two-model comparison

Measured on Windows Ollama on 2026-12-26 UTC using the RTX 4060.
Three rounds used the same English and Arabic Iris prompts, context 4096,
temperature 0 and a 128-token cap. Each model received a short warmup
before its measured pair. Model order was Qwen/Llama, Llama/Qwen,
Qwen/Llama. Qwen thinking was disabled. Both models showed 100% GPU
in `ollama ps` after the runs. The test did not change Kubernetes.
Native API tag digests were
`8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7`
for Qwen and
`a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72`
for Llama. Qwen's model blob matched the pinned deployment blob.

Qwen is `qwen3:1.7b` and Llama is `llama3.2:3b`. TTFT is time to
first nonblank answer content. Throughput uses output tokens divided by
full request time. Estimated USD per million uses the assumed
$0.216/hour rate and the formula above. It is not a measured cloud bill.
The models use different tokenizers and produced different answer lengths.
Repeated prompts may benefit from caching. Native GPU results do not
predict Minikube or cloud performance.

| Round | Model | Prompt | TTFT (s) | Tokens/s | Estimated USD/million | Output tokens |
|---|---|---|---:|---:|---:|---:|
| 1 | Qwen | English | 0.1200 | 89.5605 | 0.6699 | 64 |
| 1 | Qwen | Arabic | 0.0447 | 142.2660 | 0.4217 | 83 |
| 1 | Llama | English | 0.0543 | 98.3805 | 0.6099 | 92 |
| 1 | Llama | Arabic | 0.0272 | 102.7525 | 0.5839 | 55 |
| 2 | Llama | English | 0.0206 | 101.0706 | 0.5936 | 92 |
| 2 | Llama | Arabic | 0.0203 | 99.4832 | 0.6031 | 55 |
| 2 | Qwen | English | 0.0423 | 144.9878 | 0.4138 | 64 |
| 2 | Qwen | Arabic | 0.0235 | 151.7373 | 0.3954 | 76 |
| 3 | Qwen | English | 0.0186 | 149.9224 | 0.4002 | 64 |
| 3 | Qwen | Arabic | 0.0204 | 155.8803 | 0.3849 | 76 |
| 3 | Llama | English | 0.0398 | 98.3533 | 0.6100 | 92 |
| 3 | Llama | Arabic | 0.0354 | 92.6715 | 0.6474 | 55 |
