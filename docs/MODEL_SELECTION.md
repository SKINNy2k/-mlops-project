# LLM model-selection memo

## Decision

Use `qwen3:1.7b` provisionally for the project. It is already available from
Lab 6 and has recorded local inference evidence. Confirm the decision after
running the same Iris prompts on both models. A two-model Project 2 comparison remains
pending.

| Criterion | Qwen3 1.7B | Llama 3.2 3B Instruct |
|---|---|---|
| Ollama tag | `qwen3:1.7b` | `llama3.2:3b` |
| Arabic | Multilingual model; assess the Arabic Iris response manually. | Arabic is outside Meta's officially supported language list; assess the response manually. |
| Latency | Lab 6 bundle measured 0.4240 s TTFT at concurrency 1. Project 2 samples are in COST.md. | Not measured here. |
| Cost | Lab 6 estimated $4.9876 per million output tokens at $0.216/hour. Project 2 estimates are in COST.md. | Calculate from measured throughput and the same hourly rate. |
| License | Apache 2.0 | Llama 3.2 Community License and Acceptable Use Policy; review distribution terms. |
| Data residency | Local Ollama inference when using the local model. Verify cluster location and network controls. | Same local-serving condition; review license and data handling before use. |

Sources: [Qwen model card](https://huggingface.co/Qwen/Qwen3-1.7B),
[Ollama Qwen tag](https://ollama.com/library/qwen3:1.7b),
[Meta model card](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct),
[Llama license](https://www.llama.com/llama3_2/license/),
[Ollama Llama tag](https://ollama.com/library/llama3.2:3b).
The Ollama tags can change. Record installed model digests and hardware when
collecting results.

## Comparison procedure

With both models already installed on the same approved Ollama endpoint:

    python -m scripts.llm_compare --url http://127.0.0.1:11434 --models qwen3:1.7b llama3.2:3b --context 4096 --hourly-cost 0.216

The script checks installed tags without pulling. It sends the same English
and Arabic Iris questions to each model and reports answers, TTFT, elapsed
time, output throughput and optional estimated unit cost. Review answers for
accuracy and Arabic fluency. Run several times with the same hardware and
settings, noting cold versus warm loads. Record results in this memo before
making a final selection. The second model requires separate approval to
obtain if it is not already available.

## Project 2 live smoke check

On 2026-12-26 UTC, the Minikube Ollama Service listed only
`qwen3:1.7b` (ID `0f45bae8cd2f`). A non-streaming request with thinking
disabled returned the following answer to “Explain in one sentence how
petal size helps classify Iris flowers.”

> The size of the petals helps classify Iris flowers by distinguishing between different species, as petal lengths and widths vary among species.

Wall time was 10.8788 s, including 7.4291 s of reported model loading.
Ollama reported 26 output tokens and 2.9245 s generation time. This is a
single smoke check, with no TTFT measurement or Arabic quality assessment.
A second model was not installed, so the comparative decision and
two-model Arabic comparison remain pending. No model was downloaded.

## Project 2 context and connectivity follow-up

The 4096 and 2048 Qwen runs used the same English and Arabic prompts.
Measured TTFT and throughput are in `COST.md`. Both settings returned
the same answers in this single trial. The Arabic answer included an
imprecise example about square petals, so a fluent reviewer should assess
quality before selection. There is no measured second-model comparison.

Only Qwen3 1.7B was found in the local Windows store and cluster. If the
team approves obtaining Llama 3.2 3B, first check available disk and RAM,
then seed it using an approved model source. Run the comparison command
above against the same endpoint once both models are present. No download
was performed in this check.

No agent pod was present in the inspected cluster, and this repository
contains only the connection ConfigMap. Agent-to-Ollama connectivity is
unverified. The agent owner should set the following environment values
in the agent Deployment through the team's GitOps workflow.

    OLLAMA_BASE_URL=http://ollama.llm-infra.svc.cluster.local:11434
    OLLAMA_MODEL=qwen3:1.7b

The agent must send requests to `POST /api/chat` using the model value.
After deployment, verify `GET /api/tags` and a real chat request from
the agent pod. Commands are in [LLM infrastructure](LLM_INFRA.md).
