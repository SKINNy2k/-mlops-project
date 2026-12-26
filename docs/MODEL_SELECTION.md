# LLM model-selection memo

## Decision

Use `qwen3:1.7b` provisionally for the project. It is already available from
Lab 6 and has recorded local inference evidence. Confirm the decision after
running the same Iris prompts on both models. No Project 2 comparison has been
measured yet.

| Criterion | Qwen3 1.7B | Llama 3.2 3B Instruct |
|---|---|---|
| Ollama tag | `qwen3:1.7b` | `llama3.2:3b` |
| Arabic | Multilingual model; assess the Arabic Iris response manually. | Arabic is outside Meta's officially supported language list; assess the response manually. |
| Latency | Lab 6 bundle measured 0.4240 s TTFT at concurrency 1. Project 2 latency is pending. | Not measured here. |
| Cost | Lab 6 estimated $4.9876 per million output tokens at $0.216/hour. Project 2 cost is pending. | Calculate from measured throughput and the same hourly rate. |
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
