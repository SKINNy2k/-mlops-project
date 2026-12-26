"""Small Ollama HTTP client shared by the connectivity and comparison checks."""

import json
import os
import time
import urllib.request


class OllamaClient:
    def __init__(self, base_url: str | None = None):
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).rstrip("/")

    def models(self) -> dict[str, str | None]:
        with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=15) as response:
            return {item["name"]: item.get("digest") for item in json.load(response).get("models", [])}

    def chat(self, model: str, message: str, context: int = 4096) -> dict:
        """Measure time to the first answer content, excluding thinking chunks."""
        payload = {
            "model": model, "messages": [{"role": "user", "content": message}],
            "stream": True, "options": {"num_ctx": context, "num_predict": 128, "temperature": 0},
        }
        # Qwen3 may exhaust the token budget on thinking without a final answer.
        if model.split(":", 1)[0] == "qwen3":
            payload["think"] = False
        request = urllib.request.Request(
            f"{self.base_url}/api/chat", data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        start = time.perf_counter()
        first = None
        parts = []
        final = None
        with urllib.request.urlopen(request, timeout=300) as response:
            for line in response:
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise ValueError("Ollama returned an error")
                content = chunk.get("message", {})
                text = content.get("content") or ""
                if not isinstance(text, str):
                    raise TypeError("Ollama returned invalid answer content")
                if first is None and text.strip():
                    first = time.perf_counter()
                parts.append(text)
                if chunk.get("done"):
                    final = chunk
        elapsed = time.perf_counter() - start
        if first is None:
            raise ValueError("Ollama returned no answer content")
        if not final or type(final.get("eval_count")) is not int or final["eval_count"] <= 0:
            raise ValueError("Ollama returned no token usage")
        return {
            "answer": "".join(parts), "ttft_seconds": first - start, "elapsed_seconds": elapsed,
            "output_tokens": final["eval_count"],
            "output_tokens_per_second": final["eval_count"] / elapsed,
            "prompt_tokens": final.get("prompt_eval_count"),
            "load_duration_ns": final.get("load_duration"),
        }
