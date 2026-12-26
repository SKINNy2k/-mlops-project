"""Check installed Ollama models and compare synthetic Iris prompts without pulling."""

import argparse
import json
import os

from scripts.ollama_client import OllamaClient

PROMPTS = {
    "english": "Explain in two sentences how sepal and petal measurements help classify Iris flowers.",
    "arabic": "اشرح في جملتين كيف تساعد قياسات البتلات والسبلات في تصنيف أزهار السوسن.",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=None, help="Ollama URL, or use OLLAMA_BASE_URL")
    parser.add_argument("--models", nargs="+", default=[os.getenv("OLLAMA_MODEL", "qwen3:1.7b")])
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--hourly-cost", type=float, default=None, help="Optional assumed USD per hour")
    args = parser.parse_args()
    if args.context < 128 or (args.hourly_cost is not None and args.hourly_cost < 0):
        parser.error("context must be at least 128 and hourly cost must be nonnegative")
    client = OllamaClient(args.url)
    try:
        available = client.models()
        missing = [model for model in args.models if model not in available]
        if missing:
            raise ValueError(f"Models not installed: {', '.join(missing)}")
        results = []
        for model in args.models:
            for language, prompt in PROMPTS.items():
                result = client.chat(model, prompt, args.context)
                if args.hourly_cost is not None:
                    result["estimated_usd_per_million_output_tokens"] = (
                        args.hourly_cost * 1_000_000 / (3600 * result["output_tokens_per_second"])
                    )
                results.append({"model": model, "language": language, **result})
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(1, f"Ollama check failed: {exc}\n")
    print(json.dumps({"context": args.context, "model_digests": {model: available[model] for model in args.models},
                      "hourly_cost_assumption": args.hourly_cost, "results": results},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
