"""Role 2 demonstration: run the brief's scenarios against the real services.

In-process (builds the agent from OLLAMA_BASE_URL, OLLAMA_MODEL and PREDICTION_API_URL):

    python -m scripts.agent_demo

Against a running agent service (Docker Compose or Kubernetes):

    python -m scripts.agent_demo --agent-url http://127.0.0.1:8001

Scenario "outage" points the in-process agent at an unreachable prediction URL
(--outage-url). With --agent-url, stop the iris-api first, for example
``kubectl -n mlops scale deployment/iris-api --replicas=0``, then run
``--scenarios outage`` and scale it back to 2.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from typing import Any

import httpx

SCENARIOS: dict[str, tuple[str, str]] = {
    "success": ("Scenario 1: successful prediction",
                "Can you predict which species this iris is? Sepal length 5.1 cm, sepal width 3.5 cm, "
                "petal length 1.4 cm and petal width 0.2 cm."),
    "followup": ("Follow-up: explanation of the previous prediction",
                 "Why did the model classify it that way?"),
    "general": ("Scenario 2: general question (no tool call expected)",
                "What is the difference between a sepal and a petal?"),
    "missing": ("Scenario 3: missing information",
                "Predict which species this flower is."),
    "outage": ("Scenario 4: prediction service unavailable",
               "Classify this flower: sepal length 6.5, sepal width 3.0, petal length 5.5, petal width 2.0."),
}
DEFAULT_ORDER = ["success", "followup", "general", "missing", "outage"]


def _print_result(title: str, message: str, body: dict[str, Any], seconds: float) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("-" * 78)
    print(f"USER:      {message}")
    print(f"ASSISTANT: {body.get('response')}")
    print(f"tool_called={body.get('tool_called')}  tool_mode={body.get('tool_mode')}  "
          f"model={body.get('llm_model')}  time={seconds:.1f}s")
    for call in body.get("tool_calls", []):
        print(f"  tool call -> {call['name']}({json.dumps(call['arguments'])})")
        print(f"     status={call['status']}  /predict requested={call['api_called']}  "
              f"sent={json.dumps(call.get('validated_input'))}")
    if body.get("prediction"):
        p = body["prediction"]
        print(f"  /predict response: prediction={p['prediction']} class_name={p['class_name']}")
    if body.get("missing_fields"):
        print(f"  missing_fields={body['missing_fields']}")
    if body.get("error"):
        print(f"  error={body['error']['code']}")


def run_in_process(names: list[str], outage_url: str) -> list[dict[str, Any]]:
    from agent.config import AgentSettings
    from agent.observability import configure_logging
    from agent.orchestrator import IrisAgent

    settings = AgentSettings.from_env()
    configure_logging("INFO")  # shows the real Ollama and /predict calls on stderr
    agent = IrisAgent.from_settings(settings)
    outage_agent = None
    transcript: list[dict[str, Any]] = []
    try:
        print(f"Ollama model {settings.ollama_model} installed: {agent.llm.model_installed()}")
        print(f"Prediction API /health: {agent.prediction_client.health()}")
        conversation_id = None
        for name in names:
            title, message = SCENARIOS[name]
            current = agent
            if name == "outage":
                outage_settings = settings.model_copy(update={"prediction_api_url": outage_url})
                outage_agent = outage_agent or IrisAgent.from_settings(outage_settings)
                current = outage_agent
            started = time.perf_counter()
            response = current.chat(message, conversation_id if name == "followup" else None)
            body = response.model_dump(mode="json")
            _print_result(title, message, body, time.perf_counter() - started)
            if name == "success":
                conversation_id = response.conversation_id
            transcript.append({"scenario": name, "message": message, "response": body})
    finally:
        agent.close()
        if outage_agent:
            outage_agent.close()
    return transcript


def run_over_http(agent_url: str, names: list[str], timeout: float) -> list[dict[str, Any]]:
    transcript: list[dict[str, Any]] = []
    with httpx.Client(base_url=agent_url.rstrip("/"), timeout=timeout) as client:
        print(f"Agent /health: {client.get('/health').json()}")
        print(f"Agent /health/dependencies: {client.get('/health/dependencies').json()}")
        conversation_id = None
        for name in names:
            title, message = SCENARIOS[name]
            payload: dict[str, Any] = {"message": message}
            if name == "followup" and conversation_id:
                payload["conversation_id"] = conversation_id
            started = time.perf_counter()
            reply = client.post("/agent/chat", json=payload)
            body = reply.json()
            _print_result(f"{title}  [HTTP {reply.status_code}]", message, body, time.perf_counter() - started)
            if name == "success":
                conversation_id = body.get("conversation_id")
            transcript.append({"scenario": name, "message": message, "http_status": reply.status_code,
                               "response": body})
    return transcript


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent-url", help="Use a running agent service instead of an in-process agent.")
    parser.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=None)
    parser.add_argument("--outage-url", default="http://prediction-api.invalid",
                        help="Unreachable prediction URL for the in-process outage scenario.")
    parser.add_argument("--timeout", type=float, default=300, help="HTTP timeout in --agent-url mode (s).")
    parser.add_argument("--json-out", help="Also save the full transcript as JSON.")
    args = parser.parse_args()

    names = args.scenarios or ([n for n in DEFAULT_ORDER if n != "outage"] if args.agent_url else DEFAULT_ORDER)
    try:
        if args.agent_url:
            transcript = run_over_http(args.agent_url, names, args.timeout)
        else:
            transcript = run_in_process(names, args.outage_url)
    except Exception as exc:  # demo script: report and exit non-zero
        logging.getLogger("agent").error("demo failed: %s", exc)
        print(f"Demo failed: {exc}", file=sys.stderr)
        return 1
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as file:
            json.dump(transcript, file, indent=2, ensure_ascii=False)
        print(f"\nTranscript saved to {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
