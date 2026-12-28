"""Prometheus metrics for the agent (Role 4: observability).

Golden signals, LLM tokens, tool calls, guardrails and data drift, exposed on
``GET /metrics`` and scraped by Prometheus (``monitoring/``). Every metric is
created once, at import time, on the default registry, so building the app
several times (as the tests do) never registers a metric twice.

Label values are always taken from small, fixed sets (route templates, error
codes, tool names, the four Iris features), never from user input, so the
number of time series stays bounded.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from prometheus_client import REGISTRY, Counter, Gauge, Histogram
from prometheus_client.core import GaugeMetricFamily

# --------------------------------------------------------------------------- golden signals

# The paths the agent serves. Anything else is reported as "other" (no unbounded labels).
KNOWN_PATHS = frozenset({"/agent/chat", "/agent/tools", "/health", "/health/dependencies", "/metrics"})

# Chat turns on CPU take seconds to minutes, so the buckets go up to the 180 s agent timeout.
LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 45, 60, 90, 120, 180)

HTTP_REQUESTS = Counter(
    "agent_http_requests_total", "HTTP requests answered by the agent (traffic and errors).",
    ["method", "path", "status"],
)
HTTP_LATENCY = Histogram(
    "agent_http_request_duration_seconds", "Time to answer an HTTP request (latency).",
    ["method", "path"], buckets=LATENCY_BUCKETS,
)
HTTP_IN_FLIGHT = Gauge("agent_http_requests_in_flight", "Requests being handled right now (saturation).")

# --------------------------------------------------------------------------- chat turns (SLO)

# A turn is "failed" when the assistant could not do its job because of the system
# (LLM, prediction API, internal error). Missing or invalid measurements are the
# user's input, and are "handled": the assistant answered correctly.
SYSTEM_ERROR_CODES = frozenset({
    "llm_unavailable", "llm_timeout", "llm_model_not_found", "llm_invalid_response",
    "prediction_service_unavailable", "prediction_service_timeout", "prediction_endpoint_not_found",
    "prediction_service_error", "prediction_invalid_response", "tool_round_limit", "internal_error",
})

CHAT_TURNS = Counter(
    "agent_chat_turns_total", "Chat turns by outcome: success, handled (user input problem) or failed (SLO bad event).",
    ["outcome"],
)
CHAT_ERRORS = Counter("agent_chat_errors_total", "Chat turns that ended with an error code.", ["code"])
CHAT_LATENCY = Histogram(
    "agent_chat_turn_duration_seconds", "Time for one chat turn, LLM and tools included.", buckets=LATENCY_BUCKETS,
)

# --------------------------------------------------------------------------- LLM

LLM_REQUESTS = Counter("agent_llm_requests_total", "Calls to Ollama /api/chat.", ["model", "outcome"])
LLM_LATENCY = Histogram(
    "agent_llm_request_duration_seconds", "Time for one Ollama /api/chat call.", ["model"], buckets=LATENCY_BUCKETS,
)
LLM_TOKENS = Counter(
    "agent_llm_tokens_total", "Tokens processed by the LLM: prompt (input) and completion (output).",
    ["model", "kind"],
)

# --------------------------------------------------------------------------- tools

TOOL_CALLS = Counter("agent_tool_calls_total", "Tool calls requested by the LLM, by result.", ["tool", "status"])
TOOL_LATENCY = Histogram(
    "agent_tool_call_duration_seconds", "Time to run one tool call.", ["tool"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)
PREDICT_API = Counter(
    "agent_prediction_api_requests_total", "Requests from the agent to the iris-api /predict endpoint.", ["status"],
)
PREDICT_API_LATENCY = Histogram(
    "agent_prediction_api_duration_seconds", "Latency of iris-api /predict as seen by the agent.",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)

# --------------------------------------------------------------------------- guardrails

GUARDRAIL_BLOCKS = Counter(
    "agent_guardrail_blocks_total", "Messages blocked before reaching the LLM.", ["reason"],
)
PII_REDACTIONS = Counter("agent_pii_redactions_total", "Messages in which personal data was redacted.")

# --------------------------------------------------------------------------- drift

FEATURES = ("sepal_length", "sepal_width", "petal_length", "petal_width")

# Mean and standard deviation of each feature in the TRAINING split used by train.py
# (load_iris, test_size=0.2, stratify, random_state=42: 120 rows, 40 per class).
TRAINING_REFERENCE: dict[str, tuple[float, float]] = {
    "sepal_length": (5.8417, 0.8409),
    "sepal_width": (3.0483, 0.4485),
    "petal_length": (3.7700, 1.7685),
    "petal_width": (1.2050, 0.7627),
}
DRIFT_WINDOW = 50  # the drift score compares the last 50 inputs with the training data

PREDICTIONS = Counter("agent_predictions_total", "Predictions returned by /predict, by class (output drift).",
                      ["class_name"])
INPUT_VALUES = Histogram(
    "agent_prediction_input_cm", "Measurements sent to /predict (input distribution).", ["feature"],
    buckets=(0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 9, 10),
)
DRIFT_SCORE = Gauge(
    "agent_feature_drift_score",
    "Standardised mean shift of the last inputs vs the training data: |mean_recent - mean_train| / std_train. "
    "0 = same distribution; above 1 = drift.",
    ["feature"],
)
DRIFT_SAMPLES = Gauge("agent_drift_window_samples", "Inputs currently in the drift window.")


class DriftMonitor:
    """Keeps the last ``window`` inputs per feature and updates the drift gauges."""

    def __init__(self, reference: Mapping[str, tuple[float, float]] = TRAINING_REFERENCE,
                 window: int = DRIFT_WINDOW) -> None:
        self._reference = dict(reference)
        self._values = {feature: deque(maxlen=window) for feature in self._reference}
        self._lock = threading.Lock()

    def observe(self, features: Mapping[str, float]) -> dict[str, float]:
        """Record one input and return the new drift score of each feature."""
        scores: dict[str, float] = {}
        with self._lock:
            for feature, (mean, std) in self._reference.items():
                value = features.get(feature)
                if value is None:
                    continue
                INPUT_VALUES.labels(feature=feature).observe(float(value))
                window = self._values[feature]
                window.append(float(value))
                recent_mean = sum(window) / len(window)
                scores[feature] = round(abs(recent_mean - mean) / std, 4)
                DRIFT_SCORE.labels(feature=feature).set(scores[feature])
            DRIFT_SAMPLES.set(max((len(v) for v in self._values.values()), default=0))
        return scores

    def reset(self) -> None:
        with self._lock:
            for window in self._values.values():
                window.clear()
            for feature in self._reference:
                DRIFT_SCORE.labels(feature=feature).set(0)
            DRIFT_SAMPLES.set(0)


DRIFT = DriftMonitor()

# --------------------------------------------------------------------------- dependencies


class DependencyWatcher:
    """Reports ``agent_dependency_up`` (1 = reachable, 0 = down) for Ollama and iris-api.

    A background thread runs the agent's ``dependency_status()`` every
    ``interval`` seconds and caches the result, so a slow or hanging dependency
    can never make a Prometheus scrape time out.
    """

    DEPENDENCIES = ("ollama", "prediction_api")

    def __init__(self) -> None:
        self._status: dict[str, float] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def update(self, check: Callable[[], Mapping[str, Any]]) -> None:
        try:
            report = check()
        except Exception:  # a failing check means "down", never a crash
            report = {}
        self._status = {name: 1.0 if (report.get(name) or {}).get("status") == "ok" else 0.0
                        for name in self.DEPENDENCIES}

    def start(self, check: Callable[[], Mapping[str, Any]], interval: float = 15.0) -> None:
        self.stop()
        self._stop = threading.Event()

        def loop(stop: threading.Event) -> None:
            while not stop.is_set():
                self.update(check)
                stop.wait(interval)

        self._thread = threading.Thread(target=loop, args=(self._stop,), name="dependency-watch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
            self._thread = None

    def collect(self) -> Iterable[GaugeMetricFamily]:
        family = GaugeMetricFamily("agent_dependency_up", "1 if the dependency answers its health check, else 0.",
                                   labels=["dependency"])
        for name, value in self._status.items():
            family.add_metric([name], value)
        yield family


DEPENDENCIES = DependencyWatcher()
REGISTRY.register(DEPENDENCIES)


# --------------------------------------------------------------------------- helpers


def route_label(path: str) -> str:
    return path if path in KNOWN_PATHS else "other"


def chat_outcome(error_code: str | None) -> str:
    if error_code is None:
        return "success"
    return "failed" if error_code in SYSTEM_ERROR_CODES else "handled"


def record_chat_turn(error_code: str | None, duration_seconds: float) -> str:
    outcome = chat_outcome(error_code)
    CHAT_TURNS.labels(outcome=outcome).inc()
    CHAT_LATENCY.observe(duration_seconds)
    if error_code:
        CHAT_ERRORS.labels(code=error_code).inc()
    return outcome
