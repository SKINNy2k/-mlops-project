"""Tracing of every chat turn with MLflow (Role 4: observability).

One chat turn becomes one MLflow trace::

    chat_turn                       AGENT       message in, answer out, request_id tag
    ├── retrieve_conversation_history RETRIEVER   earlier turns given to the LLM
    ├── ollama.chat                 CHAT_MODEL  messages in, reply out, token counts
    ├── tool.predict_iris_species   TOOL        LLM arguments in, tool result out
    │   └── iris_api.predict        HTTP        the real POST /predict call
    └── ollama.chat                 CHAT_MODEL  the LLM explains the prediction

Tracing is on when ``MLFLOW_TRACKING_URI`` is set (the Kubernetes ConfigMap points
it at the MLflow server in the ``monitoring`` namespace) and off otherwise, for
example in unit tests. It can never break a request: if MLflow is missing or
down, spans become no-ops, a warning is logged, and the agent retries the
connection at most every ``RETRY_SECONDS``. Traces are exported asynchronously,
so MLflow never adds latency to a chat turn.

Messages are traced after Role 3's PII redaction (``agent/api/routes.py``
redacts before calling the agent).
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)

RETRY_SECONDS = 30.0
DEFAULT_EXPERIMENT = "iris-agent"

# Span types understood by the MLflow trace UI.
AGENT = "AGENT"
CHAT_MODEL = "CHAT_MODEL"
RETRIEVER = "RETRIEVER"
TOOL = "TOOL"
HTTP = "HTTP"


class _NoopSpan:
    """Stands in for a span when tracing is off."""

    trace_id: str | None = None

    def set_inputs(self, inputs: Any) -> None: ...
    def set_outputs(self, outputs: Any) -> None: ...
    def set_attributes(self, attributes: Mapping[str, Any]) -> None: ...
    def set_error(self, message: str) -> None: ...


NOOP_SPAN = _NoopSpan()


class _MlflowSpan:
    """Thin wrapper: every call is guarded so tracing problems stay out of the request."""

    def __init__(self, live: Any) -> None:
        self._live = live

    @property
    def trace_id(self) -> str | None:
        return getattr(self._live, "trace_id", None)

    def _safe(self, method: str, *args: Any) -> None:
        try:
            getattr(self._live, method)(*args)
        except Exception:
            logger.debug("tracing_call_failed method=%s", method, exc_info=True)

    def set_inputs(self, inputs: Any) -> None:
        self._safe("set_inputs", inputs)

    def set_outputs(self, outputs: Any) -> None:
        self._safe("set_outputs", outputs)

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        self._safe("set_attributes", {k: v for k, v in attributes.items() if v is not None})

    def set_error(self, message: str) -> None:
        self._safe("set_attribute", "error", message)
        self._safe("set_status", "ERROR")


class Tracer:
    """Connects to MLflow lazily and hands out spans."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mlflow: Any = None
        self._ready = False
        self._last_attempt = float("-inf")
        self.tracking_uri: str | None = None
        self.experiment = DEFAULT_EXPERIMENT

    def configure(self, environ: Mapping[str, str] | None = None) -> None:
        """Read ``MLFLOW_TRACKING_URI`` / ``MLFLOW_EXPERIMENT_NAME``. Called when the app starts."""
        environ = os.environ if environ is None else environ
        with self._lock:
            self.tracking_uri = (environ.get("MLFLOW_TRACKING_URI") or "").strip() or None
            self.experiment = (environ.get("MLFLOW_EXPERIMENT_NAME") or "").strip() or DEFAULT_EXPERIMENT
            self._ready = False
            self._last_attempt = float("-inf")
        if self.tracking_uri:
            logger.info("tracing_configured backend=mlflow experiment=%s", self.experiment)
            self.ready()
        else:
            logger.info("tracing_disabled reason=MLFLOW_TRACKING_URI_not_set")

    @property
    def enabled(self) -> bool:
        return self.tracking_uri is not None

    def ready(self) -> bool:
        """True when spans go to MLflow. Retries a failed connection at most every RETRY_SECONDS."""
        if self._ready or not self.enabled:
            return self._ready
        now = time.monotonic()
        with self._lock:
            if self._ready or now - self._last_attempt < RETRY_SECONDS:
                return self._ready
            self._last_attempt = now
            try:
                import mlflow

                mlflow.set_tracking_uri(self.tracking_uri)
                mlflow.set_experiment(self.experiment)
                self._mlflow = mlflow
                self._ready = True
                logger.info("tracing_connected experiment=%s", self.experiment)
            except Exception as exc:  # MLflow not installed, or the server is down
                logger.warning("tracing_unavailable retry_in_s=%d detail=%s", RETRY_SECONDS, type(exc).__name__)
        return self._ready

    @contextmanager
    def span(
        self,
        name: str,
        span_type: str = "UNKNOWN",
        *,
        inputs: Any = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> Iterator[_MlflowSpan | _NoopSpan]:
        if not self.ready():
            yield NOOP_SPAN
            return
        try:
            manager = self._mlflow.start_span(name=name, span_type=span_type)
            live = manager.__enter__()
        except Exception:
            logger.debug("tracing_span_start_failed name=%s", name, exc_info=True)
            yield NOOP_SPAN
            return
        handle = _MlflowSpan(live)
        if inputs is not None:
            handle.set_inputs(inputs)
        if attributes:
            handle.set_attributes(attributes)
        exc_info: tuple[Any, Any, Any] = (None, None, None)
        try:
            yield handle
        except BaseException:
            exc_info = sys.exc_info()  # MLflow records the exception on the span
            raise
        finally:
            try:
                manager.__exit__(*exc_info)
            except Exception:
                logger.debug("tracing_span_end_failed name=%s", name, exc_info=True)

    def tag_trace(self, tags: Mapping[str, Any]) -> None:
        """Tag the current trace, e.g. with the request_id that also appears in the logs."""
        if not self._ready:
            return
        try:
            self._mlflow.update_current_trace(tags={k: str(v) for k, v in tags.items() if v is not None})
        except Exception:
            logger.debug("tracing_tag_failed", exc_info=True)

    def flush(self) -> None:
        if not self._ready:
            return
        try:
            self._mlflow.flush_trace_async_logging()
        except Exception:
            logger.debug("tracing_flush_failed", exc_info=True)


TRACER = Tracer()
span = TRACER.span
