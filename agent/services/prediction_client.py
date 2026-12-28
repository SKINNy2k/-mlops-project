"""HTTP client for Role 1's existing prediction API (``app_s2``: ``POST /predict``).

The request is built from, and the response validated against, the API's own
Pydantic models (``IrisFeatures`` and ``PredictionResponse``), so the agent
sends exactly what the API expects and never reports a malformed answer.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx
from pydantic import ValidationError

from agent.domain import IrisFeatures, PredictionResponse
from agent.errors import (
    PredictionEndpointNotFoundError,
    PredictionInvalidResponseError,
    PredictionRequestRejectedError,
    PredictionServiceError,
    PredictionServiceTimeoutError,
    PredictionServiceUnavailableError,
)
from agent import metrics, tracing
from agent.observability import current_request_id

logger = logging.getLogger(__name__)

PREDICT_PATH = "/predict"
HEALTH_PATH = "/health"


class PredictionClient:
    """Calls ``POST /predict`` with timeouts, validation and error mapping."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 10.0,
        connect_timeout: float = 5.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(
            base_url=base_url, timeout=httpx.Timeout(timeout, connect=min(connect_timeout, timeout))
        )

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def predict(self, features: IrisFeatures) -> PredictionResponse:
        """Send validated features to ``/predict`` and return the validated response."""
        payload = features.model_dump(mode="json")
        with tracing.span("iris_api.predict", tracing.HTTP, inputs=payload,
                          attributes={"http.method": "POST", "http.route": PREDICT_PATH}) as span:
            started = time.perf_counter()
            try:
                response = self._send("POST", PREDICT_PATH, payload)
            except PredictionServiceError as exc:
                metrics.PREDICT_API.labels(status=exc.code.value).inc()
                metrics.PREDICT_API_LATENCY.observe(time.perf_counter() - started)
                span.set_error(exc.code.value)
                raise
            elapsed = time.perf_counter() - started
            metrics.PREDICT_API.labels(status=str(response.status_code)).inc()
            metrics.PREDICT_API_LATENCY.observe(elapsed)
            span.set_attributes({"http.status_code": response.status_code, "duration_ms": round(elapsed * 1000)})
            if response.status_code >= 400:
                span.set_error(f"HTTP {response.status_code}")
            else:
                span.set_outputs(response.text[:500])
        duration_ms = elapsed * 1000
        logger.info("prediction_api_call path=%s status=%d duration_ms=%d",
                    PREDICT_PATH, response.status_code, duration_ms)

        status = response.status_code
        if status in (400, 422):
            raise PredictionRequestRejectedError(
                f"/predict returned HTTP {status}", field_errors=_field_errors(response)
            )
        if status == 404:
            raise PredictionEndpointNotFoundError("/predict returned HTTP 404 (check PREDICTION_API_URL)")
        if status >= 500:
            raise PredictionServiceError(f"/predict returned HTTP {status}: {response.text[:300]}")
        if status != 200:
            raise PredictionServiceError(f"/predict returned unexpected HTTP {status}")

        try:
            body = response.json()
        except ValueError as exc:
            raise PredictionInvalidResponseError("/predict returned malformed JSON") from exc
        try:
            result = PredictionResponse.model_validate(body, strict=True)
        except ValidationError as exc:
            raise PredictionInvalidResponseError(
                f"/predict response does not match PredictionResponse: {exc.error_count()} error(s)"
            ) from exc
        if not result.class_name.strip() or result.prediction < 0:
            raise PredictionInvalidResponseError("/predict returned an empty class name or negative class")
        return result

    def health(self) -> dict[str, Any]:
        """Return the API's ``/health`` body. Raises a ``PredictionServiceError`` on failure."""
        response = self._send("GET", HEALTH_PATH, None)
        if response.status_code != 200:
            raise PredictionServiceError(f"/health returned HTTP {response.status_code}")
        try:
            body = response.json()
        except ValueError as exc:
            raise PredictionInvalidResponseError("/health returned malformed JSON") from exc
        if not isinstance(body, dict):
            raise PredictionInvalidResponseError("/health did not return an object")
        return body

    def _send(self, method: str, path: str, payload: dict[str, Any] | None) -> httpx.Response:
        headers = {"X-Request-ID": rid} if (rid := current_request_id()) else None
        try:
            return self._http.request(method, path, json=payload, headers=headers)
        except httpx.ConnectTimeout as exc:
            raise PredictionServiceUnavailableError(f"Timed out connecting to the prediction API ({path})") from exc
        except httpx.TimeoutException as exc:
            raise PredictionServiceTimeoutError(f"Prediction API did not answer {path} in time") from exc
        except httpx.TransportError as exc:
            raise PredictionServiceUnavailableError(
                f"Cannot reach the prediction API ({path}): {type(exc).__name__}"
            ) from exc


def _field_errors(response: httpx.Response) -> list[str]:
    """Turn FastAPI's 422 ``detail`` list into short ``field: message`` strings (no input echo)."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        return []
    if not isinstance(detail, list):
        return []
    errors = []
    for item in detail[:10]:
        if not isinstance(item, dict):
            continue
        loc = [str(part) for part in item.get("loc", []) if part != "body"]
        msg = str(item.get("msg", "invalid value"))[:120]
        errors.append(f"{'.'.join(loc) or 'request'}: {msg}")
    return errors
