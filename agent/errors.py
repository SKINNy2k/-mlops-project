"""Exception hierarchy for the agent.

Every exception carries two messages:

* the exception text (``str(exc)``): internal detail for application logs;
* ``user_message``: a short, safe sentence that may be shown to the user.

Internal details such as URLs, stack traces or upstream response bodies are
never placed in ``user_message``.
"""

from __future__ import annotations

from enum import Enum


class ErrorCode(str, Enum):
    """Stable, machine-readable error codes returned by ``POST /agent/chat``."""

    LLM_UNAVAILABLE = "llm_unavailable"
    LLM_TIMEOUT = "llm_timeout"
    LLM_MODEL_NOT_FOUND = "llm_model_not_found"
    LLM_INVALID_RESPONSE = "llm_invalid_response"
    PREDICTION_SERVICE_UNAVAILABLE = "prediction_service_unavailable"
    PREDICTION_SERVICE_TIMEOUT = "prediction_service_timeout"
    PREDICTION_REQUEST_REJECTED = "prediction_request_rejected"
    PREDICTION_ENDPOINT_NOT_FOUND = "prediction_endpoint_not_found"
    PREDICTION_SERVICE_ERROR = "prediction_service_error"
    PREDICTION_INVALID_RESPONSE = "prediction_invalid_response"
    MISSING_INFORMATION = "missing_information"
    INVALID_INPUT = "invalid_input"
    TOOL_ROUND_LIMIT = "tool_round_limit"
    INTERNAL_ERROR = "internal_error"


class AgentError(Exception):
    """Base class for errors the agent knows how to report."""

    code: ErrorCode = ErrorCode.INTERNAL_ERROR
    http_status: int = 500
    user_message: str = "Something went wrong inside the assistant. Please try again."

    def __init__(self, detail: str = "", *, user_message: str | None = None) -> None:
        super().__init__(detail or self.user_message)
        if user_message is not None:
            self.user_message = user_message


# --------------------------------------------------------------------------- LLM


class LLMError(AgentError):
    """Problems talking to Ollama. The agent cannot answer without the LLM."""

    code = ErrorCode.LLM_INVALID_RESPONSE
    http_status = 502


class LLMUnavailableError(LLMError):
    code = ErrorCode.LLM_UNAVAILABLE
    http_status = 503
    user_message = "The language model service is not reachable right now. Please try again later."


class LLMTimeoutError(LLMError):
    code = ErrorCode.LLM_TIMEOUT
    http_status = 504
    user_message = "The language model took too long to answer. Please try again."


class LLMModelNotFoundError(LLMError):
    code = ErrorCode.LLM_MODEL_NOT_FOUND
    http_status = 503
    user_message = "The configured language model is not installed on the Ollama server."


class LLMResponseError(LLMError):
    code = ErrorCode.LLM_INVALID_RESPONSE
    http_status = 502
    user_message = "The language model returned a response the assistant could not use. Please try again."


class LLMToolsNotSupportedError(LLMResponseError):
    """Raised when Ollama reports that the model has no native tool support."""


class LLMThinkingNotSupportedError(LLMResponseError):
    """Raised when Ollama rejects the ``think`` option for this model."""


# ------------------------------------------------------------- Prediction API


class PredictionServiceError(AgentError):
    """Problems talking to the existing ``/predict`` API.

    These are handled inside a chat turn: the agent answers that no prediction
    is available instead of failing the whole request.
    """

    code = ErrorCode.PREDICTION_SERVICE_ERROR
    http_status = 200
    user_message = (
        "The prediction service returned an error, so I could not classify this flower. "
        "No prediction was made."
    )


class PredictionServiceUnavailableError(PredictionServiceError):
    code = ErrorCode.PREDICTION_SERVICE_UNAVAILABLE
    user_message = (
        "The prediction service is unavailable right now, so I could not classify this flower. "
        "No prediction was made. Please try again later."
    )


class PredictionServiceTimeoutError(PredictionServiceError):
    code = ErrorCode.PREDICTION_SERVICE_TIMEOUT
    user_message = (
        "The prediction service did not answer in time, so I could not classify this flower. "
        "No prediction was made. Please try again later."
    )


class PredictionRequestRejectedError(PredictionServiceError):
    """HTTP 400 or 422 from ``/predict``: the API refused the measurements."""

    code = ErrorCode.PREDICTION_REQUEST_REJECTED

    def __init__(self, detail: str = "", *, field_errors: list[str] | None = None) -> None:
        self.field_errors = field_errors or []
        reasons = "; ".join(self.field_errors)
        message = "The prediction service rejected these measurements"
        message += f" ({reasons})." if reasons else "."
        super().__init__(detail, user_message=message + " No prediction was made.")


class PredictionEndpointNotFoundError(PredictionServiceError):
    code = ErrorCode.PREDICTION_ENDPOINT_NOT_FOUND
    user_message = (
        "The prediction endpoint could not be found (the service may be misconfigured). "
        "No prediction was made."
    )


class PredictionInvalidResponseError(PredictionServiceError):
    code = ErrorCode.PREDICTION_INVALID_RESPONSE
    user_message = (
        "The prediction service returned a response I could not validate, so I will not report it. "
        "No prediction was made."
    )
