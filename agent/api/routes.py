"""HTTP routes of the agent service."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from agent import __version__, metrics
from agent.errors import ErrorCode
from agent.orchestrator import HTTP_STATUS_FOR_ERROR, IrisAgent
from agent.schemas import ChatRequest, ChatResponse, ErrorInfo
from agent.security import detect_prompt_injection, redact_pii

logger = logging.getLogger(__name__)

router = APIRouter()

INTERNAL_ERROR_MESSAGE = "Something went wrong inside the assistant. No prediction was made. Please try again."


def _agent(request: Request) -> IrisAgent:
    return request.app.state.agent


@router.get("/health", tags=["health"])
def health() -> dict[str, str]:
    """Liveness/readiness: the agent process is up. Does not call Ollama or /predict,
    so the agent stays reachable and can explain an outage to the user."""
    return {"status": "healthy", "service": "iris-agent", "version": __version__}


@router.get("/health/dependencies", tags=["health"])
def dependencies(request: Request) -> JSONResponse:
    """Checks Ollama (and that the configured model is installed) and the prediction API.
    Returns 200 when both are ok, otherwise 503. Never includes URLs or credentials."""
    report = _agent(request).dependency_status()
    return JSONResponse(report, status_code=200 if report["status"] == "ok" else 503)


@router.get("/agent/tools", tags=["agent"])
def tools(request: Request) -> dict[str, list[dict]]:
    """The tool specification sent to Ollama."""
    return {"tools": _agent(request).registry.ollama_specs()}


@router.post(
    "/agent/chat",
    response_model=ChatResponse,
    tags=["agent"],
    responses={
        502: {"model": ChatResponse, "description": "The LLM returned an unusable response."},
        503: {"model": ChatResponse, "description": "Ollama or the configured model is unavailable."},
        504: {"model": ChatResponse, "description": "Ollama timed out."},
    },
)
def chat(body: ChatRequest, request: Request) -> JSONResponse:
    """Send one natural-language message to the agent.

    Prediction-service problems, missing measurements and invalid values are
    answered with HTTP 200 and an ``error`` object, because the assistant
    handled them. Failures of the LLM itself use 502, 503 or 504.
    """
    agent = _agent(request)

    if detect_prompt_injection(body.message):
        metrics.GUARDRAIL_BLOCKS.labels(reason="prompt_injection").inc()
        raise HTTPException(
            status_code=400,
            detail="Request blocked by security guardrails."
        )

    if len(body.message) > agent.settings.max_message_chars:
        metrics.GUARDRAIL_BLOCKS.labels(reason="message_too_long").inc()
        raise HTTPException(
            status_code=422,
            detail=f"message is longer than {agent.settings.max_message_chars} characters"
        )

    safe_message = redact_pii(body.message)
    if safe_message != body.message:
        metrics.PII_REDACTIONS.inc()

    try:
        result = agent.chat(safe_message, body.conversation_id)
    except Exception:
        logger.exception("chat_endpoint_unexpected_error")
        result = ChatResponse(
            conversation_id=body.conversation_id or "",
            response=INTERNAL_ERROR_MESSAGE,
            tool_called=False,
            error=ErrorInfo(code=ErrorCode.INTERNAL_ERROR.value, message=INTERNAL_ERROR_MESSAGE),
            llm_model=agent.settings.ollama_model,
        )
    status = HTTP_STATUS_FOR_ERROR.get(result.error.code, 200) if result.error else 200
    return JSONResponse(result.model_dump(mode="json"), status_code=status)
