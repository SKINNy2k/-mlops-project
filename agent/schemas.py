"""Pydantic schemas for the agent's own HTTP API (``POST /agent/chat``)."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatRequest(BaseModel):
    """One user message, optionally continuing an earlier conversation."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"message": "Which species is a flower with sepal length 5.1 cm, sepal width 3.5 cm, "
                            "petal length 1.4 cm and petal width 0.2 cm?"},
                {"message": "Why did the model choose that species?", "conversation_id": "3f2b9c0e1a"},
            ]
        },
    )

    message: str = Field(min_length=1, max_length=20_000, description="The user's natural-language message.")
    conversation_id: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_-]{1,64}$",
        description="Send the id from an earlier response to ask a follow-up question.",
    )

    @field_validator("message")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be blank")
        return value


class ToolCallStatus(str, Enum):
    """What happened to one tool call requested by the LLM."""

    SUCCESS = "success"                      # /predict was called and returned a valid prediction
    NEEDS_INPUT = "needs_input"              # required measurements were missing; /predict not called
    INVALID_INPUT = "invalid_input"          # measurements failed validation; /predict not called
    SERVICE_ERROR = "service_error"          # /predict was called (or tried) and failed
    UNSUPPORTED_TOOL = "unsupported_tool"    # the LLM asked for a tool that does not exist
    INVALID_ARGUMENTS = "invalid_arguments"  # the LLM sent arguments that are not a JSON object


class ToolCallRecord(BaseModel):
    """Audit record of one tool call, returned to the client."""

    name: str
    arguments: dict[str, Any] = Field(description="Arguments exactly as the LLM produced them.")
    status: ToolCallStatus
    api_called: bool = Field(
        description="True if the agent sent, or tried to send, an HTTP request to /predict. "
                    "False when the request was stopped before the API (missing or invalid input)."
    )
    validated_input: dict[str, float] | None = Field(
        default=None, description="Measurements actually sent to /predict, after grounding and validation."
    )
    error_code: str | None = None


class PredictionResult(BaseModel):
    """The real ``/predict`` response plus the input that produced it."""

    prediction: int = Field(description="Class index returned by /predict.")
    class_name: str = Field(description="Species name returned by /predict.")
    input: dict[str, float] = Field(description="Measurements (cm) sent to /predict.")
    limitations: list[str] = Field(default_factory=list)


class ErrorInfo(BaseModel):
    code: str
    message: str


class ChatResponse(BaseModel):
    """Structured answer from the agent."""

    conversation_id: str
    response: str = Field(description="The assistant's reply to show to the user.")
    tool_called: bool = Field(description="True if the LLM decided to call a tool in this turn.")
    tool_name: str | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    prediction: PredictionResult | None = Field(
        default=None, description="Present only when /predict returned a valid prediction in this turn."
    )
    missing_fields: list[str] = Field(default_factory=list)
    error: ErrorInfo | None = None
    tool_mode: str | None = Field(default=None, description="native or json (structured-output fallback).")
    llm_model: str
