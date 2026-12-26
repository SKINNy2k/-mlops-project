"""Agent configuration, read only from environment variables.

There are no default service URLs in the code: ``OLLAMA_BASE_URL``,
``OLLAMA_MODEL`` and ``PREDICTION_API_URL`` must be set. See
``agent/.env.example`` and ``docs/AI_AGENT.md`` for values that fit local
runs, Docker Compose and Kubernetes.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from enum import Enum
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class ConfigurationError(RuntimeError):
    """Raised when the environment does not describe a usable agent."""


class ToolMode(str, Enum):
    """How the agent asks the LLM to call tools.

    * ``native``: Ollama's ``tools`` parameter (function calling).
    * ``json``: structured-output fallback using Ollama's ``format`` JSON schema.
    * ``auto``: ``native`` when ``/api/show`` lists the ``tools`` capability, else ``json``.
    """

    AUTO = "auto"
    NATIVE = "native"
    JSON = "json"


# Environment variable -> settings field.
ENV_VARS: dict[str, str] = {
    "OLLAMA_BASE_URL": "ollama_base_url",
    "OLLAMA_MODEL": "ollama_model",
    "PREDICTION_API_URL": "prediction_api_url",
    "AGENT_TIMEOUT": "agent_timeout",
    "PREDICTION_TIMEOUT": "prediction_timeout",
    "AGENT_CONNECT_TIMEOUT": "connect_timeout",
    "AGENT_TOOL_MODE": "tool_mode",
    "AGENT_MAX_TOOL_ROUNDS": "max_tool_rounds",
    "OLLAMA_TEMPERATURE": "temperature",
    "OLLAMA_NUM_CTX": "num_ctx",
    "OLLAMA_NUM_PREDICT": "num_predict",
    "OLLAMA_THINK": "think",
    "AGENT_MAX_HISTORY_TURNS": "max_history_turns",
    "AGENT_MAX_CONVERSATIONS": "max_conversations",
    "AGENT_CONVERSATION_TTL": "conversation_ttl",
    "AGENT_MAX_MESSAGE_CHARS": "max_message_chars",
    "AGENT_LOG_LEVEL": "log_level",
}
REQUIRED_ENV_VARS: tuple[str, ...] = ("OLLAMA_BASE_URL", "OLLAMA_MODEL", "PREDICTION_API_URL")
_FIELD_TO_ENV = {field: env for env, field in ENV_VARS.items()}


class AgentSettings(BaseModel):
    """Validated runtime settings. Build it with :meth:`from_env` in production."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ollama_base_url: str
    ollama_model: str = Field(min_length=1, max_length=200)
    prediction_api_url: str
    agent_timeout: float = Field(default=120.0, gt=0, le=1800, description="Seconds to wait for one Ollama reply.")
    prediction_timeout: float = Field(default=10.0, gt=0, le=300, description="Seconds to wait for /predict.")
    connect_timeout: float = Field(default=5.0, gt=0, le=60, description="Seconds to open a TCP connection.")
    tool_mode: ToolMode = ToolMode.AUTO
    max_tool_rounds: int = Field(default=3, ge=1, le=10)
    temperature: float = Field(default=0.0, ge=0, le=2)
    num_ctx: int = Field(default=4096, ge=512, le=131072)
    num_predict: int = Field(default=512, ge=16, le=8192)
    think: bool = Field(default=False, description="Thinking mode for models that support it (Qwen3).")
    max_history_turns: int = Field(default=10, ge=0, le=100)
    max_conversations: int = Field(default=500, ge=1, le=100_000)
    conversation_ttl: float = Field(default=3600.0, gt=0)
    max_message_chars: int = Field(default=2000, ge=1, le=20_000)
    log_level: str = "INFO"

    @field_validator("ollama_base_url", "prediction_api_url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError("must be an http:// or https:// URL")
        if parts.username or parts.password:
            raise ValueError("must not contain credentials")
        if parts.query or parts.fragment:
            raise ValueError("must not contain a query string or fragment")
        return value

    @field_validator("ollama_model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        value = value.strip()
        if not value or any(ch.isspace() for ch in value):
            raise ValueError("must be a non-empty model tag without spaces, for example qwen3:1.7b")
        return value

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        value = value.strip().upper()
        if value not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("must be DEBUG, INFO, WARNING, ERROR or CRITICAL")
        return value

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> AgentSettings:
        """Read settings from ``environ`` (defaults to ``os.environ``).

        Raises :class:`ConfigurationError` naming the offending variables. The
        error never echoes variable values.
        """
        environ = os.environ if environ is None else environ
        missing = [name for name in REQUIRED_ENV_VARS if not environ.get(name, "").strip()]
        if missing:
            raise ConfigurationError(
                "Missing required environment variables: " + ", ".join(missing)
                + ". See agent/.env.example."
            )
        values = {
            field: environ[env].strip()
            for env, field in ENV_VARS.items()
            if environ.get(env) is not None and environ[env].strip() != ""
        }
        try:
            return cls(**values)
        except ValidationError as exc:
            problems = []
            for error in exc.errors():
                field = str(error["loc"][0]) if error["loc"] else "?"
                problems.append(f"{_FIELD_TO_ENV.get(field, field)}: {error['msg']}")
            raise ConfigurationError("Invalid agent configuration: " + "; ".join(problems)) from None
