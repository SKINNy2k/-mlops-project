"""HTTP client for the team's existing Ollama service (Role 1, ``llm-infra``).

Only the documented Ollama endpoints are used: ``GET /api/tags``,
``POST /api/show`` and ``POST /api/chat`` (non-streaming). The client never
pulls models.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from agent import metrics, tracing
from agent.config import AgentSettings
from agent.errors import (
    LLMError,
    LLMModelNotFoundError,
    LLMResponseError,
    LLMThinkingNotSupportedError,
    LLMTimeoutError,
    LLMToolsNotSupportedError,
    LLMUnavailableError,
)

logger = logging.getLogger(__name__)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_MAX_LOGGED_BODY = 300


@dataclass(frozen=True)
class ToolCall:
    """A tool call requested by the LLM.

    ``parse_error`` is set when the arguments were not a JSON object; the
    orchestrator then reports the problem back to the LLM instead of executing.
    """

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    parse_error: str | None = None


@dataclass(frozen=True)
class LLMReply:
    """One assistant reply: either text, tool calls, or both."""

    content: str
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True)
class ModelInfo:
    """What ``/api/show`` says about the configured model."""

    capabilities: frozenset[str] | None  # None when this Ollama version does not report them
    template: str = ""

    @property
    def supports_tools(self) -> bool | None:
        if self.capabilities is not None:
            return "tools" in self.capabilities
        if self.template:
            return ".Tools" in self.template
        return None

    @property
    def supports_thinking(self) -> bool | None:
        if self.capabilities is not None:
            return "thinking" in self.capabilities
        return None


def strip_thinking(text: str) -> str:
    """Remove ``<think>...</think>`` blocks that some models emit in content."""
    return _THINK_BLOCK.sub("", text).strip()


def parse_tool_arguments(raw: Any) -> tuple[dict[str, Any], str | None]:
    """Ollama sends arguments as an object; some models send a JSON string."""
    if raw is None:
        return {}, None
    if isinstance(raw, dict):
        return raw, None
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            return {}, "arguments are not valid JSON"
        if isinstance(parsed, dict):
            return parsed, None
    return {}, "arguments must be a JSON object"


def _token_counts(body: dict[str, Any]) -> tuple[int, int]:
    """Prompt and completion tokens from Ollama's ``prompt_eval_count`` / ``eval_count`` (0 if absent)."""
    def count(key: str) -> int:
        value = body.get(key)
        return value if isinstance(value, int) and value >= 0 else 0
    return count("prompt_eval_count"), count("eval_count")


def _ns_to_ms(value: Any) -> int | None:
    return round(value / 1_000_000) if isinstance(value, (int, float)) else None


class OllamaClient:
    """Small, typed wrapper around Ollama's HTTP API with timeouts and error mapping."""

    def __init__(self, settings: AgentSettings, http_client: httpx.Client | None = None) -> None:
        self.model = settings.ollama_model
        self._settings = settings
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(
            base_url=settings.ollama_base_url,
            timeout=httpx.Timeout(settings.agent_timeout, connect=settings.connect_timeout),
        )

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    # ------------------------------------------------------------------ API

    def list_models(self) -> list[str]:
        """Names of the models installed on the Ollama server."""
        body = self._request("GET", "/api/tags")
        models = body.get("models")
        if not isinstance(models, list):
            raise LLMResponseError("Ollama /api/tags returned no 'models' list")
        return [item["name"] for item in models if isinstance(item, dict) and isinstance(item.get("name"), str)]

    def model_installed(self) -> bool:
        names = set(self.list_models())
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        return self.model in names or wanted in names

    def show_model(self) -> ModelInfo:
        """Capabilities of the configured model (used to pick native tools vs JSON fallback)."""
        body = self._request("POST", "/api/show", {"model": self.model})
        capabilities = body.get("capabilities")
        caps = frozenset(c for c in capabilities if isinstance(c, str)) if isinstance(capabilities, list) else None
        template = body.get("template") if isinstance(body.get("template"), str) else ""
        return ModelInfo(capabilities=caps, template=template)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | str | None = None,
        think: bool | None = None,
    ) -> LLMReply:
        """Send one non-streaming ``/api/chat`` request and parse the reply."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self._settings.temperature,
                "num_ctx": self._settings.num_ctx,
                "num_predict": self._settings.num_predict,
            },
        }
        if tools:
            payload["tools"] = tools
        if response_format is not None:
            payload["format"] = response_format
        if think is not None:
            payload["think"] = think
        started = time.perf_counter()
        with tracing.span("ollama.chat", tracing.CHAT_MODEL, inputs={"messages": messages},
                          attributes={"model": self.model, "tools_offered": len(tools or []),
                                      "temperature": self._settings.temperature,
                                      "structured_output": response_format is not None}) as span:
            try:
                body = self._request("POST", "/api/chat", payload)
                reply = self._parse_chat(body)
            except LLMError as exc:
                metrics.LLM_REQUESTS.labels(model=self.model, outcome=exc.code.value).inc()
                metrics.LLM_LATENCY.labels(model=self.model).observe(time.perf_counter() - started)
                span.set_error(exc.code.value)
                raise
            elapsed = time.perf_counter() - started
            prompt_tokens, completion_tokens = _token_counts(body)
            metrics.LLM_REQUESTS.labels(model=self.model, outcome="ok").inc()
            metrics.LLM_LATENCY.labels(model=self.model).observe(elapsed)
            metrics.LLM_TOKENS.labels(model=self.model, kind="prompt").inc(prompt_tokens)
            metrics.LLM_TOKENS.labels(model=self.model, kind="completion").inc(completion_tokens)
            span.set_outputs({"content": reply.content,
                              "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in reply.tool_calls]})
            span.set_attributes({"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                                 "total_tokens": prompt_tokens + completion_tokens,
                                 "tool_calls": len(reply.tool_calls), "duration_ms": round(elapsed * 1000),
                                 "ollama_load_ms": _ns_to_ms(body.get("load_duration")),
                                 "ollama_eval_ms": _ns_to_ms(body.get("eval_duration"))})
        logger.info(
            "ollama_chat model=%s tools=%d tool_calls=%d duration_ms=%d eval_count=%s",
            self.model, len(tools or []), len(reply.tool_calls), elapsed * 1000, body.get("eval_count"),
        )
        return reply

    # ------------------------------------------------------------- internals

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            response = self._http.request(method, path, json=payload)
        except httpx.ConnectTimeout as exc:
            raise LLMUnavailableError(f"Timed out connecting to Ollama ({path})") from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Ollama did not answer {path} within the timeout") from exc
        except httpx.TransportError as exc:
            raise LLMUnavailableError(f"Cannot reach Ollama ({path}): {type(exc).__name__}") from exc

        if response.status_code >= 400:
            self._raise_for_status(path, response)
        try:
            body = response.json()
        except ValueError as exc:
            raise LLMResponseError(f"Ollama {path} returned malformed JSON") from exc
        if not isinstance(body, dict):
            raise LLMResponseError(f"Ollama {path} returned {type(body).__name__}, expected an object")
        if body.get("error"):
            raise LLMResponseError(f"Ollama {path} reported an error: {str(body['error'])[:_MAX_LOGGED_BODY]}")
        return body

    def _raise_for_status(self, path: str, response: httpx.Response) -> None:
        status = response.status_code
        try:
            message = str(response.json().get("error", ""))
        except (ValueError, AttributeError):
            message = response.text
        message = message[:_MAX_LOGGED_BODY]
        lowered = message.lower()
        if status == 404 and "model" in lowered and "not found" in lowered:
            raise LLMModelNotFoundError(f"Ollama model {self.model!r} is not installed: {message}")
        if status == 404:
            raise LLMUnavailableError(f"Ollama endpoint {path} not found (check OLLAMA_BASE_URL)")
        if status == 400 and "does not support tools" in lowered:
            raise LLMToolsNotSupportedError(f"Model {self.model!r} has no native tool support: {message}")
        if status == 400 and "does not support thinking" in lowered:
            raise LLMThinkingNotSupportedError(f"Model {self.model!r} rejected the think option: {message}")
        if status >= 500:
            raise LLMUnavailableError(f"Ollama {path} returned HTTP {status}: {message}")
        raise LLMResponseError(f"Ollama {path} returned HTTP {status}: {message}")

    @staticmethod
    def _parse_chat(body: dict[str, Any]) -> LLMReply:
        message = body.get("message")
        if not isinstance(message, dict):
            raise LLMResponseError("Ollama /api/chat response has no 'message' object")
        content = message.get("content") or ""
        if not isinstance(content, str):
            raise LLMResponseError("Ollama message content is not a string")
        raw_calls = message.get("tool_calls") or []
        if not isinstance(raw_calls, list):
            raise LLMResponseError("Ollama 'tool_calls' is not a list")

        calls: list[ToolCall] = []
        for raw in raw_calls:
            function = raw.get("function") if isinstance(raw, dict) else None
            name = function.get("name") if isinstance(function, dict) else None
            if not isinstance(name, str) or not name.strip():
                raise LLMResponseError("Ollama returned a tool call without a function name")
            arguments, error = parse_tool_arguments(function.get("arguments"))
            calls.append(ToolCall(name=name.strip(), arguments=arguments, parse_error=error))

        content = strip_thinking(content)
        if not calls and not content:
            raise LLMResponseError("Ollama returned neither text nor tool calls")
        return LLMReply(content=content, tool_calls=tuple(calls))
