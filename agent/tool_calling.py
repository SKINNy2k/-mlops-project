"""How the agent asks the LLM to call tools.

* :class:`NativeToolStrategy` uses Ollama's native function calling: the tool
  specs go in the ``tools`` field and the model answers with ``tool_calls``.
* :class:`JsonToolStrategy` is the fallback for models without tool support:
  Ollama's ``format`` option forces a JSON decision object, which is parsed
  into the same :class:`~agent.llm.LLMReply` shape.

In both cases the LLM decides whether to call a tool; the orchestrator only
executes what the LLM asked for.
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any

from agent.config import AgentSettings, ToolMode
from agent.errors import LLMModelNotFoundError, LLMResponseError
from agent.llm import LLMReply, ModelInfo, OllamaClient, ToolCall, parse_tool_arguments
from agent.prompts import (
    JSON_DECISION_SCHEMA,
    JSON_RETRY_MESSAGE,
    json_tool_result_message,
    system_prompt,
)
from agent.tools import ToolRegistry

logger = logging.getLogger(__name__)

_THINKING_FAMILIES = ("qwen3", "deepseek-r1")
_CODE_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class ToolCallingStrategy(ABC):
    mode: str

    def __init__(self, think: bool | None = None) -> None:
        self.think = think

    @abstractmethod
    def system_prompt(self, registry: ToolRegistry) -> str: ...

    @abstractmethod
    def complete(self, llm: OllamaClient, messages: list[dict[str, Any]], registry: ToolRegistry) -> LLMReply: ...

    @abstractmethod
    def assistant_message(self, reply: LLMReply) -> dict[str, Any]: ...

    @abstractmethod
    def tool_result_message(self, call: ToolCall, payload: dict[str, Any]) -> dict[str, Any]: ...

    def assistant_text(self, text: str) -> dict[str, Any]:
        return self.assistant_message(LLMReply(content=text))


class NativeToolStrategy(ToolCallingStrategy):
    mode = "native"

    def system_prompt(self, registry: ToolRegistry) -> str:
        return system_prompt(json_mode=False, tool_specs=registry.ollama_specs())

    def complete(self, llm: OllamaClient, messages: list[dict[str, Any]], registry: ToolRegistry) -> LLMReply:
        return llm.chat(messages, tools=registry.ollama_specs(), think=self.think)

    def assistant_message(self, reply: LLMReply) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": reply.content}
        if reply.tool_calls:
            message["tool_calls"] = [
                {"function": {"name": c.name, "arguments": c.arguments}} for c in reply.tool_calls
            ]
        return message

    def tool_result_message(self, call: ToolCall, payload: dict[str, Any]) -> dict[str, Any]:
        return {"role": "tool", "tool_name": call.name, "content": json.dumps(payload)}


class JsonToolStrategy(ToolCallingStrategy):
    mode = "json"

    def system_prompt(self, registry: ToolRegistry) -> str:
        return system_prompt(json_mode=True, tool_specs=registry.ollama_specs())

    def complete(self, llm: OllamaClient, messages: list[dict[str, Any]], registry: ToolRegistry) -> LLMReply:
        reply = llm.chat(messages, response_format=JSON_DECISION_SCHEMA, think=self.think)
        try:
            return self.parse_decision(reply)
        except LLMResponseError as first_error:
            logger.warning("json_decision_invalid retrying=1 detail=%s", first_error)
            retry_messages = [*messages, {"role": "assistant", "content": reply.content},
                              {"role": "user", "content": JSON_RETRY_MESSAGE}]
            return self.parse_decision(
                llm.chat(retry_messages, response_format=JSON_DECISION_SCHEMA, think=self.think)
            )

    @staticmethod
    def parse_decision(reply: LLMReply) -> LLMReply:
        """Turn a JSON decision object into text or a tool call."""
        if reply.tool_calls:  # some models still answer natively; accept that
            return reply
        text = _CODE_FENCE.sub("", reply.content.strip())
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMResponseError("JSON-mode reply is not valid JSON") from exc
        if not isinstance(data, dict):
            raise LLMResponseError("JSON-mode reply is not an object")
        action = data.get("action")
        if action == "respond":
            response = data.get("response")
            if not isinstance(response, str) or not response.strip():
                raise LLMResponseError("JSON-mode 'respond' without a non-empty 'response'")
            return LLMReply(content=response.strip())
        if action == "call_tool":
            name = data.get("tool_name")
            if not isinstance(name, str) or not name.strip():
                raise LLMResponseError("JSON-mode 'call_tool' without 'tool_name'")
            arguments, error = parse_tool_arguments(data.get("arguments"))
            return LLMReply(content="", tool_calls=(ToolCall(name.strip(), arguments, error),))
        raise LLMResponseError(f"JSON-mode reply has unknown action {action!r}")

    def assistant_message(self, reply: LLMReply) -> dict[str, Any]:
        if reply.tool_calls:
            call = reply.tool_calls[0]
            decision = {"action": "call_tool", "tool_name": call.name, "arguments": call.arguments}
        else:
            decision = {"action": "respond", "response": reply.content}
        return {"role": "assistant", "content": json.dumps(decision)}

    def tool_result_message(self, call: ToolCall, payload: dict[str, Any]) -> dict[str, Any]:
        return {"role": "user", "content": json_tool_result_message(call.name, payload)}


def think_option(settings: AgentSettings, info: ModelInfo | None) -> bool | None:
    """Value for Ollama's ``think`` field, or ``None`` to omit it.

    Qwen3 thinks by default, which is slow and can use up the token budget
    (see Role 1's ``scripts/ollama_client.py``), so the agent sends
    ``think: false`` unless ``OLLAMA_THINK=true``.
    """
    if info is not None and info.supports_thinking is not None:
        return settings.think if info.supports_thinking else None
    family = settings.ollama_model.rsplit("/", 1)[-1].lower()
    return settings.think if family.startswith(_THINKING_FAMILIES) else None


def resolve_strategy(settings: AgentSettings, llm: OllamaClient) -> ToolCallingStrategy:
    """Pick native tool calling or the JSON fallback for the configured model."""
    try:
        info: ModelInfo | None = llm.show_model()
    except LLMModelNotFoundError:
        raise
    except LLMResponseError as exc:  # older Ollama or unexpected body: decide without it
        logger.warning("ollama_show_unavailable detail=%s", exc)
        info = None

    think = think_option(settings, info)
    if settings.tool_mode is ToolMode.NATIVE:
        strategy: ToolCallingStrategy = NativeToolStrategy(think)
    elif settings.tool_mode is ToolMode.JSON:
        strategy = JsonToolStrategy(think)
    else:
        supports = info.supports_tools if info else None
        strategy = JsonToolStrategy(think) if supports is False else NativeToolStrategy(think)
    logger.info("tool_strategy mode=%s requested=%s capabilities=%s think=%s", strategy.mode,
                settings.tool_mode.value, sorted(info.capabilities) if info and info.capabilities else None, think)
    return strategy
