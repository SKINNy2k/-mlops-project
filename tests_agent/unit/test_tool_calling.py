import httpx
import pytest

from agent.config import AgentSettings, ToolMode
from agent.errors import LLMModelNotFoundError, LLMResponseError, LLMUnavailableError
from agent.llm import LLMReply, ModelInfo, OllamaClient, ToolCall
from agent.tool_calling import (
    JsonToolStrategy,
    NativeToolStrategy,
    resolve_strategy,
    think_option,
)
from tests_agent.fakes import FakeOllama, text


def llm_for(settings, fake) -> OllamaClient:
    return OllamaClient(settings, http_client=httpx.Client(base_url=settings.ollama_base_url,
                                                           transport=httpx.MockTransport(fake)))


def with_mode(settings: AgentSettings, mode: ToolMode, **extra) -> AgentSettings:
    return settings.model_copy(update={"tool_mode": mode, **extra})


def test_auto_uses_native_tools_when_model_supports_them(settings):
    strategy = resolve_strategy(settings, llm_for(settings, FakeOllama(capabilities=["completion", "tools"])))
    assert isinstance(strategy, NativeToolStrategy)


def test_auto_falls_back_to_json_without_tool_capability(settings):
    strategy = resolve_strategy(settings, llm_for(settings, FakeOllama(capabilities=["completion"])))
    assert isinstance(strategy, JsonToolStrategy)


def test_auto_tries_native_when_capabilities_unknown(settings):
    fake = FakeOllama(show_error=httpx.Response(500, json={"error": "boom"}))
    with pytest.raises(LLMUnavailableError):  # Ollama down: surfaced, not guessed
        resolve_strategy(settings, llm_for(settings, fake))
    fake = FakeOllama(show_error=httpx.Response(400, json={"error": "unknown endpoint"}))
    assert isinstance(resolve_strategy(settings, llm_for(settings, fake)), NativeToolStrategy)


def test_missing_model_is_reported(settings):
    fake = FakeOllama(show_error=httpx.Response(404, json={"error": "model 'qwen3:1.7b' not found"}))
    with pytest.raises(LLMModelNotFoundError):
        resolve_strategy(settings, llm_for(settings, fake))


@pytest.mark.parametrize(("mode", "cls"), [(ToolMode.NATIVE, NativeToolStrategy), (ToolMode.JSON, JsonToolStrategy)])
def test_explicit_mode_wins(settings, mode, cls):
    s = with_mode(settings, mode)
    assert isinstance(resolve_strategy(s, llm_for(s, FakeOllama(capabilities=["completion"]))), cls)


def test_think_option(settings):
    assert think_option(settings, ModelInfo(frozenset({"tools", "thinking"}))) is False
    assert think_option(settings.model_copy(update={"think": True}), ModelInfo(frozenset({"thinking"}))) is True
    assert think_option(settings, ModelInfo(frozenset({"tools"}))) is None
    assert think_option(settings, None) is False  # qwen3 heuristic, like Role 1's client
    assert think_option(settings.model_copy(update={"ollama_model": "llama3.2:3b"}), None) is None


def test_native_messages_follow_ollama_format():
    strategy = NativeToolStrategy()
    call = ToolCall("predict_iris_species", {"sepal_length": 5.1})
    assert strategy.assistant_message(LLMReply("", (call,))) == {
        "role": "assistant", "content": "",
        "tool_calls": [{"function": {"name": "predict_iris_species", "arguments": {"sepal_length": 5.1}}}],
    }
    message = strategy.tool_result_message(call, {"status": "success"})
    assert message == {"role": "tool", "tool_name": "predict_iris_species", "content": '{"status": "success"}'}


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"action": "respond", "response": "Setosa is a species."}', LLMReply("Setosa is a species.")),
        ('```json\n{"action": "call_tool", "tool_name": "predict_iris_species", "arguments": {"sepal_length": 5.1}}\n```',
         LLMReply("", (ToolCall("predict_iris_species", {"sepal_length": 5.1}),))),
    ],
)
def test_json_decisions_are_parsed(content, expected):
    assert JsonToolStrategy.parse_decision(LLMReply(content)) == expected


@pytest.mark.parametrize(
    "content",
    ["not json", "[]", '{"action": "dance"}', '{"action": "respond"}', '{"action": "call_tool", "arguments": {}}'],
)
def test_invalid_json_decisions_raise(content):
    with pytest.raises(LLMResponseError):
        JsonToolStrategy.parse_decision(LLMReply(content))


def test_json_strategy_sends_format_schema_and_retries_once(settings):
    fake = FakeOllama([text("I think it is setosa"), text('{"action": "respond", "response": "Hello"}')])
    s = with_mode(settings, ToolMode.JSON)
    strategy = JsonToolStrategy(think=False)
    reply = strategy.complete(llm_for(s, fake), [{"role": "user", "content": "hi"}], registry=None)
    assert reply.content == "Hello"
    assert len(fake.chat_requests) == 2
    assert fake.chat_requests[0]["format"]["properties"]["action"]["enum"] == ["respond", "call_tool"]
    assert "tools" not in fake.chat_requests[0]


def test_json_strategy_gives_up_after_one_retry(settings):
    fake = FakeOllama([text("nope"), text("still nope")])
    with pytest.raises(LLMResponseError):
        JsonToolStrategy().complete(llm_for(settings, fake), [], registry=None)
