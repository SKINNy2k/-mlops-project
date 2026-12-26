import json

import httpx
import pytest

from agent.errors import (
    LLMModelNotFoundError,
    LLMResponseError,
    LLMThinkingNotSupportedError,
    LLMTimeoutError,
    LLMToolsNotSupportedError,
    LLMUnavailableError,
)
from agent.llm import ModelInfo, OllamaClient, parse_tool_arguments, strip_thinking
from tests_agent.fakes import FakeOllama, text, tool_call


def client_for(settings, handler) -> OllamaClient:
    return OllamaClient(settings, http_client=httpx.Client(base_url=settings.ollama_base_url,
                                                           transport=httpx.MockTransport(handler)))


def test_chat_sends_documented_payload(settings):
    fake = FakeOllama([text("Hello")])
    tools = [{"type": "function", "function": {"name": "t", "description": "d", "parameters": {}}}]
    reply = client_for(settings, fake).chat([{"role": "user", "content": "Hi"}], tools=tools, think=False)
    payload = fake.chat_requests[0]
    assert payload["model"] == "qwen3:1.7b"
    assert payload["stream"] is False
    assert payload["tools"] == tools
    assert payload["think"] is False
    assert payload["options"] == {"temperature": 0.0, "num_ctx": 4096, "num_predict": 512}
    assert reply.content == "Hello" and reply.tool_calls == ()


def test_chat_omits_optional_fields_when_not_given(settings):
    fake = FakeOllama([text("Hello")])
    client_for(settings, fake).chat([{"role": "user", "content": "Hi"}])
    assert {"tools", "think", "format"}.isdisjoint(fake.chat_requests[0])


def test_parses_native_tool_calls(settings):
    fake = FakeOllama([tool_call(sepal_length=5.1, petal_width=0.2)])
    reply = client_for(settings, fake).chat([{"role": "user", "content": "x"}])
    assert len(reply.tool_calls) == 1
    call = reply.tool_calls[0]
    assert call.name == "predict_iris_species"
    assert call.arguments == {"sepal_length": 5.1, "petal_width": 0.2}
    assert call.parse_error is None


def test_parses_string_arguments_and_flags_malformed_ones(settings):
    fake = FakeOllama([tool_call(arguments=json.dumps({"sepal_length": 5.1})), tool_call(arguments="{not json")])
    client = client_for(settings, fake)
    assert client.chat([]).tool_calls[0].arguments == {"sepal_length": 5.1}
    bad = client.chat([]).tool_calls[0]
    assert bad.arguments == {} and bad.parse_error


def test_strips_thinking_blocks():
    assert strip_thinking("<think>internal reasoning</think>\nSetosa is a species.") == "Setosa is a species."


def test_parse_tool_arguments_edge_cases():
    assert parse_tool_arguments(None) == ({}, None)
    assert parse_tool_arguments("") == ({}, None)
    assert parse_tool_arguments([1, 2])[1] is not None


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(200, text="this is not json"),
        httpx.Response(200, json=["not", "an", "object"]),
        httpx.Response(200, json={"done": True}),                                     # no message
        httpx.Response(200, json={"message": {"role": "assistant", "content": ""}}),  # empty reply
        httpx.Response(200, json={"message": {"content": "", "tool_calls": [{"function": {}}]}}),
        httpx.Response(200, json={"error": "something broke"}),
        httpx.Response(400, json={"error": "invalid options"}),
    ],
)
def test_invalid_responses_raise_llm_response_error(settings, reply):
    with pytest.raises(LLMResponseError):
        client_for(settings, FakeOllama([reply])).chat([])


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        (httpx.ConnectError("connection refused"), LLMUnavailableError),
        (httpx.ConnectTimeout("connect timeout"), LLMUnavailableError),
        (httpx.ReadTimeout("read timeout"), LLMTimeoutError),
        (httpx.Response(404, json={"error": "model 'qwen3:1.7b' not found"}), LLMModelNotFoundError),
        (httpx.Response(404, text="404 page not found"), LLMUnavailableError),
        (httpx.Response(400, json={"error": "registry.ollama.ai/library/x does not support tools"}),
         LLMToolsNotSupportedError),
        (httpx.Response(400, json={"error": "\"x\" does not support thinking"}), LLMThinkingNotSupportedError),
        (httpx.Response(500, json={"error": "out of memory"}), LLMUnavailableError),
    ],
)
def test_transport_and_http_errors_are_mapped(settings, failure, error):
    with pytest.raises(error):
        client_for(settings, FakeOllama([failure])).chat([])


def test_list_models_and_model_installed(settings):
    client = client_for(settings, FakeOllama(models=["qwen3:1.7b", "llama3.2:3b"]))
    assert client.list_models() == ["qwen3:1.7b", "llama3.2:3b"]
    assert client.model_installed() is True
    assert client_for(settings, FakeOllama(models=["llama3.2:3b"])).model_installed() is False


def test_show_model_reports_capabilities(settings):
    info = client_for(settings, FakeOllama(capabilities=["completion", "tools"])).show_model()
    assert info.supports_tools is True and info.supports_thinking is False
    legacy = client_for(settings, FakeOllama(capabilities=None)).show_model()
    assert legacy.capabilities is None and legacy.supports_tools is False  # template has no .Tools


def test_model_info_template_fallback():
    assert ModelInfo(capabilities=None, template="{{ if .Tools }}...{{ end }}").supports_tools is True
    assert ModelInfo(capabilities=None).supports_tools is None
