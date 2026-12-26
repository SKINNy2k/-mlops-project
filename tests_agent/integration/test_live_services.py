"""Live integration tests against a real Ollama and the real prediction API.

Skipped unless ``AGENT_LIVE_TESTS=1``. They use the same environment variables
as the agent itself, for example with two port-forwards open:

    kubectl -n llm-infra port-forward svc/ollama 11435:11434
    kubectl -n mlops port-forward svc/iris-api 8000:80

    AGENT_LIVE_TESTS=1 OLLAMA_BASE_URL=http://127.0.0.1:11435 OLLAMA_MODEL=qwen3:1.7b \\
    PREDICTION_API_URL=http://127.0.0.1:8000 python -m pytest -v -m live tests_agent/integration

LLM answers are not fully deterministic, so these tests assert behaviour
(was the tool called, did /predict answer, was a prediction invented) rather
than exact wording.
"""

from __future__ import annotations

import os

import httpx
import pytest

from agent.config import AgentSettings
from agent.domain import IrisFeatures
from agent.orchestrator import IrisAgent
from tests_agent.fakes import SETOSA_MESSAGE, VIRGINICA_MESSAGE

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("AGENT_LIVE_TESTS") != "1", reason="set AGENT_LIVE_TESTS=1 to run live tests"),
]


@pytest.fixture(scope="module")
def live_settings() -> AgentSettings:
    return AgentSettings.from_env()


@pytest.fixture
def agent(live_settings):
    agent = IrisAgent.from_settings(live_settings)
    yield agent
    agent.close()


def test_ollama_is_reachable_and_model_installed(agent):
    assert agent.llm.model_installed(), f"{agent.settings.ollama_model} is not installed on the Ollama server"


def test_prediction_api_is_healthy_and_contract_matches(live_settings, agent):
    assert agent.prediction_client.health() == {"status": "healthy", "model_loaded": True}
    openapi = httpx.get(f"{live_settings.prediction_api_url}/openapi.json", timeout=10).json()
    schema = openapi["components"]["schemas"]["IrisFeatures"]
    assert set(schema["properties"]) == set(IrisFeatures.model_fields)
    assert schema["required"] == list(IrisFeatures.model_fields)


@pytest.mark.parametrize(("message", "expected"), [(SETOSA_MESSAGE, "setosa"), (VIRGINICA_MESSAGE, "virginica")])
def test_real_tool_call_reaches_predict(agent, message, expected):
    response = agent.chat(message)
    assert response.error is None, response.error
    assert response.tool_called, "the LLM did not decide to call the prediction tool"
    assert any(c.api_called for c in response.tool_calls)
    assert response.prediction.class_name == expected
    assert expected in response.response.lower()


def test_general_question_does_not_call_the_tool(agent):
    response = agent.chat("What is the Iris dataset?")
    assert response.error is None
    assert not any(c.api_called for c in response.tool_calls)
    assert response.prediction is None


def test_missing_information_is_requested(agent):
    response = agent.chat("Predict whether this flower is setosa or virginica.")
    assert response.prediction is None
    assert not any(c.api_called for c in response.tool_calls)


def test_prediction_outage_produces_no_prediction(live_settings):
    broken = live_settings.model_copy(update={"prediction_api_url": "http://prediction-api.invalid"})
    agent = IrisAgent.from_settings(broken)
    try:
        response = agent.chat(SETOSA_MESSAGE)
    finally:
        agent.close()
    assert response.prediction is None
    if any(call.api_called for call in response.tool_calls):
        assert response.error.code == "prediction_service_unavailable"


def test_follow_up_question_has_context(agent):
    first = agent.chat(VIRGINICA_MESSAGE)
    follow_up = agent.chat("Why did the model choose that species?", conversation_id=first.conversation_id)
    assert follow_up.error is None and follow_up.response
    assert "%" not in follow_up.response
