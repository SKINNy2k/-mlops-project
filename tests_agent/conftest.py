"""Shared fixtures for the agent tests.

The standard suite never contacts a real Ollama or prediction service: both are
replaced by ``httpx.MockTransport`` fakes, or by Role 1's real FastAPI app
running in-process. Tests marked ``live`` run against real services only when
``AGENT_LIVE_TESTS=1`` (see tests_agent/integration/test_live_services.py).
"""

from __future__ import annotations

import httpx
import pytest

from agent.config import AgentSettings
from agent.conversation import ConversationStore
from agent.llm import OllamaClient
from agent.orchestrator import IrisAgent
from agent.services.prediction_client import PredictionClient
from agent.tools import PredictIrisSpeciesTool, ToolRegistry
from tests_agent.fakes import FakeOllama, FakePredictionAPI


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "live: needs a running Ollama and prediction API (AGENT_LIVE_TESTS=1)")


@pytest.fixture
def settings() -> AgentSettings:
    return AgentSettings(
        ollama_base_url="http://ollama.test:11434",
        ollama_model="qwen3:1.7b",
        prediction_api_url="http://iris-api.test",
    )


@pytest.fixture
def make_agent(settings: AgentSettings):
    """Build an ``IrisAgent`` wired to fakes (or to a supplied HTTP client)."""

    def _make(
        ollama: FakeOllama,
        prediction: FakePredictionAPI | None = None,
        *,
        prediction_http: httpx.Client | None = None,
        agent_settings: AgentSettings | None = None,
    ) -> IrisAgent:
        s = agent_settings or settings
        llm = OllamaClient(s, http_client=httpx.Client(base_url=s.ollama_base_url, transport=httpx.MockTransport(ollama)))
        http = prediction_http or httpx.Client(
            base_url=s.prediction_api_url, transport=httpx.MockTransport(prediction or FakePredictionAPI())
        )
        client = PredictionClient(s.prediction_api_url, http_client=http)
        store = ConversationStore(max_conversations=s.max_conversations, ttl_seconds=s.conversation_ttl,
                                  max_turns=s.max_history_turns)
        return IrisAgent(s, llm, ToolRegistry([PredictIrisSpeciesTool(client)]), store, prediction_client=client)

    return _make


@pytest.fixture(scope="session")
def iris_api_client():
    """Role 1's real Iris API (app_s2) in-process, with the real trained model."""
    from fastapi.testclient import TestClient

    from app_s2.main import app

    with TestClient(app, base_url="http://iris-api.test") as client:
        yield client
