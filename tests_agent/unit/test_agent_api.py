import httpx
import pytest
from fastapi.testclient import TestClient

from agent.main import create_app
from tests_agent.fakes import SETOSA, SETOSA_MESSAGE, FakeOllama, FakePredictionAPI, text, tool_call


@pytest.fixture
def client_for(make_agent):
    def _client(ollama: FakeOllama, prediction: FakePredictionAPI | None = None) -> TestClient:
        return TestClient(create_app(agent=make_agent(ollama, prediction)), raise_server_exceptions=False)
    return _client


def test_chat_returns_structured_prediction(client_for):
    client = client_for(FakeOllama([tool_call(**SETOSA), text("The model predicts Iris setosa (class 0).")]))
    response = client.post("/agent/chat", json={"message": SETOSA_MESSAGE})
    assert response.status_code == 200
    body = response.json()
    assert set(body) >= {"conversation_id", "response", "tool_called", "tool_name", "tool_calls",
                         "prediction", "missing_fields", "error", "tool_mode", "llm_model"}
    assert body["tool_called"] is True and body["tool_name"] == "predict_iris_species"
    assert body["prediction"]["class_name"] == "setosa" and body["error"] is None
    assert response.headers["X-Request-ID"]


def test_general_question(client_for):
    client = client_for(FakeOllama([text("Churn means customers leaving; this assistant classifies iris flowers.")]))
    body = client.post("/agent/chat", json={"message": "What does customer churn mean?"}).json()
    assert body["tool_called"] is False and body["prediction"] is None


def test_prediction_outage_is_a_handled_answer(client_for):
    client = client_for(FakeOllama([tool_call(**SETOSA)]), FakePredictionAPI(httpx.ConnectError("refused")))
    response = client.post("/agent/chat", json={"message": SETOSA_MESSAGE})
    assert response.status_code == 200
    assert response.json()["error"]["code"] == "prediction_service_unavailable"
    assert response.json()["prediction"] is None


@pytest.mark.parametrize(
    ("ollama", "status", "code"),
    [
        (FakeOllama(show_error=httpx.ConnectError("refused")), 503, "llm_unavailable"),
        (FakeOllama([httpx.ReadTimeout("slow")]), 504, "llm_timeout"),
        (FakeOllama([httpx.Response(200, text="garbage")]), 502, "llm_invalid_response"),
        (FakeOllama(show_error=httpx.Response(404, json={"error": "model 'qwen3:1.7b' not found"})), 503,
         "llm_model_not_found"),
    ],
)
def test_llm_failures_use_http_error_status(client_for, ollama, status, code):
    response = client_for(ollama).post("/agent/chat", json={"message": "What is a sepal?"})
    assert response.status_code == status
    body = response.json()
    assert body["error"]["code"] == code and body["prediction"] is None
    assert "ollama.test" not in response.text  # no internal URLs leak


@pytest.mark.parametrize("payload", [{}, {"message": ""}, {"message": "   "}, {"message": "hi", "extra": 1},
                                     {"message": "hi", "conversation_id": "bad id!"}])
def test_invalid_requests_are_rejected(client_for, payload):
    assert client_for(FakeOllama()).post("/agent/chat", json=payload).status_code == 422


def test_too_long_message_is_rejected(client_for):
    assert client_for(FakeOllama()).post("/agent/chat", json={"message": "x" * 2001}).status_code == 422


def test_unexpected_error_returns_generic_500(client_for, monkeypatch):
    client = client_for(FakeOllama())
    monkeypatch.setattr(client.app.state.agent, "chat", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("secret")))
    response = client.post("/agent/chat", json={"message": "hi"})
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error" and "secret" not in response.text


def test_health_does_not_call_dependencies(client_for):
    fake = FakeOllama()
    response = client_for(fake).get("/health")
    assert response.status_code == 200 and response.json()["status"] == "healthy"
    assert fake.paths == []


def test_dependency_health(client_for):
    ok = client_for(FakeOllama()).get("/health/dependencies")
    assert ok.status_code == 200 and ok.json()["prediction_api"]["status"] == "ok"
    down = client_for(FakeOllama(), FakePredictionAPI())
    down.app.state.agent.prediction_client._http = httpx.Client(
        base_url="http://iris-api.test", transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("x"))))
    response = down.get("/health/dependencies")
    assert response.status_code == 503
    assert response.json()["prediction_api"]["status"] == "prediction_service_unavailable"
    assert "http" not in response.text


def test_tools_endpoint(client_for):
    tools = client_for(FakeOllama()).get("/agent/tools").json()["tools"]
    assert tools[0]["function"]["name"] == "predict_iris_species"


def test_request_id_is_propagated(client_for):
    client = client_for(FakeOllama([text("Hello")]))
    response = client.post("/agent/chat", json={"message": "hi"}, headers={"X-Request-ID": "trace-123"})
    assert response.headers["X-Request-ID"] == "trace-123"


def test_create_app_fails_fast_without_configuration(monkeypatch):
    from agent.config import ConfigurationError

    for name in ("OLLAMA_BASE_URL", "OLLAMA_MODEL", "PREDICTION_API_URL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ConfigurationError):
        create_app()
