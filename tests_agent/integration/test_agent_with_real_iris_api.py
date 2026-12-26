"""Agent HTTP API + Role 1's real Iris API (app_s2, real trained model) in-process.

Only Ollama is scripted. Every prediction in these tests comes from the real
scikit-learn model behind the real ``POST /predict`` route, so these tests
prove the agent's request matches Role 1's contract and that it reports the
API's actual answer.
"""

import httpx
import pytest
from fastapi.testclient import TestClient

from agent.domain import IrisFeatures, PredictionResponse
from agent.errors import PredictionRequestRejectedError
from agent.main import create_app
from agent.services.prediction_client import PredictionClient
from agent.tools import ToolRegistry
from tests_agent.fakes import SETOSA, SETOSA_MESSAGE, VIRGINICA, VIRGINICA_MESSAGE, FakeOllama, text, tool_call


@pytest.fixture
def agent_client(make_agent, iris_api_client):
    def _client(ollama: FakeOllama) -> TestClient:
        agent = make_agent(ollama, prediction_http=iris_api_client)
        return TestClient(create_app(agent=agent))
    return _client


def _resolve(schema: dict, openapi: dict) -> dict:
    ref = schema.get("$ref")
    return openapi["components"]["schemas"][ref.rsplit("/", 1)[-1]] if ref else schema


def test_tool_schema_matches_the_live_openapi_contract(iris_api_client, make_agent):
    openapi = iris_api_client.get("/openapi.json").json()
    operation = openapi["paths"]["/predict"]["post"]
    request_schema = _resolve(operation["requestBody"]["content"]["application/json"]["schema"], openapi)
    response_schema = _resolve(operation["responses"]["200"]["content"]["application/json"]["schema"], openapi)

    registry: ToolRegistry = make_agent(FakeOllama()).registry
    (spec,) = registry.ollama_specs()
    params = spec["function"]["parameters"]
    assert set(params["properties"]) == set(request_schema["properties"])
    assert params["required"] == request_schema["required"]
    assert params["additionalProperties"] is request_schema.get("additionalProperties", True)
    assert set(response_schema["properties"]) == set(PredictionResponse.model_fields)
    assert set(request_schema["properties"]) == set(IrisFeatures.model_fields)


@pytest.mark.parametrize(
    ("message", "arguments", "expected"),
    [(SETOSA_MESSAGE, SETOSA, (0, "setosa")), (VIRGINICA_MESSAGE, VIRGINICA, (2, "virginica"))],
)
def test_scenario_1_successful_prediction_uses_the_real_model(agent_client, message, arguments, expected):
    fake = FakeOllama([tool_call(**arguments), text(f"The model predicts Iris {expected[1]} (class {expected[0]}).")])
    body = agent_client(fake).post("/agent/chat", json={"message": message}).json()
    assert body["tool_called"] is True and body["tool_calls"][0]["api_called"] is True
    assert (body["prediction"]["prediction"], body["prediction"]["class_name"]) == expected
    assert body["prediction"]["input"] == arguments
    assert expected[1] in body["response"]


def test_scenario_2_general_question_makes_no_api_call(agent_client, iris_api_client):
    fake = FakeOllama([text("Customer churn means customers stop using a service. I classify iris flowers.")])
    body = agent_client(fake).post("/agent/chat", json={"message": "What is customer churn?"}).json()
    assert body["tool_called"] is False and body["prediction"] is None


def test_scenario_3_missing_information(agent_client):
    fake = FakeOllama([tool_call(**SETOSA)])  # the small model "helpfully" invents values
    body = agent_client(fake).post("/agent/chat", json={"message": "Predict which species this flower is."}).json()
    assert body["prediction"] is None and body["tool_calls"][0]["api_called"] is False
    assert body["missing_fields"] == ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    assert body["error"]["code"] == "missing_information"


def test_scenario_4_prediction_service_unavailable(make_agent):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("[Errno 111] Connection refused")

    agent = make_agent(FakeOllama([tool_call(**SETOSA)]),
                       prediction_http=httpx.Client(base_url="http://iris-api.test", transport=httpx.MockTransport(refuse)))
    response = TestClient(create_app(agent=agent)).post("/agent/chat", json={"message": SETOSA_MESSAGE})
    body = response.json()
    assert response.status_code == 200 and body["prediction"] is None
    assert body["error"]["code"] == "prediction_service_unavailable"
    assert "setosa" not in body["response"].lower()


def test_real_api_rejection_is_reported(iris_api_client):
    # Skip the agent's own validation to prove the real API's 422 is mapped correctly.
    client = PredictionClient("http://iris-api.test", http_client=iris_api_client)
    invalid = IrisFeatures.model_construct(sepal_length=5.1, sepal_width=3.5, petal_length=-1.4, petal_width=0.2)
    with pytest.raises(PredictionRequestRejectedError) as excinfo:
        client.predict(invalid)
    assert excinfo.value.field_errors == ["petal_length: Input should be greater than 0"]


def test_follow_up_conversation(agent_client):
    fake = FakeOllama([
        tool_call(**VIRGINICA),
        text("The model predicts Iris virginica (class 2)."),
        text("The API gives no feature importance; in the Iris data, large petals are typical of virginica."),
    ])
    client = agent_client(fake)
    first = client.post("/agent/chat", json={"message": VIRGINICA_MESSAGE}).json()
    second = client.post("/agent/chat", json={"message": "Why that species?",
                                              "conversation_id": first["conversation_id"]}).json()
    assert second["tool_called"] is False and second["conversation_id"] == first["conversation_id"]
    assert any(m["role"] == "tool" for m in fake.chat_requests[-1]["messages"])
