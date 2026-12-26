import json

import httpx
import pytest

from agent.domain import IrisFeatures
from agent.errors import (
    PredictionEndpointNotFoundError,
    PredictionInvalidResponseError,
    PredictionRequestRejectedError,
    PredictionServiceError,
    PredictionServiceTimeoutError,
    PredictionServiceUnavailableError,
)
from agent.observability import set_request_id
from agent.services.prediction_client import PredictionClient
from tests_agent.fakes import SETOSA, FakePredictionAPI


def client_for(handler) -> PredictionClient:
    http = httpx.Client(base_url="http://iris-api.test", transport=httpx.MockTransport(handler))
    return PredictionClient("http://iris-api.test", http_client=http)


def test_sends_exact_api_fields_and_validates_response():
    api = FakePredictionAPI()
    result = client_for(api).predict(IrisFeatures(**SETOSA))
    assert api.predict_calls == [SETOSA]
    assert api.requests[0].method == "POST"
    assert (result.prediction, result.class_name) == (0, "setosa")


def test_forwards_request_id_header():
    api = FakePredictionAPI()
    set_request_id("demo-request-1")
    client_for(api).predict(IrisFeatures(**SETOSA))
    assert api.requests[0].headers["X-Request-ID"] == "demo-request-1"


@pytest.mark.parametrize("status", [400, 422])
def test_rejected_request_reports_field_errors_without_echoing_input(status):
    detail = [{"type": "greater_than", "loc": ["body", "petal_length"], "msg": "Input should be greater than 0",
               "input": -1.4}]
    api = FakePredictionAPI(httpx.Response(status, json={"detail": detail}))
    with pytest.raises(PredictionRequestRejectedError) as excinfo:
        client_for(api).predict(IrisFeatures(**SETOSA))
    assert excinfo.value.field_errors == ["petal_length: Input should be greater than 0"]
    assert "-1.4" not in excinfo.value.user_message
    assert "No prediction was made" in excinfo.value.user_message


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(404, json={"detail": "Not Found"}), PredictionEndpointNotFoundError),
        (httpx.Response(500, json={"detail": "Prediction failed: boom"}), PredictionServiceError),
        (httpx.Response(503, text="Service Unavailable"), PredictionServiceError),
        (httpx.Response(200, text="<html>not json</html>"), PredictionInvalidResponseError),
        (httpx.Response(200, json={"prediction": 0}), PredictionInvalidResponseError),             # no class_name
        (httpx.Response(200, json={"prediction": "0", "class_name": "setosa"}), PredictionInvalidResponseError),
        (httpx.Response(200, json={"prediction": True, "class_name": "setosa"}), PredictionInvalidResponseError),
        (httpx.Response(200, json={"prediction": 0, "class_name": " "}), PredictionInvalidResponseError),
        (httpx.Response(200, json=[0, "setosa"]), PredictionInvalidResponseError),
        (httpx.ConnectError("connection refused"), PredictionServiceUnavailableError),
        (httpx.ConnectTimeout("connect timeout"), PredictionServiceUnavailableError),
        (httpx.ReadTimeout("read timeout"), PredictionServiceTimeoutError),
    ],
)
def test_failures_are_mapped_to_typed_errors(response, error):
    with pytest.raises(error) as excinfo:
        client_for(FakePredictionAPI(response)).predict(IrisFeatures(**SETOSA))
    # Internal detail stays in the exception text, never in the user message.
    assert "boom" not in excinfo.value.user_message
    assert "iris-api.test" not in excinfo.value.user_message


def test_health_returns_body():
    assert client_for(FakePredictionAPI()).health() == {"status": "healthy", "model_loaded": True}


def test_payload_is_json_serialisable_floats():
    api = FakePredictionAPI()
    client_for(api).predict(IrisFeatures(sepal_length=5, sepal_width=3.5, petal_length=1.4, petal_width=0.2))
    assert json.loads(api.requests[0].content)["sepal_length"] == 5.0
