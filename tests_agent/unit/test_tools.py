import httpx
import pytest

from agent.domain import FEATURE_FIELDS, TRAINING_RANGES, IrisFeatures, limitations_for
from agent.schemas import ToolCallStatus
from agent.services.prediction_client import PredictionClient
from agent.tools import PredictIrisSpeciesTool, ToolContext, ToolRegistry
from tests_agent.fakes import SETOSA, SETOSA_MESSAGE, FakePredictionAPI


def make_tool(api: FakePredictionAPI) -> PredictIrisSpeciesTool:
    http = httpx.Client(base_url="http://iris-api.test", transport=httpx.MockTransport(api))
    return PredictIrisSpeciesTool(PredictionClient("http://iris-api.test", http_client=http))


def test_parameter_schema_is_derived_from_role1_schema():
    schema = make_tool(FakePredictionAPI()).parameters
    source = IrisFeatures.model_json_schema()
    assert list(schema["properties"]) == list(source["properties"]) == list(FEATURE_FIELDS)
    assert schema["required"] == source["required"]
    assert schema["additionalProperties"] is False
    for prop in schema["properties"].values():
        assert prop["type"] == "number" and prop["exclusiveMinimum"] == 0
        assert "centimetres" in prop["description"]


def test_registry_produces_ollama_tool_spec():
    registry = ToolRegistry([make_tool(FakePredictionAPI())])
    (spec,) = registry.ollama_specs()
    assert spec["type"] == "function"
    assert spec["function"]["name"] == "predict_iris_species"
    assert spec["function"]["parameters"]["required"] == list(FEATURE_FIELDS)
    assert registry.get("unknown") is None


def test_success_calls_the_api_once_with_grounded_values():
    api = FakePredictionAPI()
    outcome = make_tool(api).run(SETOSA, ToolContext([SETOSA_MESSAGE]))
    assert outcome.status is ToolCallStatus.SUCCESS and outcome.api_called
    assert api.predict_calls == [SETOSA]
    assert outcome.prediction.class_name == "setosa" and outcome.prediction.prediction == 0
    assert outcome.payload["class_name"] == "setosa" and outcome.payload["source"] == "POST /predict"


def test_missing_measurements_never_reach_the_api():
    api = FakePredictionAPI()
    outcome = make_tool(api).run(SETOSA, ToolContext(["Predict whether this customer will churn."]))
    assert outcome.status is ToolCallStatus.NEEDS_INPUT
    assert not outcome.api_called and api.predict_calls == []
    assert outcome.missing_fields == list(FEATURE_FIELDS)
    assert "Still missing" in outcome.user_message and "won't guess" in outcome.user_message


@pytest.mark.parametrize("bad", ["0", "-1.4"])
def test_invalid_values_are_rejected_by_role1_schema(bad):
    api = FakePredictionAPI()
    message = f"sepal length 5.1, sepal width 3.5, petal length {bad}, petal width 0.2"
    outcome = make_tool(api).run({}, ToolContext([message]))
    assert outcome.status is ToolCallStatus.INVALID_INPUT
    assert outcome.invalid_fields == {"petal_length": "must be greater than 0"}
    assert api.predict_calls == []
    assert "petal length must be greater than 0" in outcome.user_message


def test_service_failure_returns_no_prediction():
    api = FakePredictionAPI(httpx.ConnectError("refused"))
    outcome = make_tool(api).run(SETOSA, ToolContext([SETOSA_MESSAGE]))
    assert outcome.status is ToolCallStatus.SERVICE_ERROR
    assert outcome.prediction is None and outcome.api_called
    assert outcome.error_code == "prediction_service_unavailable"
    assert "No prediction was made" in outcome.user_message


def test_out_of_range_inputs_add_a_limitation():
    notes = limitations_for({"sepal_length": 9.5, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2})
    assert any("Sepal length 9.5 cm is outside the range" in n for n in notes)
    assert not any("outside" in n for n in limitations_for(SETOSA))


def test_training_ranges_match_the_iris_dataset():
    datasets = pytest.importorskip("sklearn.datasets")
    data = datasets.load_iris().data
    for index, name in enumerate(FEATURE_FIELDS):
        assert TRAINING_RANGES[name] == (pytest.approx(data[:, index].min()), pytest.approx(data[:, index].max()))
