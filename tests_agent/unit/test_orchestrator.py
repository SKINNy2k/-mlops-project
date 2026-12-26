"""Agent behaviour for the brief's scenarios A-E and failure handling (Ollama and /predict mocked)."""

import json

import httpx

from agent.config import ToolMode
from agent.schemas import ToolCallStatus
from tests_agent.fakes import (
    SETOSA,
    SETOSA_MESSAGE,
    VIRGINICA,
    VIRGINICA_MESSAGE,
    FakeOllama,
    FakePredictionAPI,
    text,
    tool_call,
)


def test_agent_initialises_lazily_and_picks_native_mode(make_agent):
    fake = FakeOllama([text("Hi! Ask me about iris flowers.")])
    agent = make_agent(fake)
    assert agent.tool_mode is None and fake.paths == []  # no network at construction
    response = agent.chat("Hello")
    assert response.tool_mode == "native" and fake.paths == ["/api/show", "/api/chat"]
    assert response.llm_model == "qwen3:1.7b"


def test_a_prediction_request_calls_the_real_tool_and_explains(make_agent):
    fake = FakeOllama([
        tool_call(**SETOSA),
        text("The model predicts Iris setosa (class 0). This is a model estimate, not a certainty."),
    ])
    api = FakePredictionAPI()
    response = make_agent(fake, api).chat(SETOSA_MESSAGE)

    assert response.tool_called and response.tool_name == "predict_iris_species"
    assert api.predict_calls == [SETOSA]
    assert response.prediction.class_name == "setosa" and response.prediction.prediction == 0
    assert response.tool_calls[0].status is ToolCallStatus.SUCCESS and response.tool_calls[0].api_called
    assert "setosa" in response.response and response.error is None

    first, second = fake.chat_requests
    assert first["tools"][0]["function"]["name"] == "predict_iris_species"
    assert first["think"] is False
    assert first["messages"][0]["role"] == "system"
    assert first["messages"][-1] == {"role": "user", "content": SETOSA_MESSAGE}
    tool_message = second["messages"][-1]
    assert tool_message["role"] == "tool" and tool_message["tool_name"] == "predict_iris_species"
    assert json.loads(tool_message["content"])["class_name"] == "setosa"


def test_b_general_question_is_answered_without_the_tool(make_agent):
    fake = FakeOllama([text("Iris setosa is one of the three species in the Iris dataset.")])
    api = FakePredictionAPI()
    response = make_agent(fake, api).chat("What is Iris setosa?")
    assert not response.tool_called and response.tool_calls == []
    assert response.prediction is None and api.requests == []
    assert "setosa" in response.response


def test_c_missing_information_when_llm_asks_itself(make_agent):
    fake = FakeOllama([text("Please give me the sepal length, sepal width, petal length and petal width.")])
    api = FakePredictionAPI()
    response = make_agent(fake, api).chat("Predict which species this flower is.")
    assert not response.tool_called and api.requests == [] and response.prediction is None


def test_c_missing_information_when_llm_invents_values(make_agent):
    fake = FakeOllama([tool_call(**SETOSA)])  # values the user never gave
    api = FakePredictionAPI()
    response = make_agent(fake, api).chat("Predict which species this flower is.")
    assert response.tool_called and api.requests == []
    assert response.tool_calls[0].status is ToolCallStatus.NEEDS_INPUT
    assert not response.tool_calls[0].api_called
    assert response.missing_fields == ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    assert response.error.code == "missing_information" and response.prediction is None
    assert len(fake.chat_requests) == 1  # deterministic question, no second LLM call


def test_c_then_user_supplies_values_in_follow_up(make_agent):
    fake = FakeOllama([
        text("Please send the four measurements."),
        tool_call(**SETOSA),
        text("It is Iris setosa (class 0), according to the model."),
    ])
    api = FakePredictionAPI()
    agent = make_agent(fake, api)
    first = agent.chat("Classify my flower")
    second = agent.chat("5.1, 3.5, 1.4, 0.2", conversation_id=first.conversation_id)
    assert second.prediction.class_name == "setosa" and api.predict_calls == [SETOSA]


def test_d_follow_up_sees_the_previous_tool_result(make_agent):
    fake = FakeOllama([
        tool_call(**VIRGINICA),
        text("The model predicts Iris virginica (class 2)."),
        text("The API returns only the class label, so I cannot say which measurement mattered most."),
    ])
    agent = make_agent(fake, FakePredictionAPI())
    first = agent.chat(VIRGINICA_MESSAGE)
    follow_up = agent.chat("Why did the model classify it as virginica?", conversation_id=first.conversation_id)

    assert follow_up.conversation_id == first.conversation_id
    assert not follow_up.tool_called and follow_up.prediction is None
    history = fake.chat_requests[2]["messages"]
    roles = [m["role"] for m in history]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert json.loads(history[3]["content"])["class_name"] == "virginica"


def test_e_prediction_service_down_gives_no_prediction(make_agent):
    fake = FakeOllama([tool_call(**SETOSA)])
    api = FakePredictionAPI(httpx.ConnectError("connection refused"))
    response = make_agent(fake, api).chat(SETOSA_MESSAGE)
    assert response.prediction is None
    assert response.error.code == "prediction_service_unavailable"
    assert response.tool_calls[0].status is ToolCallStatus.SERVICE_ERROR and response.tool_calls[0].api_called
    assert "unavailable" in response.response and "No prediction was made" in response.response
    for name in ("setosa", "versicolor", "virginica"):
        assert name not in response.response.lower()
    assert len(fake.chat_requests) == 1  # the LLM gets no chance to improvise a prediction


def test_prediction_api_http_errors_are_reported(make_agent):
    for status, code in [(500, "prediction_service_error"), (404, "prediction_endpoint_not_found"),
                         (422, "prediction_request_rejected")]:
        fake = FakeOllama([tool_call(**SETOSA)])
        response = make_agent(fake, FakePredictionAPI(httpx.Response(status, json={"detail": []}))).chat(SETOSA_MESSAGE)
        assert response.error.code == code and response.prediction is None


def test_invalid_prediction_response_is_not_reported(make_agent):
    fake = FakeOllama([tool_call(**SETOSA)])
    api = FakePredictionAPI(httpx.Response(200, json={"prediction": "setosa"}))
    response = make_agent(fake, api).chat(SETOSA_MESSAGE)
    assert response.error.code == "prediction_invalid_response" and response.prediction is None


def test_invalid_measurement_values_are_rejected_before_the_api(make_agent):
    fake = FakeOllama([tool_call(sepal_length=5.1, sepal_width=3.5, petal_length=0, petal_width=0.2)])
    api = FakePredictionAPI()
    response = make_agent(fake, api).chat("sepal length 5.1, sepal width 3.5, petal length 0, petal width 0.2")
    assert response.error.code == "invalid_input" and api.requests == []
    assert "greater than 0" in response.response


def test_unsupported_tool_is_reported_back_to_the_llm(make_agent):
    fake = FakeOllama([tool_call(name="lookup_customer", customer_id=1234), text("I can only classify iris flowers.")])
    response = make_agent(fake).chat("Check customer 1234")
    assert response.tool_calls[0].status is ToolCallStatus.UNSUPPORTED_TOOL
    assert not response.tool_calls[0].api_called
    feedback = json.loads(fake.chat_requests[1]["messages"][-1]["content"])
    assert feedback["error_code"] == "unsupported_tool" and "predict_iris_species" in feedback["message"]
    assert response.response == "I can only classify iris flowers."


def test_malformed_tool_arguments_are_reported_back_to_the_llm(make_agent):
    fake = FakeOllama([tool_call(arguments="{broken"), tool_call(**SETOSA), text("Iris setosa (class 0).")])
    response = make_agent(fake).chat(SETOSA_MESSAGE)
    assert [r.status for r in response.tool_calls] == [ToolCallStatus.INVALID_ARGUMENTS, ToolCallStatus.SUCCESS]
    assert response.prediction.class_name == "setosa"


def test_round_limit_stops_endless_tool_calls(make_agent, settings):
    agent_settings = settings.model_copy(update={"max_tool_rounds": 2})
    fake = FakeOllama([tool_call(name="nope"), tool_call(name="nope")])
    response = make_agent(fake, agent_settings=agent_settings).chat("hi")
    assert response.error.code == "tool_round_limit" and len(fake.chat_requests) == 2


def test_explanation_is_replaced_when_it_contradicts_the_prediction(make_agent):
    fake = FakeOllama([tool_call(**SETOSA), text("This flower is definitely Iris versicolor.")])
    response = make_agent(fake).chat(SETOSA_MESSAGE)
    assert response.response.startswith("The model predicts Iris setosa (class 0)")


def test_explanation_with_invented_probability_is_replaced(make_agent):
    fake = FakeOllama([tool_call(**SETOSA), text("Iris setosa with 97% probability.")])
    response = make_agent(fake).chat(SETOSA_MESSAGE)
    assert "%" not in response.response and "setosa" in response.response


def test_ollama_unavailable_is_reported(make_agent):
    fake = FakeOllama(show_error=httpx.ConnectError("refused"))
    response = make_agent(fake).chat(SETOSA_MESSAGE)
    assert response.error.code == "llm_unavailable" and response.prediction is None
    assert "language model service is not reachable" in response.response


def test_ollama_timeout_is_reported(make_agent):
    fake = FakeOllama([httpx.ReadTimeout("slow")])
    response = make_agent(fake).chat("What is a sepal?")
    assert response.error.code == "llm_timeout"


def test_invalid_llm_response_is_reported(make_agent):
    fake = FakeOllama([httpx.Response(200, text="garbage")])
    response = make_agent(fake).chat("What is a sepal?")
    assert response.error.code == "llm_invalid_response"


def test_llm_failure_after_a_real_prediction_still_returns_it(make_agent):
    fake = FakeOllama([tool_call(**SETOSA), httpx.ReadTimeout("slow")])
    response = make_agent(fake).chat(SETOSA_MESSAGE)
    assert response.prediction.class_name == "setosa" and response.error is None
    assert response.response.startswith("The model predicts Iris setosa")


def test_auto_mode_switches_to_json_when_native_tools_are_rejected(make_agent):
    fake = FakeOllama(
        [httpx.Response(400, json={"error": "model does not support tools"}),
         text(json.dumps({"action": "call_tool", "tool_name": "predict_iris_species", "arguments": SETOSA})),
         text(json.dumps({"action": "respond", "response": "The model says Iris setosa (class 0)."}))],
        show_error=httpx.Response(400, json={"error": "unsupported"}),  # capabilities unknown -> try native
    )
    agent = make_agent(fake)
    response = agent.chat(SETOSA_MESSAGE)
    assert response.tool_mode == "json" and agent.tool_mode == "json"
    assert response.prediction.class_name == "setosa"
    assert "format" in fake.chat_requests[1] and "tools" not in fake.chat_requests[1]
    assert fake.chat_requests[2]["messages"][-1]["role"] == "user"  # tool result as text in JSON mode


def test_json_mode_end_to_end(make_agent, settings):
    agent_settings = settings.model_copy(update={"tool_mode": ToolMode.JSON})
    fake = FakeOllama([
        text(json.dumps({"action": "respond", "response": "A sepal is the outer part of the flower."})),
    ])
    response = make_agent(fake, agent_settings=agent_settings).chat("What is a sepal?")
    assert response.tool_mode == "json" and not response.tool_called
    assert "Reply ONLY with one JSON object" in fake.chat_requests[0]["messages"][0]["content"]


def test_think_option_is_dropped_if_ollama_rejects_it(make_agent):
    fake = FakeOllama([httpx.Response(400, json={"error": "model does not support thinking"}), text("Hello")])
    response = make_agent(fake).chat("Hi")
    assert response.response == "Hello"
    assert fake.chat_requests[0]["think"] is False and "think" not in fake.chat_requests[1]


def test_dependency_status(make_agent):
    assert make_agent(FakeOllama()).dependency_status()["status"] == "ok"
    report = make_agent(FakeOllama(models=["llama3.2:3b"]),
                        FakePredictionAPI()).dependency_status()
    assert report["ollama"]["status"] == "model_missing" and report["status"] == "degraded"
    report = make_agent(FakeOllama(tags_error=httpx.ConnectError("x"))).dependency_status()
    assert report["ollama"]["status"] == "llm_unavailable"


def test_d_follow_up_drops_an_invented_reason(make_agent):
    fake = FakeOllama([
        tool_call(**SETOSA),
        text("The model predicts Iris setosa (class 0)."),
        text("The model uses all four measurements. In this case, the petal width was very small, "
             "which helped the model distinguish setosa."),
    ])
    agent = make_agent(fake)
    first = agent.chat(SETOSA_MESSAGE)
    follow_up = agent.chat("Why did it choose setosa?", conversation_id=first.conversation_id)
    assert "helped the model" not in follow_up.response
    assert follow_up.response.startswith("The model uses all four measurements.")
    assert "does not say which measurement mattered" in follow_up.response


def test_prediction_explanation_drops_an_invented_reason_but_keeps_the_class(make_agent):
    fake = FakeOllama([tool_call(**SETOSA),
                       text("The model predicts Iris setosa (class 0). It chose setosa because the petal width is tiny.")])
    response = make_agent(fake).chat(SETOSA_MESSAGE)
    assert response.response.startswith("The model predicts Iris setosa (class 0).")
    assert "because the petal width" not in response.response


def test_general_chat_without_a_prediction_is_not_changed(make_agent):
    answer = "Petal width helps the model tell species apart, because setosa petals are small."
    response = make_agent(FakeOllama([text(answer)])).chat("How does the model tell species apart?")
    assert response.response == answer
