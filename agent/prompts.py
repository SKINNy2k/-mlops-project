"""Prompt text and deterministic reply templates.

Templates are used whenever the reply must not depend on the LLM: missing or
invalid measurements, prediction-service failures, and as a safe fallback when
the LLM's explanation does not match the real prediction.
"""

from __future__ import annotations

import json
from collections.abc import Iterable

from agent.domain import field_label
from agent.schemas import PredictionResult

SYSTEM_PROMPT = """\
You are the Iris Classification Assistant of the AI381 MLOps team project.

You handle two kinds of requests:
1. Predicting the species of ONE specific iris flower (setosa, versicolor or virginica).
   You MUST use the predict_iris_species tool for this. It calls the team's deployed
   machine-learning model. Never state a predicted species for the user's flower without the tool.
2. General questions about iris flowers, the Iris dataset, its four measurements, or how the
   classifier works. Answer these directly and briefly, WITHOUT calling any tool.

Tool rules:
- Call the tool only when the user wants a prediction for a specific flower AND has written all four
  measurements in this conversation: sepal length, sepal width, petal length, petal width.
- Use only numbers the user actually wrote. Never invent, estimate or reuse example values.
  If any measurement is missing, do NOT call the tool; ask the user for the missing measurements.
- Four unnamed numbers are in this order: sepal length, sepal width, petal length, petal width.
- Measurements are in centimetres. Convert millimetres to centimetres (divide by 10).

Explaining a result:
- Report the species (class_name) and class number exactly as the tool returned them.
- The API returns only the class label. It returns no probability, confidence score or feature
  importance. Never state percentages or probabilities. Never say that a measurement helped, caused
  or drove this prediction, even if it seems obvious. If asked why, say that the model is a
  logistic-regression classifier (with feature scaling) trained on these four measurements of the
  Iris dataset, that the API gives no per-prediction explanation, and that you can only describe
  general patterns of the dataset, as facts about the dataset and not as the reason for this
  prediction (for example, in the Iris dataset setosa flowers have much smaller petals).
- A prediction is a model estimate, not a guaranteed botanical identification. Mention the notes the
  tool returns, such as values outside the training range.
- If the tool reports an error, say that no prediction is available. Never make one up.

Keep answers short and clear, and speak to the user directly as "you". Answer in the user's language.\
"""

JSON_MODE_INSTRUCTIONS = """\

You cannot call functions natively. Reply ONLY with one JSON object, in one of these forms:
{{"action": "respond", "response": "<your answer to the user>"}}
{{"action": "call_tool", "tool_name": "<tool name>", "arguments": {{<tool arguments>}}}}

Available tools (JSON schema of the arguments):
{tools}\
"""

JSON_DECISION_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["respond", "call_tool"]},
        "response": {"type": "string"},
        "tool_name": {"type": "string"},
        "arguments": {"type": "object"},
    },
    "required": ["action"],
}

JSON_RETRY_MESSAGE = (
    "Your previous reply was not a valid JSON object in the required format. "
    'Reply again with {"action": "respond", ...} or {"action": "call_tool", ...} only.'
)


def system_prompt(json_mode: bool, tool_specs: Iterable[dict]) -> str:
    """System prompt for native tool calling, or for the JSON fallback."""
    if not json_mode:
        return SYSTEM_PROMPT
    tools = [
        {"name": s["function"]["name"], "description": s["function"]["description"],
         "parameters": s["function"]["parameters"]}
        for s in tool_specs
    ]
    return SYSTEM_PROMPT + JSON_MODE_INSTRUCTIONS.format(tools=json.dumps(tools, indent=2))


def json_tool_result_message(tool_name: str, payload: dict) -> str:
    """How a tool result is shown to the model in JSON-fallback mode."""
    return (
        f"TOOL RESULT from {tool_name} (real response of the prediction API):\n"
        f"{json.dumps(payload)}\n"
        'Now answer the user. Reply with {"action": "respond", "response": "..."}.'
    )


def prediction_explanation(result: PredictionResult) -> str:
    """Deterministic, fully grounded explanation of a real prediction."""
    measurements = ", ".join(f"{field_label(k)} {v:g} cm" for k, v in result.input.items())
    lines = [
        f"The model predicts Iris {result.class_name} (class {result.prediction}) for the flower with "
        f"{measurements}.",
        "This comes from the team's logistic-regression model behind the /predict API. It is a model "
        "estimate, not a guaranteed identification, and the API returns no probability or confidence score.",
    ]
    lines.extend(note for note in result.limitations if "outside the range" in note)
    return " ".join(lines)
