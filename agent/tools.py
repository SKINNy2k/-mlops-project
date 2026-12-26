"""Tools the LLM can call, and the registry that exposes them to Ollama.

``predict_iris_species`` is the only tool. Its JSON parameter schema is
generated from Role 1's ``IrisFeatures`` model, and its execution sends a real
HTTP request to the existing ``POST /predict`` endpoint.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import ValidationError

from agent.domain import (
    FEATURE_FIELDS,
    IrisFeatures,
    field_description,
    field_label,
    limitations_for,
)
from agent.errors import ErrorCode, PredictionServiceError
from agent.extractor import MeasurementExtractor
from agent.schemas import PredictionResult, ToolCallStatus
from agent.services.prediction_client import PredictionClient

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolContext:
    """What a tool may know about the conversation: only the user's own messages."""

    user_texts: Sequence[str]


@dataclass
class ToolOutcome:
    """Result of running a tool. ``payload`` is what the LLM sees as the tool result."""

    status: ToolCallStatus
    payload: dict[str, Any]
    api_called: bool = False
    prediction: PredictionResult | None = None
    validated_input: dict[str, float] | None = None
    missing_fields: list[str] = field(default_factory=list)
    invalid_fields: dict[str, str] = field(default_factory=dict)
    provided: dict[str, float] = field(default_factory=dict)
    error_code: str | None = None
    user_message: str | None = None


class Tool(Protocol):
    name: str
    description: str

    @property
    def parameters(self) -> dict[str, Any]: ...

    def run(self, arguments: Mapping[str, Any], context: ToolContext) -> ToolOutcome: ...


def _schema_from_api_model() -> dict[str, Any]:
    """Tool parameter schema derived from ``IrisFeatures.model_json_schema()``."""
    source = IrisFeatures.model_json_schema()
    properties: dict[str, Any] = {}
    for name, spec in source.get("properties", {}).items():
        prop = {k: v for k, v in spec.items() if k != "title"}
        prop["description"] = field_description(name)
        properties[name] = prop
    return {
        "type": "object",
        "properties": properties,
        "required": list(source.get("required", [])),
        "additionalProperties": source.get("additionalProperties", False),
    }


class PredictIrisSpeciesTool:
    """Classify one flower by calling the existing ``/predict`` API."""

    name = "predict_iris_species"
    description = (
        "Predict the species (setosa, versicolor or virginica) of ONE specific iris flower by calling the "
        "team's deployed machine-learning model. Call this only when the user asks for a prediction or "
        "classification of a specific flower AND has given all four measurements in centimetres "
        "(sepal length, sepal width, petal length, petal width). Never guess or invent measurements."
    )

    def __init__(self, client: PredictionClient, extractor: MeasurementExtractor | None = None) -> None:
        self._client = client
        self._extractor = extractor or MeasurementExtractor(FEATURE_FIELDS)
        self._parameters = _schema_from_api_model()

    @property
    def parameters(self) -> dict[str, Any]:
        return self._parameters

    def run(self, arguments: Mapping[str, Any], context: ToolContext) -> ToolOutcome:
        report = self._extractor.reconcile(arguments, context.user_texts)
        if report.ungrounded:
            logger.warning("tool_arguments_not_in_user_text fields=%s", sorted(report.ungrounded))
        if report.corrected:
            logger.info("tool_arguments_corrected_from_user_text fields=%s", sorted(report.corrected))
        if report.unknown_arguments:
            logger.info("tool_arguments_ignored names=%s", report.unknown_arguments)

        if report.missing:
            labels = [field_label(n) for n in report.missing]
            return ToolOutcome(
                status=ToolCallStatus.NEEDS_INPUT,
                payload={
                    "status": "needs_input",
                    "missing_fields": report.missing,
                    "message": "Ask the user for these measurements in centimetres. Do not guess them.",
                },
                missing_fields=report.missing,
                provided=report.values,
                error_code=ErrorCode.MISSING_INFORMATION.value,
                user_message=_missing_message(labels, report.values),
            )

        try:
            features = IrisFeatures.model_validate(report.values)
        except ValidationError as exc:
            invalid = {
                str(err["loc"][0]) if err["loc"] else "input": _friendly_validation(err) for err in exc.errors()
            }
            return ToolOutcome(
                status=ToolCallStatus.INVALID_INPUT,
                payload={"status": "invalid_input", "invalid_fields": invalid},
                invalid_fields=invalid,
                provided=report.values,
                error_code=ErrorCode.INVALID_INPUT.value,
                user_message=_invalid_message(invalid),
            )

        sent = features.model_dump()
        started = time.perf_counter()
        try:
            response = self._client.predict(features)
        except PredictionServiceError as exc:
            logger.error("prediction_tool_failed code=%s detail=%s duration_ms=%d",
                         exc.code.value, exc, (time.perf_counter() - started) * 1000)
            return ToolOutcome(
                status=ToolCallStatus.SERVICE_ERROR,
                payload={"status": "error", "error_code": exc.code.value,
                         "message": "The prediction service failed. No prediction is available."},
                api_called=True,
                validated_input=sent,
                error_code=exc.code.value,
                user_message=exc.user_message,
            )

        result = PredictionResult(
            prediction=response.prediction,
            class_name=response.class_name,
            input=sent,
            limitations=limitations_for(sent),
        )
        return ToolOutcome(
            status=ToolCallStatus.SUCCESS,
            payload={
                "status": "success",
                "source": "POST /predict",
                "prediction": result.prediction,
                "class_name": result.class_name,
                "input_cm": sent,
                "notes": result.limitations,
            },
            api_called=True,
            prediction=result,
            validated_input=sent,
        )


def _friendly_validation(error: Mapping[str, Any]) -> str:
    kind = error.get("type", "")
    if kind == "greater_than":
        return "must be greater than 0"
    if kind in {"finite_number", "float_parsing", "float_type"}:
        return "must be a finite number"
    if kind == "missing":
        return "is required"
    return str(error.get("msg", "is not valid"))


def _format_values(values: Mapping[str, float]) -> str:
    return ", ".join(f"{field_label(k)} {v:g} cm" for k, v in values.items())


def _missing_message(missing_labels: Sequence[str], provided: Mapping[str, float]) -> str:
    text = (
        "I can classify the flower once I have all four measurements in centimetres "
        "(sepal length, sepal width, petal length and petal width). "
        f"Still missing: {', '.join(missing_labels)}."
    )
    if provided:
        text += f" So far I have: {_format_values(provided)}."
    return text + " I won't guess missing values."


def _invalid_message(invalid: Mapping[str, str]) -> str:
    problems = "; ".join(f"{field_label(k)} {v}" for k, v in invalid.items())
    return f"I can't send these measurements to the model: {problems}. Please send corrected values in centimetres."


class ToolRegistry:
    """Name -> tool lookup plus the Ollama ``tools`` specification."""

    def __init__(self, tools: Sequence[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def __iter__(self):
        return iter(self._tools.values())

    def ollama_specs(self) -> list[dict[str, Any]]:
        """The list passed as ``tools`` to Ollama's ``/api/chat``."""
        return [
            {"type": "function",
             "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in self._tools.values()
        ]
