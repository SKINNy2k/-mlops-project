"""Facts about the prediction task that the agent needs.

The feature names, their order and their validation rules come from Role 1's
API schema (``app_s2.schemas.IrisFeatures``), so the agent and the API can
never disagree about what ``/predict`` accepts. Only human-readable text
(labels, descriptions) and dataset facts live here.
"""

from __future__ import annotations

from collections.abc import Mapping

from app_s2.schemas import IrisFeatures, PredictionResponse

__all__ = [
    "FEATURE_FIELDS",
    "REQUIRED_FIELDS",
    "IrisFeatures",
    "PredictionResponse",
    "UNIT",
    "field_label",
    "field_description",
    "limitations_for",
]

UNIT = "cm"

# Field order is the model's input order (see README: Student 1 "Model input order").
FEATURE_FIELDS: tuple[str, ...] = tuple(IrisFeatures.model_fields)
REQUIRED_FIELDS: tuple[str, ...] = tuple(
    name for name, info in IrisFeatures.model_fields.items() if info.is_required()
)

_DESCRIPTIONS: dict[str, str] = {
    "sepal_length": "Sepal length of the flower in centimetres (a number greater than 0).",
    "sepal_width": "Sepal width of the flower in centimetres (a number greater than 0).",
    "petal_length": "Petal length of the flower in centimetres (a number greater than 0).",
    "petal_width": "Petal width of the flower in centimetres (a number greater than 0).",
}

# Minimum and maximum of each feature in the 150-flower scikit-learn Iris
# dataset used by Student 1's train.py (checked by a unit test against
# sklearn.datasets.load_iris). Values outside these ranges are extrapolation.
TRAINING_RANGES: dict[str, tuple[float, float]] = {
    "sepal_length": (4.3, 7.9),
    "sepal_width": (2.0, 4.4),
    "petal_length": (1.0, 6.9),
    "petal_width": (0.1, 2.5),
}

GENERAL_LIMITATIONS: tuple[str, ...] = (
    "This is a model prediction from a logistic-regression classifier trained on the Iris dataset, "
    "not a guaranteed botanical identification.",
    "The prediction API returns only the class label: no probability, confidence score or feature importance.",
)


def field_label(name: str) -> str:
    """Human-readable label, e.g. ``sepal_length`` -> ``sepal length``."""
    return name.replace("_", " ")


def field_description(name: str) -> str:
    """Tool-parameter description for a feature (falls back to the label)."""
    return _DESCRIPTIONS.get(name, f"{field_label(name).capitalize()}.")


def limitations_for(values: Mapping[str, float]) -> list[str]:
    """Limitations that apply to one prediction, based only on known facts."""
    notes = list(GENERAL_LIMITATIONS)
    for name, value in values.items():
        bounds = TRAINING_RANGES.get(name)
        if bounds and not bounds[0] <= value <= bounds[1]:
            notes.append(
                f"{field_label(name).capitalize()} {value:g} {UNIT} is outside the range seen in the "
                f"training data ({bounds[0]:g}-{bounds[1]:g} {UNIT}), so this prediction is less reliable."
            )
    return notes
