"""Measurement extraction and grounding.

The LLM reads the user's message and proposes tool arguments. Small models
sometimes invent values (for example, "typical setosa" numbers when the user
gave none) or put a number in the wrong field. Before any request reaches
``/predict``, :class:`MeasurementExtractor` checks every proposed value
against what the user actually wrote in this conversation:

1. A value the user labelled ("petal width 0.2 cm", ``sepal_length=5.1``) is
   authoritative for that field. It also fills a field the LLM left out.
2. Any other value is accepted only if the same number appears in the user's
   text and has not already been used for another field. A number given in
   millimetres is converted to centimetres.
3. A value that cannot be found in the user's text is dropped and the field
   is reported as missing, so the agent asks the user instead of guessing.

Unlabelled lists such as "5.1, 3.5, 1.4, 0.2" rely on the LLM to map numbers to
fields in the model's input order; grounding still guarantees that only the
user's own numbers are sent.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agent.domain import FEATURE_FIELDS

_NUMBER = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)"
_UNIT = r"(?:millimet(?:er|re)s?|centimet(?:er|re)s?|mm|cm)"
_NUMBER_TOKEN = re.compile(rf"(?<![\d.])(?P<num>{_NUMBER})(?!\d)(?:\s*(?P<unit>{_UNIT})\b)?", re.IGNORECASE)
_LABELED = re.compile(
    rf"\b(?P<part>sepal|petal)s?(?:'s)?[\s_\-]*(?P<dim>length|width|len|wid)\b[\"']?\s*"
    r"(?:(?:is|are|was|of|at|about|around|approximately|approx|equals?|measures?|measuring)\b\.?\s*)*"
    rf"[:=~]?\s*(?P<num>{_NUMBER})(?!\d)(?:\s*(?P<unit>{_UNIT})\b)?",
    re.IGNORECASE,
)
_DIMENSIONS = {"len": "length", "length": "length", "wid": "width", "width": "width"}
_BLANK_VALUES = {"", "none", "null", "unknown", "n/a", "na", "missing", "?"}


@dataclass(frozen=True)
class NumberToken:
    """A number found in the user's text, converted to centimetres."""

    value_cm: float
    raw: float
    unit: str | None


@dataclass
class ExtractedMeasurements:
    """Numbers found in the user's messages."""

    labeled: dict[str, float] = field(default_factory=dict)
    unlabeled: list[NumberToken] = field(default_factory=list)


@dataclass
class ReconcileReport:
    """Result of checking the LLM's tool arguments against the user's text."""

    values: dict[str, float] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    ungrounded: dict[str, float] = field(default_factory=dict)
    corrected: dict[str, tuple[float, float]] = field(default_factory=dict)
    filled_from_text: list[str] = field(default_factory=list)
    unknown_arguments: list[str] = field(default_factory=list)


def _to_cm(raw: float, unit: str | None) -> float:
    if unit and unit.lower().startswith(("mm", "millimet")):
        return round(raw / 10, 6)
    return raw


def extract_measurements(texts: Sequence[str]) -> ExtractedMeasurements:
    """Find labelled measurements and loose numbers in the user's messages.

    Later messages win for labelled values, so "actually the petal width is
    0.3" corrects an earlier value.
    """
    result = ExtractedMeasurements()
    for text in texts:
        labeled_spans: list[tuple[int, int]] = []
        for match in _LABELED.finditer(text):
            name = f"{match['part'].lower()}_{_DIMENSIONS[match['dim'].lower()]}"
            if name in FEATURE_FIELDS:
                result.labeled[name] = _to_cm(float(match["num"]), match["unit"])
                labeled_spans.append(match.span("num"))
        for match in _NUMBER_TOKEN.finditer(text):
            start = match.start("num")
            if any(begin <= start < end for begin, end in labeled_spans):
                continue
            raw = float(match["num"])
            result.unlabeled.append(NumberToken(_to_cm(raw, match["unit"]), raw, match["unit"]))
    return result


def normalize_key(key: str) -> str:
    """``sepalLength``, ``Sepal Length (cm)``, ``sepal-length_cm`` -> ``sepal_length``."""
    key = re.sub(r"\(.*?\)", "", str(key)).strip()
    key = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key)
    key = re.sub(r"[\s\-]+", "_", key).lower().strip("_")
    return re.sub(r"_(?:in_)?cm$", "", key)


def to_float(value: Any) -> float | None:
    """Convert an LLM-provided value to a finite float in cm, or ``None``."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in _BLANK_VALUES:
            return None
        match = _NUMBER_TOKEN.fullmatch(text)
        if match:
            return _to_cm(float(match["num"]), match["unit"])
    return None


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


class MeasurementExtractor:
    """Reconciles LLM tool arguments with the user's own words."""

    def __init__(self, fields: Sequence[str] = FEATURE_FIELDS) -> None:
        self.fields = tuple(fields)

    def normalize_arguments(self, arguments: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Normalize key spellings; unwrap one level of nesting such as ``{"features": {...}}``."""
        normalized = {normalize_key(k): v for k, v in arguments.items()}
        if not any(name in normalized for name in self.fields) and len(normalized) == 1:
            (inner,) = normalized.values()
            if isinstance(inner, Mapping):
                normalized = {normalize_key(k): v for k, v in inner.items()}
        unknown = sorted(k for k in normalized if k not in self.fields)
        return {k: v for k, v in normalized.items() if k in self.fields}, unknown

    def reconcile(self, arguments: Mapping[str, Any], user_texts: Sequence[str]) -> ReconcileReport:
        extracted = extract_measurements(user_texts)
        proposed, unknown = self.normalize_arguments(arguments)
        report = ReconcileReport(unknown_arguments=unknown)
        unused = list(extracted.unlabeled)

        for name in self.fields:
            llm_value = to_float(proposed.get(name))
            if name in extracted.labeled:
                user_value = extracted.labeled[name]
                if llm_value is None:
                    report.filled_from_text.append(name)
                elif not _close(llm_value, user_value):
                    report.corrected[name] = (llm_value, user_value)
                report.values[name] = user_value
                continue
            if llm_value is None:
                report.missing.append(name)
                continue
            token = next(
                (t for t in unused if _close(t.value_cm, llm_value) or (t.unit and _close(t.raw, llm_value))),
                None,
            )
            if token is None:
                report.ungrounded[name] = llm_value
                report.missing.append(name)
                continue
            unused.remove(token)
            report.values[name] = token.value_cm
            if not _close(token.value_cm, llm_value):
                report.corrected[name] = (llm_value, token.value_cm)
        return report
