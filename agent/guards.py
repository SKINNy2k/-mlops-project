"""Checks on the LLM's wording when it talks about a real prediction.

The prediction API returns only a class label, so nothing the agent says may
claim *why* the model chose it. Small models still write sentences such as
"the petal width was very small, which helped the model distinguish setosa".
:func:`remove_unsupported_attribution` drops those sentences and adds a short
note, so an explanation never presents a guess as the model's reason.
"""

from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_FEATURE = re.compile(r"\b(?:sepal|petal)s?\b", re.IGNORECASE)
_CAUSAL = re.compile(
    r"\b(?:help(?:ed|s)?|caus(?:e|ed|es)|led|leads?|dr(?:ove|ives|iven)|because|due to|contribut\w*|"
    r"influenc\w*|decisive|key factor|most important|main reason|reason)\b",
    re.IGNORECASE,
)
_ABOUT_THE_PREDICTION = re.compile(
    r"\b(?:model|predict\w*|classif\w*|in this case|this flower|for this|"
    r"cho(?:se|ose|sen)|pick(?:ed|s)?|decid\w*|decision|select\w*)\b",
    re.IGNORECASE,
)

ATTRIBUTION_NOTE = (
    "The prediction API returns only the class label, so it does not say which measurement mattered for "
    "this flower. General patterns in the Iris dataset are not the model's reason for one prediction."
)


def is_unsupported_attribution(sentence: str) -> bool:
    """A sentence that names a measurement as the cause of the model's decision."""
    return bool(
        _FEATURE.search(sentence) and _CAUSAL.search(sentence) and _ABOUT_THE_PREDICTION.search(sentence)
    )


def remove_unsupported_attribution(text: str) -> tuple[str, bool]:
    """Drop attribution sentences; return the new text and whether anything was removed."""
    sentences = [s for s in _SENTENCE_END.split(text.strip()) if s]
    kept = [s for s in sentences if not is_unsupported_attribution(s)]
    if len(kept) == len(sentences):
        return text, False
    return " ".join([*kept, ATTRIBUTION_NOTE]), True
