import pytest

from agent.guards import ATTRIBUTION_NOTE, is_unsupported_attribution, remove_unsupported_attribution

# The answer qwen3:1.7b gave in the live demo on 2026-12-27.
LIVE_ANSWER = (
    "The model is a logistic-regression classifier trained on the Iris dataset, and it uses the four measurements "
    "(sepal length, sepal width, petal length, and petal width) to make predictions. The model does not provide "
    "explanations for individual features, but it generally separates the species based on these measurements. "
    "In this case, the petal width was very small, which helped the model distinguish setosa from the other two species."
)


def test_live_answer_loses_only_the_invented_reason():
    cleaned, removed = remove_unsupported_attribution(LIVE_ANSWER)
    assert removed
    assert "helped the model" not in cleaned
    assert cleaned.startswith("The model is a logistic-regression classifier")
    assert "does not provide explanations for individual features" in cleaned
    assert cleaned.endswith(ATTRIBUTION_NOTE)


@pytest.mark.parametrize(
    "sentence",
    [
        "In this case, the petal width was very small, which helped the model distinguish setosa.",
        "The model predicted setosa because the petal length is short.",
        "Petal width was the key factor in this prediction.",
        "The short sepals led the classifier to choose versicolor.",
        "It chose setosa because the petal width is tiny.",
    ],
)
def test_attribution_sentences_are_detected(sentence):
    assert is_unsupported_attribution(sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        "A sepal is the outer part of the flower; petals are the inner, coloured parts.",
        "The model predicts Iris setosa (class 0) for sepal length 5.1 cm and petal width 0.2 cm.",
        "In the Iris dataset, setosa flowers have much smaller petals than the other two species.",
        "The model uses the four measurements: sepal length, sepal width, petal length and petal width.",
    ],
)
def test_ordinary_sentences_are_kept(sentence):
    assert not is_unsupported_attribution(sentence)
    assert remove_unsupported_attribution(sentence) == (sentence, False)
