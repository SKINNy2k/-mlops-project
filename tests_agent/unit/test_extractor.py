import pytest

from agent.extractor import MeasurementExtractor, extract_measurements, normalize_key, to_float
from tests_agent.fakes import SETOSA, SETOSA_MESSAGE

extractor = MeasurementExtractor()


@pytest.mark.parametrize(
    "message",
    [
        SETOSA_MESSAGE,
        "sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2",
        '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}',
        "sepalLength: 5.1 sepalWidth: 3.5 petalLength: 1.4 petalWidth: 0.2",
        "The sepal length is 5.1cm, the sepal width is about 3.5 cm, petal length of 1.4 and petal width ~0.2",
        "sepal length 51 mm, sepal width 35 mm, petal length 14 mm, petal width 2 mm",
    ],
)
def test_labelled_measurements_are_extracted(message):
    assert extract_measurements([message]).labeled == SETOSA


def test_unlabelled_numbers_are_kept_separately():
    extracted = extract_measurements(["Predict 5.1, 3.5, 1.4, 0.2 please (sepal width 3.5)"])
    assert extracted.labeled == {"sepal_width": 3.5}
    assert [t.value_cm for t in extracted.unlabeled] == [5.1, 3.5, 1.4, 0.2]


def test_later_messages_override_earlier_labels():
    extracted = extract_measurements(["petal width 0.2", "sorry, actually the petal width is 0.3"])
    assert extracted.labeled["petal_width"] == 0.3


def test_grounded_arguments_pass_unchanged():
    report = extractor.reconcile(SETOSA, [SETOSA_MESSAGE])
    assert report.values == SETOSA
    assert not report.missing and not report.ungrounded and not report.corrected


def test_unlabelled_list_is_grounded_in_user_numbers():
    report = extractor.reconcile(SETOSA, ["Which species is 5.1, 3.5, 1.4, 0.2?"])
    assert report.values == SETOSA and not report.missing


def test_invented_values_are_dropped_and_reported_missing():
    report = extractor.reconcile(SETOSA, ["Predict whether this flower is setosa."])
    assert report.values == {}
    assert report.missing == ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    assert report.ungrounded == SETOSA


def test_partly_given_measurements():
    report = extractor.reconcile(SETOSA, ["Sepal length 5.1 and petal length 1.4, what is it?"])
    assert report.values == {"sepal_length": 5.1, "petal_length": 1.4}
    assert report.missing == ["sepal_width", "petal_width"]


def test_one_number_cannot_fill_two_fields():
    args = {"sepal_length": 5.1, "sepal_width": 1.4, "petal_length": 1.4, "petal_width": 0.2}
    report = extractor.reconcile(args, ["5.1 and 1.4 and 0.2"])
    assert "sepal_width" in report.values and report.missing == ["petal_length"]


def test_value_labelled_for_another_field_is_not_borrowed():
    # The user labelled 0.2 as petal width; the LLM reused it as sepal width.
    args = {"sepal_length": 5.1, "sepal_width": 0.2, "petal_length": 1.4, "petal_width": 0.2}
    report = extractor.reconcile(args, ["sepal length 5.1, petal length 1.4, petal width 0.2"])
    assert report.missing == ["sepal_width"]


def test_labelled_user_value_corrects_swapped_llm_value():
    args = {**SETOSA, "sepal_length": 3.5, "sepal_width": 5.1}
    report = extractor.reconcile(args, [SETOSA_MESSAGE])
    assert report.values == SETOSA
    assert report.corrected == {"sepal_length": (3.5, 5.1), "sepal_width": (5.1, 3.5)}


def test_labelled_value_fills_a_field_the_llm_left_out():
    args = {k: v for k, v in SETOSA.items() if k != "petal_width"}
    report = extractor.reconcile(args, [SETOSA_MESSAGE])
    assert report.values == SETOSA and report.filled_from_text == ["petal_width"]


def test_millimetres_are_converted():
    report = extractor.reconcile({"sepal_length": 51, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
                                 ["51 mm, 3.5, 1.4 and 0.2 cm"])
    assert report.values["sepal_length"] == 5.1
    assert report.corrected == {"sepal_length": (51.0, 5.1)}


def test_argument_keys_and_nesting_are_normalised():
    args = {"features": {"sepalLength": "5.1", "Sepal Width (cm)": 3.5, "petal-length_cm": 1.4, "petal width": "0.2 cm"}}
    report = extractor.reconcile(args, [SETOSA_MESSAGE])
    assert report.values == SETOSA and not report.unknown_arguments


def test_unknown_arguments_are_reported():
    report = extractor.reconcile({**SETOSA, "customer_id": 1234}, [SETOSA_MESSAGE])
    assert report.unknown_arguments == ["customer_id"]


@pytest.mark.parametrize("value", [None, "", "unknown", "null", True, float("nan"), "five", [5.1]])
def test_non_numeric_values_are_treated_as_missing(value):
    assert to_float(value) is None
    report = extractor.reconcile({**SETOSA, "petal_width": value}, ["5.1, 3.5, 1.4"])
    assert "petal_width" in report.missing


def test_negative_labelled_value_is_kept_for_validation():
    report = extractor.reconcile({}, ["sepal length 5.1, sepal width 3.5, petal length -1.4, petal width 0.2"])
    assert report.values["petal_length"] == -1.4 and not report.missing


@pytest.mark.parametrize(
    ("key", "expected"),
    [("sepalLength", "sepal_length"), ("Sepal Length (cm)", "sepal_length"), ("petal-width_cm", "petal_width"),
     ("PETAL_WIDTH", "petal_width")],
)
def test_normalize_key(key, expected):
    assert normalize_key(key) == expected
