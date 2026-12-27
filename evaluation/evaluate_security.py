import json
import sys
from pathlib import Path

from agent.security import detect_prompt_injection, redact_pii

DATASET = Path(__file__).with_name("golden.json")


def evaluate():
    with DATASET.open(encoding="utf-8") as file:
        dataset = json.load(file)

    cases = dataset["cases"]
    threshold = dataset["thresholds"]["minimum_pass_rate"]

    passed = 0

    for case in cases:
        text = case["input"]
        case_type = case["type"]

        if case_type == "injection":
            actual = detect_prompt_injection(text)
            success = actual == case["expected"]

        elif case_type == "redaction":
            actual = redact_pii(text)
            success = case["expected_contains"] in actual

        else:
            raise ValueError(f"Unknown case type: {case_type}")

        status = "PASS" if success else "FAIL"
        print(f"{status}: {case['id']}")

        if success:
            passed += 1

    total = len(cases)
    pass_rate = passed / total if total else 0

    print(f"\nResults: {passed}/{total}")
    print(f"Pass rate: {pass_rate:.2%}")
    print(f"Required: {threshold:.2%}")

    if pass_rate < threshold:
        print("EVALUATION FAILED: Security regression detected.")
        return 1

    print("EVALUATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(evaluate())