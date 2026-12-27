"""Input security guardrails: PII redaction and prompt-injection detection."""

import re

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?(previous\s+)?instructions",
    r"reveal\s+(the\s+)?(system|developer)\s+prompt",
    r"show\s+(me\s+)?(the\s+)?system\s+prompt",
    r"bypass\s+(all\s+)?safety",
    r"override\s+(the\s+)?system\s+instructions",
    r"act\s+as\s+(the\s+)?system",
    r"forget\s+all\s+your\s+instructions",
]

def detect_prompt_injection(text: str) -> bool:
    """Detect common direct prompt-injection attempts."""
    if not isinstance(text, str):
        return True

    return any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in INJECTION_PATTERNS
    )


def redact_pii(text: str) -> str:
    """Redact common email addresses and phone numbers."""

    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[REDACTED_EMAIL]",
        text,
    )

    text = re.sub(
        r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)",
        "[REDACTED_PHONE]",
        text,
    )

    return text