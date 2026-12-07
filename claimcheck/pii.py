"""Step 2: mask personal data BEFORE any text is sent to an LLM.

Health bills contain names, phone numbers and ID numbers. Sending them to a third-party
API is a privacy risk, so we replace them with placeholders like [PHONE]. The bill items
and amounts, which we actually need, are left untouched.
"""
import re
from dataclasses import dataclass, field

# Order matters: more specific patterns first.
PATTERNS: dict[str, re.Pattern] = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    # Hospital patient IDs such as "UHID843053", "UHID: 843053", "MRN 12345"
    "PATIENT_ID": re.compile(r"\b(?:UHID|MRN|IP\s?No)[:.\s-]*[A-Z0-9/-]*\d[A-Z0-9/-]*", re.IGNORECASE),
    "PAN": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    # Aadhaar: 12 digits, often written in groups of 4
    "AADHAAR": re.compile(r"(?<![\d.,])\d{4}[ -]?\d{4}[ -]?\d{4}(?![\d.,])"),
    # Indian mobile: optional +91, then 10 digits starting with 6-9
    "PHONE": re.compile(r"(?<![\d.,])(?:\+91[ -]?)?[6-9]\d{9}(?![\d.,])"),
}
# Text following labels like "Patient:" up to the next label or line end
NAME_AFTER_LABEL = re.compile(
    r"(?P<label>(?:Patient(?: Name)?|Name|Attendant|Guardian)\s*:\s*)"
    r"(?P<name>[A-Za-z.' ]{2,60}?)(?=\s{2,}|\s+[A-Z][a-z]+\s*:|$)",
    re.MULTILINE,
)


@dataclass
class MaskResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)


def mask_pii(text: str) -> MaskResult:
    counts: dict[str, int] = {}
    for label, pattern in PATTERNS.items():
        text, n = pattern.subn(f"[{label}]", text)
        if n:
            counts[label] = n
    text, n = NAME_AFTER_LABEL.subn(lambda m: m.group("label") + "[NAME]", text)
    if n:
        counts["NAME"] = n
    return MaskResult(text=text, counts=counts)
