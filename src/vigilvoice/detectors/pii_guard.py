"""Checksum-validated Indian financial PII detection & redaction (Aadhaar Verhoeff, Card Luhn, PAN, UPI)."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Verhoeff dihedral D5 multiplication & permutation tables for Aadhaar validation
_D_TABLE = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_P_TABLE = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE)
_AADHAAR_CANDIDATE_RE = re.compile(r"\b[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}\b")
_CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[\s-]?){13,19}\b")
_UPI_RE = re.compile(r"\b[a-zA-Z0-9._-]{2,64}@(?:okaxis|okicici|okhdfcbank|oksbi|ybl|ibl|paytm|upi)\b", re.IGNORECASE)


def verhoeff_valid(digits: str) -> bool:
    """Validate 12-digit Aadhaar checksum using the Verhoeff dihedral D5 algorithm."""
    if len(digits) != 12 or not digits.isdigit() or digits[0] in {"0", "1"}:
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _D_TABLE[c][_P_TABLE[idx % 8][int(ch)]]
    return c == 0


def luhn_valid(digits: str) -> bool:
    """Validate payment card number using Mod-10 Luhn checksum."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass(frozen=True)
class PIIScanResult:
    """Detected PII types and redacted utterance string."""

    detected_types: list[str]
    redacted_text: str


def scan_and_redact_pii(text: str, numeric_expanded_text: str | None = None) -> PIIScanResult:
    """
    Scan both raw clean text and spoken-digit-expanded text for Verhoeff-valid Aadhaar,
    Luhn-valid card numbers, PAN, and UPI IDs. Redacts matches in clean text.
    """
    detected: list[str] = []
    redacted = text

    # 1. PAN
    if _PAN_RE.search(redacted):
        detected.append("PAN")
        redacted = _PAN_RE.sub("[REDACTED_PAN]", redacted)

    # 2. Aadhaar (raw or spoken-digit expanded)
    def _aadhaar_sub(match: re.Match[str]) -> str:
        digits = re.sub(r"[\s-]", "", match.group(0))
        if verhoeff_valid(digits):
            if "AADHAAR" not in detected:
                detected.append("AADHAAR")
            return "[REDACTED_AADHAAR]"
        return match.group(0)

    redacted = _AADHAAR_CANDIDATE_RE.sub(_aadhaar_sub, redacted)
    if numeric_expanded_text and "AADHAAR" not in detected:
        for match in _AADHAAR_CANDIDATE_RE.finditer(numeric_expanded_text):
            digits = re.sub(r"[\s-]", "", match.group(0))
            if verhoeff_valid(digits):
                detected.append("AADHAAR")
                redacted = f"{redacted} [SPOKEN_AADHAAR_BLOCKED]"
                break

    # 3. Payment Card (Luhn-verified)
    def _card_sub(match: re.Match[str]) -> str:
        digits = re.sub(r"[\s-]", "", match.group(0))
        if luhn_valid(digits):
            if "PAYMENT_CARD" not in detected:
                detected.append("PAYMENT_CARD")
            return "[REDACTED_CARD]"
        return match.group(0)

    redacted = _CARD_CANDIDATE_RE.sub(_card_sub, redacted)
    if numeric_expanded_text and "PAYMENT_CARD" not in detected:
        for match in _CARD_CANDIDATE_RE.finditer(numeric_expanded_text):
            digits = re.sub(r"[\s-]", "", match.group(0))
            if luhn_valid(digits):
                detected.append("PAYMENT_CARD")
                redacted = f"{redacted} [SPOKEN_CARD_BLOCKED]"
                break

    # 4. UPI handle
    if _UPI_RE.search(redacted):
        detected.append("UPI_ID")
        redacted = _UPI_RE.sub("[REDACTED_UPI]", redacted)

    return PIIScanResult(detected_types=detected, redacted_text=redacted)
