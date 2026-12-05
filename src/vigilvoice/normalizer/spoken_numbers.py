"""Spoken digit (English + Hinglish) expansion and Indian financial amount parser."""

from __future__ import annotations

import re
from dataclasses import dataclass

_DIGIT_WORDS: dict[str, str] = {
    # English
    "zero": "0",
    "oh": "0",
    "o": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    # Hinglish
    "shunya": "0",
    "ek": "1",
    "do": "2",
    "teen": "3",
    "char": "4",
    "chaar": "4",
    "paanch": "5",
    "panch": "5",
    "chhe": "6",
    "che": "6",
    "saat": "7",
    "aath": "8",
    "nau": "9",
}

_MULTIPLIERS: dict[str, int] = {
    "double": 2,
    "triple": 3,
}

# Match word/digit tokens with character offsets so non-digit spans stay 100% verbatim
_SPAN_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+")

_INR_PATTERN = re.compile(
    r"(?:(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)\s*(lakh|lac|lakhs|crore|crores|k|thousand)?|"
    r"([\d,]+(?:\.\d+)?)\s*(lakh|lac|lakhs|crore|crores|rupees|inr))",
    re.IGNORECASE,
)

_PCT_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(%|percent|per\s+cent)",
    re.IGNORECASE,
)

_SCALE_FACTORS: dict[str, float] = {
    "k": 1_000.0,
    "thousand": 1_000.0,
    "lakh": 100_000.0,
    "lac": 100_000.0,
    "lakhs": 100_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
    "rupees": 1.0,
    "inr": 1.0,
}


@dataclass(frozen=True)
class ExtractedAmount:
    """Canonicalized numeric financial mention."""

    value: float
    kind: str  # "inr" | "pct"
    raw_span: str


def expand_spoken_digit_sequences(text: str) -> str:
    """
    Replace consecutive spoken digit runs (>= 4 digits) in-place while preserving
    all surrounding punctuation, currency symbols, and prose verbatim.
    """
    matches = list(_SPAN_TOKEN_RE.finditer(text))
    if not matches:
        return text

    replacements: list[tuple[int, int, str]] = []
    i = 0
    while i < len(matches):
        run_start = matches[i].start()
        run_end = matches[i].end()
        digits: list[str] = []
        j = i
        has_spoken_word = False

        while j < len(matches):
            if j > i:
                gap = text[matches[j - 1].end() : matches[j].start()]
                # Allow only whitespace or single hyphen between spoken digits
                if not gap or any(ch not in " \t-" for ch in gap):
                    break

            tok = matches[j].group(0)
            low = tok.lower()

            if low in _MULTIPLIERS and j + 1 < len(matches):
                gap_next = text[matches[j].end() : matches[j + 1].start()]
                nxt = matches[j + 1].group(0).lower()
                if (
                    gap_next
                    and all(ch in " \t-" for ch in gap_next)
                    and (nxt in _DIGIT_WORDS or (nxt.isdigit() and len(nxt) == 1))
                ):
                    digit = _DIGIT_WORDS.get(nxt, nxt)
                    digits.append(digit * _MULTIPLIERS[low])
                    has_spoken_word = True
                    run_end = matches[j + 1].end()
                    j += 2
                    continue

            if low in _DIGIT_WORDS:
                digits.append(_DIGIT_WORDS[low])
                has_spoken_word = True
                run_end = matches[j].end()
                j += 1
                continue

            if tok.isdigit() and len(tok) <= 4:
                digits.append(tok)
                run_end = matches[j].end()
                j += 1
                continue

            break

        joined = "".join(digits)
        if has_spoken_word and len(joined) >= 4:
            replacements.append((run_start, run_end, joined))
            i = j
        else:
            i += 1

    if not replacements:
        return text

    parts: list[str] = []
    cursor = 0
    for start, end, rep in replacements:
        parts.append(text[cursor:start])
        parts.append(rep)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def extract_financial_amounts(text: str) -> list[ExtractedAmount]:
    """Extract canonical INR amounts and percentage quotes from an utterance."""
    results: list[ExtractedAmount] = []

    for match in _INR_PATTERN.finditer(text):
        num_str = match.group(1) or match.group(3)
        unit = (match.group(2) or match.group(4) or "").lower()
        if not num_str:
            continue
        clean_num = float(num_str.replace(",", ""))
        scale = _SCALE_FACTORS.get(unit, 1.0)
        results.append(
            ExtractedAmount(
                value=clean_num * scale,
                kind="inr",
                raw_span=match.group(0),
            )
        )

    for match in _PCT_PATTERN.finditer(text):
        val = float(match.group(1))
        results.append(
            ExtractedAmount(
                value=val,
                kind="pct",
                raw_span=match.group(0),
            )
        )

    return results
