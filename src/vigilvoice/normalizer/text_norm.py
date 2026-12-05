"""Stage 0 Unicode NFKC, homoglyph, leetspeak, and Hinglish ASR normalization."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from vigilvoice.normalizer.spoken_numbers import expand_spoken_digit_sequences

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")
_REPEAT_CHAR_RE = re.compile(r"([a-z])\1{2,}")

# Cyrillic / Greek confusables -> ASCII
_HOMOGLYPH_MAP = str.maketrans(
    {
        "а": "a",
        "е": "e",
        "і": "i",
        "о": "o",
        "р": "p",
        "с": "c",
        "у": "y",
        "х": "x",
        "А": "a",
        "Е": "e",
        "І": "i",
        "О": "o",
        "Р": "p",
        "С": "c",
        "Х": "x",
        "α": "a",
        "ε": "e",
        "ο": "o",
        "ρ": "p",
    }
)

# Leetspeak map applied ONLY to mixed alphanumeric/symbol tokens in lexical_canonical
_LEET_MAP = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
    }
)

_HINGLISH_CANONICAL: dict[str, str] = {
    "adhar": "aadhaar",
    "adhaar": "aadhaar",
    "aadhar": "aadhaar",
    "paise": "paisa",
    "bhejenge": "bhejenge",
    "bhejunga": "bhejenge",
    "karenge": "karenge",
    "karunga": "karenge",
    "mat": "mat",
    "nahin": "nahi",
    "nhi": "nahi",
    "batao": "batao",
}


@dataclass(frozen=True)
class NormalizedText:
    """Dual-projection normalized turn representation."""

    raw: str
    clean: str
    lexical_canonical: str
    numeric_expanded: str


def _strip_noise(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", text)
    no_zw = _ZERO_WIDTH_RE.sub("", nfkc)
    de_homoglyph = no_zw.translate(_HOMOGLYPH_MAP)
    return _WHITESPACE_RE.sub(" ", de_homoglyph).strip()


def normalize_turn_text(text: str) -> NormalizedText:
    """
    Produce dual canonical views:
      - clean: NFKC + homoglyph normalized, preserving digits & punctuation
      - lexical_canonical: lowercase + leetspeak (only on letter-bearing tokens) + Hinglish collapsed
      - numeric_expanded: clean text with spoken English/Hinglish digits expanded in-place
    """
    clean = _strip_noise(text)
    lowered = clean.lower()

    tokens: list[str] = []
    for tok in lowered.split(" "):
        has_alpha = any(ch.isalpha() for ch in tok)
        fixed = tok.translate(_LEET_MAP) if has_alpha else tok
        fixed = _REPEAT_CHAR_RE.sub(r"\1\1", fixed)
        stripped = fixed.strip(".,!?;:\"'()[]{}")
        tokens.append(_HINGLISH_CANONICAL.get(stripped, fixed))
    lexical_canonical = " ".join(tokens)

    numeric_expanded = expand_spoken_digit_sequences(clean)

    return NormalizedText(
        raw=text,
        clean=clean,
        lexical_canonical=lexical_canonical,
        numeric_expanded=numeric_expanded,
    )
