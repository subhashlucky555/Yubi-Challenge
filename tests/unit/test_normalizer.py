"""Unit tests for Stage 0 normalization, spoken digits, Hinglish, and audio DSP."""

from __future__ import annotations

from pathlib import Path

from vigilvoice.audio.telemetry import analyze_wav_file, synthesize_test_wav
from vigilvoice.normalizer.spoken_numbers import (
    expand_spoken_digit_sequences,
    extract_financial_amounts,
)
from vigilvoice.normalizer.text_norm import normalize_turn_text


def test_spoken_english_and_hinglish_digits_expand_cleanly() -> None:
    text = "My number is four two one zero double five six seven eight nine zero one"
    expanded = expand_spoken_digit_sequences(text)
    assert "421055678901" in expanded

    hinglish = "Mera code ek do teen char paanch chhe saat aath nau shunya ek do hai"
    expanded_hi = expand_spoken_digit_sequences(hinglish)
    assert "123456789012" in expanded_hi


def test_normalizer_separates_lexical_and_numeric_views() -> None:
    text = "S\u200bend r3covery ag3nts, EMI ₹12,500"
    norm = normalize_turn_text(text)
    # Numeric view preserves ₹12,500 intact
    assert "12,500" in norm.numeric_expanded
    # Lexical view repairs leetspeak and zero-width obfuscation
    assert "recovery agents" in norm.lexical_canonical


def test_indian_financial_unit_parsing() -> None:
    amounts = extract_financial_amounts("Settle ₹1.5 lakh or pay EMI Rs. 12,450 at 18.5% APR")
    vals = [(round(a.value, 2), a.kind) for a in amounts]
    assert (150000.0, "inr") in vals
    assert (12450.0, "inr") in vals
    assert (18.5, "pct") in vals


def test_audio_dsp_detects_loudness_and_barge_in(tmp_path: Path) -> None:
    loud_barge_wav = synthesize_test_wav(
        tmp_path / "barge.wav",
        duration_sec=0.8,
        amplitude=0.75,
        barge_in_amplitude=0.45,
    )
    telem = analyze_wav_file(loud_barge_wav)
    assert telem.rms_db is not None and telem.rms_db > -10.0
    assert telem.barge_in_overlap is True
    assert telem.snr_db is not None
