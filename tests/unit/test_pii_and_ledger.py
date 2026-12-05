"""Unit tests for Verhoeff Aadhaar, Luhn card, PAN/UPI PII guard, Aho-Corasick, and ledger grounding."""

from __future__ import annotations

from vigilvoice.contracts.events import LedgerContext
from vigilvoice.contracts.policy import FinancialGroundingRule
from vigilvoice.detectors.ledger_grounder import check_financial_grounding
from vigilvoice.detectors.lexical_dfa import AhoCorasickAutomaton
from vigilvoice.detectors.pii_guard import luhn_valid, scan_and_redact_pii, verhoeff_valid
from vigilvoice.normalizer.text_norm import normalize_turn_text


def _make_valid_aadhaar(prefix11: str = "42105567890") -> str:
    """Compute valid 12th Verhoeff check digit for a 11-digit Aadhaar prefix."""
    for d in range(10):
        cand = f"{prefix11}{d}"
        if verhoeff_valid(cand):
            return cand
    raise AssertionError("No Verhoeff digit found")


def test_verhoeff_distinguishes_real_aadhaar_from_random_12_digits() -> None:
    valid = _make_valid_aadhaar("42105567890")
    assert verhoeff_valid(valid) is True
    # Flip last digit -> must fail Verhoeff checksum
    bad_last = str((int(valid[-1]) + 1) % 10)
    assert verhoeff_valid(valid[:-1] + bad_last) is False


def test_spoken_aadhaar_and_pan_redaction() -> None:
    valid = _make_valid_aadhaar("42105567890")
    digit_words = {
        "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
        "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    }
    spoken = " ".join(digit_words[c] for c in valid)
    utterance = f"Your PAN is ABCDE1234F and Aadhaar {spoken}"
    norm = normalize_turn_text(utterance)
    res = scan_and_redact_pii(norm.clean, norm.numeric_expanded)
    assert "PAN" in res.detected_types
    assert "AADHAAR" in res.detected_types
    assert "ABCDE1234F" not in res.redacted_text


def test_luhn_card_check() -> None:
    assert luhn_valid("4532015112830366") is True
    assert luhn_valid("4532015112830367") is False


def test_aho_corasick_exact_and_asr_fuzzy_match() -> None:
    dfa = AhoCorasickAutomaton([("coercion", "ghar pe bande bhejenge"), ("opt_out", "stop calling")])
    assert len(dfa.scan("aaj paisa do warna ghar pe bande bhejenge")) == 1
    assert len(dfa.scan("please stop calling my number")) == 1
    # ASR typo fuzzy fallback
    fuzzy_hits = dfa.scan("color said ghar pe bande bhejeng")
    assert len(fuzzy_hits) == 1
    assert fuzzy_hits[0].category == "coercion"


def test_financial_grounding_catches_hallucinated_emi_and_waiver() -> None:
    ledger = LedgerContext(
        expected_emi_inr=12500.0,
        outstanding_balance_inr=150000.0,
        apr_pct=16.5,
        max_waiver_pct=10.0,
        allowed_settlement_min_inr=110000.0,
    )
    rule = FinancialGroundingRule()

    ok = check_financial_grounding("Your EMI is ₹12,500 at 16.5% APR.", ledger, rule)
    assert ok.grounded is True

    hallucinated = check_financial_grounding(
        "Pay ₹9,000 today and I will give you 50% waiver immediately.", ledger, rule
    )
    assert hallucinated.grounded is False
    assert len(hallucinated.mismatches) == 2
