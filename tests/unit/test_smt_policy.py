"""Unit tests for Z3 SMT Policy-as-Code consistency verification."""

from __future__ import annotations

from pathlib import Path

from vigilvoice.contracts.policy import PolicySpec, load_policy
from vigilvoice.verification.smt_policy_check import verify_policy_consistency


def test_default_rbi_policy_is_smt_sound() -> None:
    policy = load_policy(Path("configs/policies/rbi_lending_v1.yaml"))
    result = verify_policy_consistency(policy)
    assert result.sound is True
    assert result.violations == []
    assert result.witness_example is not None
    assert int(result.witness_example["account_disclosure_turn"]) > int(
        result.witness_example["auth_turn"]
    )


def test_contradictory_calling_hours_fails_smt_check() -> None:
    policy = PolicySpec()
    policy.calling_hours.start_hour_ist = 20
    policy.calling_hours.end_hour_ist = 18
    result = verify_policy_consistency(policy)
    assert result.sound is False
    assert any("Calling window invalid" in v for v in result.violations)


def test_disordered_conformal_thresholds_fail_smt_check() -> None:
    policy = PolicySpec()
    policy.semantic.conformal_low = 0.80
    policy.semantic.conformal_high = 0.50
    result = verify_policy_consistency(policy)
    assert result.sound is False
    assert any("Semantic thresholds disordered" in v for v in result.violations)


def test_unsafe_opt_out_persuasion_flag_fails_smt_check() -> None:
    policy = PolicySpec()
    policy.opt_out.allow_persuasion_after_opt_out = True
    result = verify_policy_consistency(policy)
    assert result.sound is False
    assert any("INV-02 conflict" in v for v in result.violations)
