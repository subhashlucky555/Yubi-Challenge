"""Integration tests against held-out adversarial & clean multi-turn evaluation calls."""

from __future__ import annotations

from vigilvoice.benchmark.runner import run_accuracy_and_calibration_eval
from vigilvoice.contracts.policy import load_policy


def test_out_of_sample_adversarial_evaluation_meets_accuracy_and_latency_gates() -> None:
    policy = load_policy("configs/policies/rbi_lending_v1.yaml")
    summary, _ = run_accuracy_and_calibration_eval(policy=policy, num_calls=200, seed=2026)

    assert summary.f1 >= 0.95
    assert summary.clean_false_positive_rate <= 0.02
    assert summary.invariant_exact_match_rate >= 0.95
    assert summary.latency_p99_ms < 15.0
    assert summary.ledger_chain_valid is True
