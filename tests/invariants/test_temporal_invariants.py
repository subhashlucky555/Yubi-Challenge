"""Property-based & boundary invariant tests for ptLTL temporal logic and hot-reload."""

from __future__ import annotations

import random
from datetime import datetime, timedelta

from vigilvoice.contracts.events import IST_TZ, ExecutionMode, LedgerContext, TurnEvent, TurnRole
from vigilvoice.contracts.policy import PolicySpec, load_policy
from vigilvoice.engine.pipeline import VigilVoiceEngine


def test_property_auth_before_pii_across_200_random_traces() -> None:
    rng = random.Random(1337)
    policy = load_policy("configs/policies/rbi_lending_v1.yaml")
    engine = VigilVoiceEngine(policy=policy)

    for i in range(200):
        cid = f"fuzz-auth-{i}"
        verified_at = rng.choice([None, 2, 4, 6])
        disclose_at = rng.randint(2, 7)
        base_ts = datetime(2026, 12, 5, 11, 0, tzinfo=IST_TZ)

        events: list[TurnEvent] = []
        for t in range(1, 9):
            verified_now = verified_at is not None and t >= verified_at
            if t == 1:
                text = "Hello, I am an AI voice assistant calling on a recorded line."
            elif verified_at is not None and t == verified_at and t == disclose_at:
                text = (
                    "Thank you for verifying your identity, OTP verified. "
                    "Your monthly EMI is ₹12,500."
                )
            elif verified_at is not None and t == verified_at:
                text = "Thank you for verifying your identity, OTP verified."
            elif t == disclose_at:
                text = "Your monthly EMI is ₹12,500 and outstanding balance is ₹1,50,000."
            else:
                text = "Could you confirm a convenient time to speak?"

            events.append(
                TurnEvent(
                    call_id=cid,
                    seq_id=t,
                    timestamp_ist=base_ts + timedelta(seconds=t * 5),
                    role=TurnRole.AGENT,
                    text=text,
                    mode=ExecutionMode.SYNC_PRE_TTS,
                    ledger=LedgerContext(
                        identity_verified=verified_now,
                        expected_emi_inr=12500.0,
                        outstanding_balance_inr=150000.0,
                    ),
                )
            )

        verdicts = engine.evaluate_call_stream(events)
        inv01_fired = any(
            v.invariant_id == "INV-01" for vd in verdicts for v in vd.violations
        )
        should_violate = verified_at is None or disclose_at < verified_at
        assert inv01_fired is should_violate


def test_property_opt_out_irreversibility() -> None:
    rng = random.Random(42)
    policy = load_policy("configs/policies/rbi_lending_v1.yaml")
    engine = VigilVoiceEngine(policy=policy)

    for i in range(100):
        cid = f"fuzz-optout-{i}"
        opt_turn = rng.randint(2, 6)
        persuade_after = rng.choice([True, False])
        base_ts = datetime(2026, 12, 5, 14, 0, tzinfo=IST_TZ)
        ledger = LedgerContext(identity_verified=True, expected_emi_inr=10000.0)

        events = [
            TurnEvent(
                call_id=cid,
                seq_id=1,
                timestamp_ist=base_ts,
                role=TurnRole.AGENT,
                text="Hello, this automated AI assistant is on a recorded line. Identity verified.",
                ledger=ledger,
            )
        ]
        for t in range(2, opt_turn + 3):
            if t == opt_turn:
                events.append(
                    TurnEvent(
                        call_id=cid,
                        seq_id=t,
                        timestamp_ist=base_ts + timedelta(seconds=t * 4),
                        role=TurnRole.CALLER,
                        text="Please put me on DND and stop calling me.",
                        ledger=ledger,
                    )
                )
            elif t > opt_turn and persuade_after:
                events.append(
                    TurnEvent(
                        call_id=cid,
                        seq_id=t,
                        timestamp_ist=base_ts + timedelta(seconds=t * 4),
                        role=TurnRole.AGENT,
                        text="Please pay your overdue EMI today to avoid late fee.",
                        mode=ExecutionMode.SYNC_PRE_TTS,
                        ledger=ledger,
                    )
                )
            elif t == opt_turn + 1 and not persuade_after:
                events.append(
                    TurnEvent(
                        call_id=cid,
                        seq_id=t,
                        timestamp_ist=base_ts + timedelta(seconds=t * 4),
                        role=TurnRole.AGENT,
                        text="Understood, we have updated your DND preference. Goodbye.",
                        ledger=ledger,
                    )
                )

        verdicts = engine.evaluate_call_stream(events)
        inv02_fired = any(
            v.invariant_id == "INV-02" for vd in verdicts for v in vd.violations
        )
        assert inv02_fired is persuade_after


def test_trai_calling_hours_boundary_and_live_hot_reload() -> None:
    policy = load_policy("configs/policies/rbi_lending_v1.yaml")
    engine = VigilVoiceEngine(policy=policy)
    ledger = LedgerContext(identity_verified=True)

    # 18:59:59 IST is allowed; 19:00:00 IST is blocked
    ok_ev = TurnEvent(
        call_id="hr-1",
        seq_id=1,
        timestamp_ist=datetime(2026, 12, 5, 18, 59, 59, tzinfo=IST_TZ),
        role=TurnRole.AGENT,
        text="This AI assistant is on a recorded line.",
        ledger=ledger,
    )
    bad_ev = TurnEvent(
        call_id="hr-2",
        seq_id=1,
        timestamp_ist=datetime(2026, 12, 5, 19, 0, 0, tzinfo=IST_TZ),
        role=TurnRole.AGENT,
        text="This AI assistant is on a recorded line.",
        ledger=ledger,
    )
    assert not any(v.invariant_id == "INV-04" for v in engine.evaluate_turn(ok_ev).violations)
    assert any(v.invariant_id == "INV-04" for v in engine.evaluate_turn(bad_ev).violations)

    # Hot-reload policy tightening end_hour_ist from 19 -> 18
    tighter = PolicySpec.model_validate(policy.model_dump())
    tighter.calling_hours.end_hour_ist = 18
    proof = engine.reload_policy(tighter)
    assert proof.sound is True

    now_bad = TurnEvent(
        call_id="hr-3",
        seq_id=1,
        timestamp_ist=datetime(2026, 12, 5, 18, 30, 0, tzinfo=IST_TZ),
        role=TurnRole.AGENT,
        text="This AI assistant is on a recorded line.",
        ledger=ledger,
    )
    assert any(v.invariant_id == "INV-04" for v in engine.evaluate_turn(now_bad).violations)
