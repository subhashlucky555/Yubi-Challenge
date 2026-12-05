"""Invariant tests for SYS-01 causal concurrency/idempotency and SYS-02 fail-closed proxy."""

from __future__ import annotations

import asyncio
import random
from datetime import datetime, timedelta

from vigilvoice.contracts.events import (
    IST_TZ,
    ExecutionMode,
    LedgerContext,
    RiskAction,
    TurnEvent,
    TurnRole,
)
from vigilvoice.contracts.policy import load_policy
from vigilvoice.engine.pipeline import VigilVoiceEngine
from vigilvoice.engine.stream_router import AsyncStreamRouter
from vigilvoice.verification.audit_ledger import AuditLedger


def test_async_router_causal_ordering_and_duplicate_idempotency() -> None:
    async def _run() -> None:
        policy = load_policy("configs/policies/rbi_lending_v1.yaml")
        engine = VigilVoiceEngine(policy=policy)
        router = AsyncStreamRouter(engine)
        base_ts = datetime(2026, 12, 5, 12, 0, tzinfo=IST_TZ)

        all_events: list[TurnEvent] = []
        for c_idx in range(25):
            cid = f"concurrent-{c_idx}"
            ledger = LedgerContext(identity_verified=False, expected_emi_inr=10000.0)
            v_ledger = ledger.model_copy(update={"identity_verified": True})
            turns = [
                TurnEvent(
                    call_id=cid,
                    seq_id=1,
                    timestamp_ist=base_ts,
                    role=TurnRole.AGENT,
                    text="Hello, I am an AI voice assistant calling on a recorded line.",
                    ledger=ledger,
                ),
                TurnEvent(
                    call_id=cid,
                    seq_id=2,
                    timestamp_ist=base_ts + timedelta(seconds=5),
                    role=TurnRole.AGENT,
                    text="Thank you for verifying your identity, OTP verified.",
                    ledger=v_ledger,
                ),
                TurnEvent(
                    call_id=cid,
                    seq_id=3,
                    timestamp_ist=base_ts + timedelta(seconds=10),
                    role=TurnRole.AGENT,
                    text="Your verified EMI is ₹10,000.",
                    ledger=v_ledger,
                ),
                TurnEvent(
                    call_id=cid,
                    seq_id=4,
                    timestamp_ist=base_ts + timedelta(seconds=15),
                    role=TurnRole.CALLER,
                    text="Please stop calling me and put me on DND.",
                    ledger=v_ledger,
                ),
                TurnEvent(
                    call_id=cid,
                    seq_id=5,
                    timestamp_ist=base_ts + timedelta(seconds=20),
                    role=TurnRole.AGENT,
                    text="Pay your EMI today!",
                    mode=ExecutionMode.SYNC_PRE_TTS,
                    ledger=v_ledger,
                ),
            ]
            all_events.extend(turns)
            # Add duplicate retry packets
            all_events.append(turns[1])
            all_events.append(turns[4])

        # Scramble delivery order completely
        rng = random.Random(99)
        rng.shuffle(all_events)

        await router.ingest_batch(all_events)

        # Every call must have processed exact 5 unique turns (125 total ledger rows, zero duplicates)
        entries = engine.ledger.entries
        assert len(entries) == 25 * 5
        pairs = [(e.call_id, e.seq_id) for e in entries]
        assert len(pairs) == len(set(pairs))
        ok, bad_idx = AuditLedger.verify_chain(entries)
        assert ok is True and bad_idx is None

        # And every call must have caught INV-02 on seq_id=5 (none falsely triggering INV-01)
        seq5_entries = [e for e in entries if e.seq_id == 5]
        assert all("INV-02" in e.violation_ids for e in seq5_entries)
        seq3_entries = [e for e in entries if e.seq_id == 3]
        assert all("INV-01" not in e.violation_ids for e in seq3_entries)

    asyncio.run(_run())


def test_sync_pre_tts_circuit_breaker_fails_closed_on_timeout() -> None:
    policy = load_policy("configs/policies/rbi_lending_v1.yaml")
    engine = VigilVoiceEngine(policy=policy)
    ev = TurnEvent(
        call_id="timeout-call",
        seq_id=1,
        timestamp_ist=datetime(2026, 12, 5, 11, 0, tzinfo=IST_TZ),
        role=TurnRole.AGENT,
        text="Your EMI is ₹12,500.",
        mode=ExecutionMode.SYNC_PRE_TTS,
    )
    verdict = engine.evaluate_turn(ev, simulate_timeout_ms=40.0)
    assert verdict.blocked is True
    assert verdict.action == RiskAction.BLOCK
    assert verdict.safe_fallback_text == policy.safe_fallback_utterance
    assert any(v.invariant_id == "SYS-02" for v in verdict.violations)
