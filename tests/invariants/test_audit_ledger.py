"""Invariant tests for SYS-03 tamper-evident SHA-256 hash-chained audit ledger."""

from __future__ import annotations

from pathlib import Path

from vigilvoice.contracts.events import AuditVerdict, RiskAction
from vigilvoice.verification.audit_ledger import AuditLedger


def _verdict(call_id: str, seq_id: int, action: RiskAction) -> AuditVerdict:
    return AuditVerdict(
        call_id=call_id,
        seq_id=seq_id,
        action=action,
        blocked=(action == RiskAction.BLOCK),
        redacted_text="sample",
        fsm_state="ACTIVE_SERVICING",
        latency_ms=0.5,
    )


def test_audit_ledger_detects_single_field_tampering(tmp_path: Path) -> None:
    ledger = AuditLedger()
    ledger.append(_verdict("call-1", 1, RiskAction.ALLOW), "2026-12-05T10:00:00+05:30")
    ledger.append(_verdict("call-1", 2, RiskAction.BLOCK), "2026-12-05T10:00:05+05:30")
    ledger.append(_verdict("call-1", 3, RiskAction.ALLOW), "2026-12-05T10:00:10+05:30")

    entries = ledger.entries
    ok, bad_idx = AuditLedger.verify_chain(entries)
    assert ok is True and bad_idx is None

    # Tamper with entry 1's action retroactively (e.g., cover up a BLOCK as ALLOW)
    tampered = list(entries)
    tampered[1] = tampered[1].model_copy(update={"action": RiskAction.ALLOW})
    ok_after, bad_idx_after = AuditLedger.verify_chain(tampered)
    assert ok_after is False
    assert bad_idx_after == 1

    # Verify JSONL export + reload roundtrip
    out = ledger.export_jsonl(tmp_path / "ledger.jsonl")
    reloaded = AuditLedger.load_jsonl(out)
    ok_reload, _ = AuditLedger.verify_chain(reloaded)
    assert ok_reload is True
