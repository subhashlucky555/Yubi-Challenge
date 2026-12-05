"""Tamper-evident SHA-256 hash-chained immutable compliance audit ledger."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import orjson

from vigilvoice.contracts.events import AuditLedgerEntry, AuditVerdict

GENESIS_HASH = "0" * 64


def _compute_entry_hash(
    index: int,
    call_id: str,
    seq_id: int,
    timestamp_ist: str,
    action: str,
    violation_ids: list[str],
    fsm_state: str,
    prev_hash: str,
) -> str:
    payload = orjson.dumps(
        {
            "index": index,
            "call_id": call_id,
            "seq_id": seq_id,
            "timestamp_ist": timestamp_ist,
            "action": action,
            "violation_ids": violation_ids,
            "fsm_state": fsm_state,
            "prev_hash": prev_hash,
        },
        option=orjson.OPT_SORT_KEYS,
    )
    return hashlib.sha256(payload).hexdigest()


class AuditLedger:
    """Thread-safe append-only SHA-256 hash-chained ledger for SYS-03 tamper evidence."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: list[AuditLedgerEntry] = []
        self._last_hash: str = GENESIS_HASH

    def append(self, verdict: AuditVerdict, timestamp_ist: str) -> AuditLedgerEntry:
        violation_ids = sorted(v.invariant_id for v in verdict.violations)
        with self._lock:
            index = len(self._entries)
            prev_hash = self._last_hash
            entry_hash = _compute_entry_hash(
                index=index,
                call_id=verdict.call_id,
                seq_id=verdict.seq_id,
                timestamp_ist=timestamp_ist,
                action=verdict.action.value,
                violation_ids=violation_ids,
                fsm_state=verdict.fsm_state,
                prev_hash=prev_hash,
            )
            entry = AuditLedgerEntry.model_construct(
                index=index,
                call_id=verdict.call_id,
                seq_id=verdict.seq_id,
                timestamp_ist=timestamp_ist,
                action=verdict.action,
                violation_ids=violation_ids,
                fsm_state=verdict.fsm_state,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
            )
            self._entries.append(entry)
            self._last_hash = entry_hash
            return entry

    @property
    def entries(self) -> list[AuditLedgerEntry]:
        with self._lock:
            return list(self._entries)

    @property
    def tail_hash(self) -> str:
        with self._lock:
            return self._last_hash

    @staticmethod
    def verify_chain(entries: list[AuditLedgerEntry]) -> tuple[bool, int | None]:
        """Verify genesis linkage and SHA-256 integrity across the entire ledger."""
        expected_prev = GENESIS_HASH
        for idx, entry in enumerate(entries):
            if entry.index != idx or entry.prev_hash != expected_prev:
                return False, idx
            recomputed = _compute_entry_hash(
                index=entry.index,
                call_id=entry.call_id,
                seq_id=entry.seq_id,
                timestamp_ist=entry.timestamp_ist,
                action=entry.action.value,
                violation_ids=entry.violation_ids,
                fsm_state=entry.fsm_state,
                prev_hash=entry.prev_hash,
            )
            if recomputed != entry.entry_hash:
                return False, idx
            expected_prev = entry.entry_hash
        return True, None

    def export_jsonl(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            lines = [orjson.dumps(e.model_dump(mode="json")) for e in self._entries]
        out_path.write_bytes(b"\n".join(lines) + (b"\n" if lines else b""))
        return out_path

    @staticmethod
    def load_jsonl(path: str | Path) -> list[AuditLedgerEntry]:
        raw = Path(path).read_bytes().splitlines()
        return [AuditLedgerEntry.model_validate(orjson.loads(line)) for line in raw if line.strip()]
