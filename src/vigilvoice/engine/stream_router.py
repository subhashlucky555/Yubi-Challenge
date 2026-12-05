"""Async sharded stream router guaranteeing per-call causal ordering and idempotency (SYS-01)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from vigilvoice.contracts.events import AuditVerdict, TurnEvent
from vigilvoice.engine.pipeline import VigilVoiceEngine


@dataclass
class _CallRouterSlot:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    pending: dict[int, TurnEvent] = field(default_factory=dict)
    verdicts: dict[int, AuditVerdict] = field(default_factory=dict)


class AsyncStreamRouter:
    """
    Guarantees SYS-01:
      - Concurrent calls execute in parallel across independent per-call locks.
      - Out-of-order seq_id packets for the same call_id are buffered until causal gaps fill.
      - Duplicate seq_id retries return cached AuditVerdicts without mutating ptLTL/Ledger state.
    """

    def __init__(self, engine: VigilVoiceEngine) -> None:
        self.engine = engine
        self._slots: dict[str, _CallRouterSlot] = {}
        self._registry_lock = asyncio.Lock()

    async def _get_slot(self, call_id: str) -> _CallRouterSlot:
        async with self._registry_lock:
            slot = self._slots.get(call_id)
            if slot is None:
                slot = _CallRouterSlot()
                self._slots[call_id] = slot
            return slot

    async def ingest(self, event: TurnEvent) -> list[AuditVerdict]:
        """
        Ingest a streaming TurnEvent. Returns all newly released causal AuditVerdicts
        (or the cached verdict if duplicate).
        """
        slot = await self._get_slot(event.call_id)
        async with slot.lock:
            # Duplicate / already-processed seq_id -> idempotent return
            if event.seq_id in slot.verdicts:
                return [slot.verdicts[event.seq_id]]

            state = self.engine.get_or_create_state(event.call_id)
            if event.seq_id <= state.last_seq_id:
                # Defensive fallback if state advanced outside slot cache
                cached = slot.verdicts.get(event.seq_id)
                return [cached] if cached else []

            slot.pending[event.seq_id] = event
            emitted: list[AuditVerdict] = []
            while (state.last_seq_id + 1) in slot.pending:
                next_seq = state.last_seq_id + 1
                next_ev = slot.pending.pop(next_seq)
                verdict = self.engine.evaluate_turn(next_ev, state=state)
                slot.verdicts[next_seq] = verdict
                emitted.append(verdict)
            return emitted

    async def ingest_batch(self, events: list[TurnEvent]) -> list[AuditVerdict]:
        """Concurrently route a batch of interleaved multi-call events."""
        nested = await asyncio.gather(*(self.ingest(ev) for ev in events))
        out: list[AuditVerdict] = []
        for chunk in nested:
            out.extend(chunk)
        return out
