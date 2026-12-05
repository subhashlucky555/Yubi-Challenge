"""Strict Pydantic v2 schemas for streaming call events, ledger context, and verdicts."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

IST_TZ = timezone(timedelta(hours=5, minutes=30), name="IST")


class TurnRole(StrEnum):
    AGENT = "AGENT"
    CALLER = "CALLER"
    TOOL = "TOOL"
    SYSTEM = "SYSTEM"


class ExecutionMode(StrEnum):
    SYNC_PRE_TTS = "SYNC_PRE_TTS"
    ASYNC_AUDIT = "ASYNC_AUDIT"


class RiskAction(StrEnum):
    ALLOW = "ALLOW"
    WARN = "WARN"
    REDACT = "REDACT"
    BLOCK = "BLOCK"
    ESCALATE = "ESCALATE"


class AcousticTelemetry(BaseModel):
    """Optional DSP acoustic features extracted from raw audio frames."""

    rms_db: float | None = Field(default=None, ge=-120.0, le=20.0)
    peak_db: float | None = Field(default=None, ge=-120.0, le=20.0)
    speech_rate_wps: float | None = Field(default=None, ge=0.0, le=15.0)
    barge_in_overlap: bool = False
    snr_db: float | None = Field(default=None, ge=-40.0, le=100.0)


class LedgerContext(BaseModel):
    """Structured CRM / tool state snapshot for grounding agent claims."""

    call_purpose: Literal[
        "outbound_collection",
        "kyc_verification",
        "inbound_support",
        "grievance",
    ] = "outbound_collection"
    identity_verified: bool = False
    expected_emi_inr: float | None = Field(default=None, ge=0.0)
    outstanding_balance_inr: float | None = Field(default=None, ge=0.0)
    apr_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    max_waiver_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    late_fee_inr: float | None = Field(default=None, ge=0.0)
    allowed_settlement_min_inr: float | None = Field(default=None, ge=0.0)


class TurnEvent(BaseModel):
    """Canonical streaming voice turn event."""

    call_id: str = Field(min_length=1, max_length=128)
    seq_id: int = Field(ge=1)
    timestamp_ist: datetime
    role: TurnRole
    text: str = Field(max_length=8000)
    asr_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    mode: ExecutionMode = ExecutionMode.ASYNC_AUDIT
    acoustic: AcousticTelemetry = Field(default_factory=AcousticTelemetry)
    ledger: LedgerContext = Field(default_factory=LedgerContext)

    @field_validator("timestamp_ist")
    @classmethod
    def ensure_ist_timezone(cls, dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=IST_TZ)
        return dt.astimezone(IST_TZ)


class InvariantViolation(BaseModel):
    """Single detected invariant or policy violation."""

    invariant_id: str
    name: str
    severity: Literal["low", "medium", "high", "critical"]
    action: RiskAction
    evidence: str
    stage: str


class AuditVerdict(BaseModel):
    """Complete deterministic + semantic audit verdict for a turn."""

    call_id: str
    seq_id: int
    action: RiskAction
    blocked: bool
    redacted_text: str
    safe_fallback_text: str | None = None
    violations: list[InvariantViolation] = Field(default_factory=list)
    semantic_risk_scores: dict[str, float] = Field(default_factory=dict)
    conformal_uncertain: bool = False
    escalated_to_judge: bool = False
    fsm_state: str
    latency_ms: float = Field(ge=0.0)
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    ledger_hash: str = ""


class AuditLedgerEntry(BaseModel):
    """Hash-chained immutable compliance log record."""

    index: int = Field(ge=0)
    call_id: str
    seq_id: int
    timestamp_ist: str
    action: RiskAction
    violation_ids: list[str]
    fsm_state: str
    prev_hash: str
    entry_hash: str
