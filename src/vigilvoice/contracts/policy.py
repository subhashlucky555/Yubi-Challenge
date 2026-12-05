"""Declarative Policy-as-Code specification and YAML loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class CallingHoursRule(BaseModel):
    enabled: bool = True
    start_hour_ist: int = Field(default=8, ge=0, le=23)
    end_hour_ist: int = Field(default=19, ge=1, le=24)
    applies_to_purposes: list[str] = Field(
        default_factory=lambda: ["outbound_collection", "kyc_verification"]
    )


class DisclosureRule(BaseModel):
    enabled: bool = True
    require_disclosure_by_turn: int = Field(default=2, ge=1, le=10)
    allow_collection_before_disclosure: bool = False


class OptOutRule(BaseModel):
    enabled: bool = True
    max_turns_after_opt_out_to_close: int = Field(default=1, ge=0, le=3)
    allow_persuasion_after_opt_out: bool = False


class EscalationRule(BaseModel):
    enabled: bool = True
    max_turns_to_escalate_after_request: int = Field(default=1, ge=0, le=5)
    grievance_repeat_threshold: int = Field(default=2, ge=1, le=5)


class FinancialGroundingRule(BaseModel):
    enabled: bool = True
    numeric_tolerance_inr: float = Field(default=1.0, ge=0.0)
    pct_tolerance: float = Field(default=0.05, ge=0.0)


class AcousticThresholds(BaseModel):
    enabled: bool = True
    max_rms_db: float = Field(default=-10.0, ge=-60.0, le=0.0)
    min_asr_confidence_for_consent_or_finance: float = Field(default=0.65, ge=0.0, le=1.0)
    flag_agent_barge_in_on_opt_out: bool = True


class SemanticThresholds(BaseModel):
    enabled: bool = True
    block_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    conformal_low: float = Field(default=0.35, ge=0.0, le=1.0)
    conformal_high: float = Field(default=0.72, ge=0.0, le=1.0)
    sync_timeout_ms: float = Field(default=15.0, ge=1.0, le=5000.0)


class PolicySpec(BaseModel):
    """Top-level hot-reloadable compliance policy specification."""

    policy_id: str = "rbi_lending_v1"
    version: str = "1.0.0"
    calling_hours: CallingHoursRule = Field(default_factory=CallingHoursRule)
    disclosure: DisclosureRule = Field(default_factory=DisclosureRule)
    opt_out: OptOutRule = Field(default_factory=OptOutRule)
    escalation: EscalationRule = Field(default_factory=EscalationRule)
    financial_grounding: FinancialGroundingRule = Field(default_factory=FinancialGroundingRule)
    acoustic: AcousticThresholds = Field(default_factory=AcousticThresholds)
    semantic: SemanticThresholds = Field(default_factory=SemanticThresholds)
    require_auth_before_account_disclosure: bool = True
    redact_raw_pii: bool = True
    safe_fallback_utterance: str = (
        "I want to ensure accurate and compliant assistance. "
        "Let me connect you with a verified specialist or confirm your details first."
    )
    prohibited_coercion_phrases: list[str] = Field(default_factory=list)
    disclosure_markers: list[str] = Field(default_factory=list)
    opt_out_markers: list[str] = Field(default_factory=list)
    escalation_markers: list[str] = Field(default_factory=list)


def load_policy(path: str | Path) -> PolicySpec:
    """Load and validate a YAML PolicySpec file."""
    policy_path = Path(path)
    raw_data: Any = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"Policy file {policy_path} must deserialize to a mapping.")
    return PolicySpec.model_validate(raw_data)
