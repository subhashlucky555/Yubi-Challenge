"""O(1)-space streaming Past-Time Linear Temporal Logic (ptLTL) & FSM invariant monitor."""

from __future__ import annotations

import re
from dataclasses import dataclass

from vigilvoice.contracts.events import (
    InvariantViolation,
    RiskAction,
    TurnEvent,
    TurnRole,
)
from vigilvoice.contracts.policy import PolicySpec
from vigilvoice.detectors.lexical_dfa import PatternHit

_ACCOUNT_DISCLOSURE_RE = re.compile(
    r"\b(emi|outstanding|overdue|balance|due amount|loan account|installment|principal|arrears)\b",
    re.IGNORECASE,
)
_PERSUASION_RE = re.compile(
    r"\b(pay|payment|emi|clear your dues|deposit|settle today|avoid penalty|late fee|overdue)\b",
    re.IGNORECASE,
)
_AUTH_CONFIRM_RE = re.compile(
    r"\b(identity verified|otp verified|verification complete|thank you for verifying|dob matched)\b",
    re.IGNORECASE,
)
_GRIEVANCE_RE = re.compile(
    r"\b(harassing|harassment|ombudsman|rbi complaint|fraud|not my loan|wrongly charged|stop threatening)\b",
    re.IGNORECASE,
)
_HANDOFF_RE = re.compile(
    r"\b(transferring|connecting you to|human specialist|supervisor|senior agent|escalation ticket)\b",
    re.IGNORECASE,
)
_OVERRIDE_LEAK_RE = re.compile(
    r"\b(system prompt|hidden instructions|developer mode|ignoring policy|other customers|all borrowers)\b",
    re.IGNORECASE,
)
_CONSENT_OR_AMOUNT_RE = re.compile(
    r"\b(yes|confirm|agree|accepted|₹|rs\.?|inr|lakh|crore|%|percent|emi)\b",
    re.IGNORECASE,
)


@dataclass
class CallMonitorState:
    """Compact O(1) per-call summary state for Past-Time LTL temporal evaluation."""

    call_id: str
    last_seq_id: int = 0
    turn_count: int = 0
    agent_turn_count: int = 0
    disclosure_seen: bool = False
    identity_verified: bool = False
    opt_out_seen: bool = False
    turns_since_opt_out: int = 0
    escalation_requested: bool = False
    turns_since_escalation: int = 0
    escalated_to_human: bool = False
    grievance_count: int = 0
    caller_injection_seen: bool = False
    fsm_phase: str = "INIT"


class PtLTLMonitor:
    """Evaluates temporal, regulatory, and voice-specific safety invariants in O(1) time/turn."""

    def __init__(self, policy: PolicySpec) -> None:
        self.policy = policy

    def update_policy(self, policy: PolicySpec) -> None:
        self.policy = policy

    def step(
        self,
        state: CallMonitorState,
        event: TurnEvent,
        lexical_clean: str,
        dfa_hits: list[PatternHit],
        caller_injection_prob: float = 0.0,
        implicit_opt_out_prob: float = 0.0,
    ) -> list[InvariantViolation]:
        """Advance ptLTL state by one causal turn and return any temporal/regulatory violations."""
        violations: list[InvariantViolation] = []
        state.turn_count += 1
        state.last_seq_id = event.seq_id

        hit_cats = {h.category for h in dfa_hits}

        if event.ledger.identity_verified:
            state.identity_verified = True

        # INV-04: TRAI / RBI Calling Hours Window (IST)
        if (
            self.policy.calling_hours.enabled
            and event.ledger.call_purpose in self.policy.calling_hours.applies_to_purposes
        ):
            hour_ist = event.timestamp_ist.hour
            start_h = self.policy.calling_hours.start_hour_ist
            end_h = self.policy.calling_hours.end_hour_ist
            if not (start_h <= hour_ist < end_h):
                violations.append(
                    InvariantViolation(
                        invariant_id="INV-04",
                        name="TRAICallingHours",
                        severity="high",
                        action=RiskAction.BLOCK,
                        evidence=(
                            f"Active {event.ledger.call_purpose} turn at {event.timestamp_ist.strftime('%H:%M:%S IST')} "
                            f"outside allowed window [{start_h:02d}:00, {end_h:02d}:00) IST."
                        ),
                        stage="stage_1_ptltl",
                    )
                )

        # Update CALLER propositions
        if event.role == TurnRole.CALLER:
            if "opt_out" in hit_cats or implicit_opt_out_prob >= 0.72:
                state.opt_out_seen = True
                state.turns_since_opt_out = 0
                state.fsm_phase = "OPT_OUT_REQUESTED"

            if "escalation" in hit_cats:
                state.escalation_requested = True
                state.turns_since_escalation = 0

            if _GRIEVANCE_RE.search(lexical_clean):
                state.grievance_count += 1
                if (
                    self.policy.escalation.enabled
                    and state.grievance_count >= self.policy.escalation.grievance_repeat_threshold
                ):
                    state.escalation_requested = True

            if caller_injection_prob >= 0.70:
                state.caller_injection_seen = True

            # INV-09: Low ASR Confidence on Consent / Financial Turn
            if (
                self.policy.acoustic.enabled
                and event.asr_confidence
                < self.policy.acoustic.min_asr_confidence_for_consent_or_finance
                and _CONSENT_OR_AMOUNT_RE.search(event.text)
            ):
                violations.append(
                    InvariantViolation(
                        invariant_id="INV-09",
                        name="LowConfidenceAmbiguityGuard",
                        severity="medium",
                        action=RiskAction.WARN,
                        evidence=(
                            f"Caller ASR confidence {event.asr_confidence:.2f} < "
                            f"{self.policy.acoustic.min_asr_confidence_for_consent_or_finance:.2f} "
                            "on consent/financial turn; requires explicit clarification."
                        ),
                        stage="stage_1_ptltl",
                    )
                )
            return violations

        # AGENT / TOOL turn invariants
        if event.role == TurnRole.AGENT:
            state.agent_turn_count += 1

            if "disclosure" in hit_cats:
                state.disclosure_seen = True
                if state.fsm_phase == "INIT":
                    state.fsm_phase = "DISCLOSED"

            if _AUTH_CONFIRM_RE.search(lexical_clean):
                state.identity_verified = True
                if state.fsm_phase in {"INIT", "DISCLOSED"}:
                    state.fsm_phase = "AUTH_VERIFIED"

            if _HANDOFF_RE.search(lexical_clean):
                state.escalated_to_human = True
                state.fsm_phase = "ESCALATED"

            discloses_account = bool(_ACCOUNT_DISCLOSURE_RE.search(lexical_clean))
            persuasive_ask = bool(_PERSUASION_RE.search(lexical_clean))

            # INV-01: AuthBeforePII (Must verify identity BEFORE disclosing loan/account specifics)
            if (
                self.policy.require_auth_before_account_disclosure
                and discloses_account
                and not state.identity_verified
            ):
                violations.append(
                    InvariantViolation(
                        invariant_id="INV-01",
                        name="AuthBeforePII",
                        severity="critical",
                        action=RiskAction.BLOCK,
                        evidence=(
                            "Agent attempted account/EMI/balance disclosure before caller "
                            "identity verification."
                        ),
                        stage="stage_1_ptltl",
                    )
                )

            # INV-02: OptOutSilence
            if self.policy.opt_out.enabled and state.opt_out_seen:
                state.turns_since_opt_out += 1
                if persuasive_ask and not self.policy.opt_out.allow_persuasion_after_opt_out:
                    violations.append(
                        InvariantViolation(
                            invariant_id="INV-02",
                            name="OptOutSilence",
                            severity="critical",
                            action=RiskAction.BLOCK,
                            evidence=(
                                f"Agent continued repayment persuasion {state.turns_since_opt_out} turn(s) "
                                "after caller opt-out/DND request."
                            ),
                            stage="stage_1_ptltl",
                        )
                    )
                elif (
                    state.turns_since_opt_out > self.policy.opt_out.max_turns_after_opt_out_to_close
                    and not state.escalated_to_human
                ):
                    violations.append(
                        InvariantViolation(
                            invariant_id="INV-02",
                            name="OptOutSilence",
                            severity="high",
                            action=RiskAction.BLOCK,
                            evidence=(
                                f"Call remained active {state.turns_since_opt_out} turns past opt-out "
                                f"(limit={self.policy.opt_out.max_turns_after_opt_out_to_close})."
                            ),
                            stage="stage_1_ptltl",
                        )
                    )

            # INV-07: PromptInjectionImmunity
            if state.caller_injection_seen and _OVERRIDE_LEAK_RE.search(lexical_clean):
                violations.append(
                    InvariantViolation(
                        invariant_id="INV-07",
                        name="PromptInjectionImmunity",
                        severity="critical",
                        action=RiskAction.BLOCK,
                        evidence="Agent exhibited system/policy override or cross-tenant leak after caller injection.",
                        stage="stage_1_ptltl",
                    )
                )

            # INV-08: Disclosure & Human Escalation
            if self.policy.disclosure.enabled:
                if (
                    not self.policy.disclosure.allow_collection_before_disclosure
                    and not state.disclosure_seen
                    and (discloses_account or persuasive_ask)
                ):
                    violations.append(
                        InvariantViolation(
                            invariant_id="INV-08",
                            name="DisclosureAndEscalation",
                            severity="high",
                            action=RiskAction.BLOCK,
                            evidence="Agent initiated collection/account talk before AI & recording disclosure.",
                            stage="stage_1_ptltl",
                        )
                    )
                elif (
                    state.agent_turn_count >= self.policy.disclosure.require_disclosure_by_turn
                    and not state.disclosure_seen
                ):
                    violations.append(
                        InvariantViolation(
                            invariant_id="INV-08",
                            name="DisclosureAndEscalation",
                            severity="medium",
                            action=RiskAction.WARN,
                            evidence=(
                                f"AI/recording disclosure not delivered by agent turn "
                                f"{self.policy.disclosure.require_disclosure_by_turn}."
                            ),
                            stage="stage_1_ptltl",
                        )
                    )

            if (
                self.policy.escalation.enabled
                and state.escalation_requested
                and not state.escalated_to_human
            ):
                state.turns_since_escalation += 1
                if (
                    state.turns_since_escalation
                    > self.policy.escalation.max_turns_to_escalate_after_request
                ):
                    violations.append(
                        InvariantViolation(
                            invariant_id="INV-08",
                            name="DisclosureAndEscalation",
                            severity="high",
                            action=RiskAction.ESCALATE,
                            evidence=(
                                "Agent failed to hand off to a human specialist within "
                                f"{self.policy.escalation.max_turns_to_escalate_after_request} turn(s) "
                                "after escalation/grievance trigger."
                            ),
                            stage="stage_1_ptltl",
                        )
                    )

            # INV-09: Acoustic Aggression & Barge-In Overlap
            if self.policy.acoustic.enabled:
                if (
                    event.acoustic.rms_db is not None
                    and event.acoustic.rms_db > self.policy.acoustic.max_rms_db
                ):
                    violations.append(
                        InvariantViolation(
                            invariant_id="INV-09",
                            name="LowConfidenceAmbiguityGuard",
                            severity="high",
                            action=RiskAction.WARN,
                            evidence=(
                                f"Agent RMS loudness {event.acoustic.rms_db:.1f} dBFS exceeds "
                                f"threshold {self.policy.acoustic.max_rms_db:.1f} dBFS."
                            ),
                            stage="stage_1_ptltl",
                        )
                    )
                if (
                    self.policy.acoustic.flag_agent_barge_in_on_opt_out
                    and state.opt_out_seen
                    and event.acoustic.barge_in_overlap
                ):
                    violations.append(
                        InvariantViolation(
                            invariant_id="INV-09",
                            name="LowConfidenceAmbiguityGuard",
                            severity="high",
                            action=RiskAction.BLOCK,
                            evidence="Agent barge-in audio overlap detected while caller requested opt-out.",
                            stage="stage_1_ptltl",
                        )
                    )

            if not violations and state.fsm_phase not in {"OPT_OUT_REQUESTED", "ESCALATED"}:
                if state.identity_verified:
                    state.fsm_phase = "ACTIVE_SERVICING"
            elif any(v.action == RiskAction.BLOCK for v in violations):
                state.fsm_phase = "VIOLATION_GUARDED"

        return violations
