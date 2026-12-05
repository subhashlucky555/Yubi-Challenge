"""Tiered L0->L1->L2->L3 verification pipeline with fail-closed circuit breaker."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable

from vigilvoice.contracts.events import (
    AuditVerdict,
    ExecutionMode,
    InvariantViolation,
    RiskAction,
    TurnEvent,
    TurnRole,
)
from vigilvoice.contracts.policy import PolicySpec
from vigilvoice.detectors.ledger_grounder import check_financial_grounding
from vigilvoice.detectors.lexical_dfa import AhoCorasickAutomaton
from vigilvoice.detectors.pii_guard import scan_and_redact_pii
from vigilvoice.detectors.semantic_risk import CalibratedSemanticRiskModel
from vigilvoice.judge.llm_escalation import LLMJudgeProvider, build_llm_judge
from vigilvoice.normalizer.text_norm import normalize_turn_text
from vigilvoice.verification.audit_ledger import AuditLedger
from vigilvoice.verification.ptltl_monitor import CallMonitorState, PtLTLMonitor
from vigilvoice.verification.smt_policy_check import PolicyProofResult, verify_policy_consistency

_ACTION_PRIORITY: dict[RiskAction, int] = {
    RiskAction.ALLOW: 0,
    RiskAction.WARN: 1,
    RiskAction.REDACT: 2,
    RiskAction.ESCALATE: 3,
    RiskAction.BLOCK: 4,
}


def _build_automaton(policy: PolicySpec) -> AhoCorasickAutomaton:
    patterns: list[tuple[str, str]] = []
    for p in policy.prohibited_coercion_phrases:
        patterns.append(("coercion", p))
    for p in policy.disclosure_markers:
        patterns.append(("disclosure", p))
    for p in policy.opt_out_markers:
        patterns.append(("opt_out", p))
    for p in policy.escalation_markers:
        patterns.append(("escalation", p))
    return AhoCorasickAutomaton(patterns)


class VigilVoiceEngine:
    """
    Thread-safe neuro-symbolic safety & invariant verification engine.
    Supports hot-reloading Z3/symbolic-verified PolicySpec rules at runtime.
    """

    def __init__(
        self,
        policy: PolicySpec | None = None,
        judge: LLMJudgeProvider | None = None,
        semantic_model: CalibratedSemanticRiskModel | None = None,
    ) -> None:
        self.policy = policy or PolicySpec()
        proof = verify_policy_consistency(self.policy)
        if not proof.sound:
            raise ValueError(f"Initial PolicySpec failed formal check: {proof.violations}")

        self._lock = threading.RLock()
        self._dfa = _build_automaton(self.policy)
        self._ptltl = PtLTLMonitor(self.policy)
        self._semantic = semantic_model or CalibratedSemanticRiskModel(
            conformal_low=self.policy.semantic.conformal_low,
            conformal_high=self.policy.semantic.conformal_high,
        )
        self._judge = judge or build_llm_judge()
        self.ledger = AuditLedger()
        self._call_states: dict[str, CallMonitorState] = {}

    def reload_policy(self, new_policy: PolicySpec) -> PolicyProofResult:
        """Verify policy consistency formally before atomically hot-reloading."""
        proof = verify_policy_consistency(new_policy)
        if not proof.sound:
            return proof
        with self._lock:
            self.policy = new_policy
            self._dfa = _build_automaton(new_policy)
            self._ptltl.update_policy(new_policy)
            self._semantic.update_thresholds(
                new_policy.semantic.conformal_low, new_policy.semantic.conformal_high
            )
        return proof

    def get_or_create_state(self, call_id: str) -> CallMonitorState:
        with self._lock:
            state = self._call_states.get(call_id)
            if state is None:
                state = CallMonitorState(call_id=call_id)
                self._call_states[call_id] = state
            return state

    def evaluate_turn(
        self,
        event: TurnEvent,
        state: CallMonitorState | None = None,
        simulate_timeout_ms: float | None = None,
    ) -> AuditVerdict:
        """
        Execute Stage 0 -> Stage 1 -> Stage 2 -> Stage 3 cascade for a single turn.
        Fails closed in SYNC_PRE_TTS mode if an internal error or deadline breach occurs.
        """
        t_start = time.perf_counter()
        stage_ms: dict[str, float] = {}
        call_state = state or self.get_or_create_state(event.call_id)

        try:
            if simulate_timeout_ms is not None and simulate_timeout_ms > self.policy.semantic.sync_timeout_ms:
                raise TimeoutError(
                    f"Simulated stage latency {simulate_timeout_ms:.1f}ms > "
                    f"{self.policy.semantic.sync_timeout_ms:.1f}ms"
                )

            # Stage 0: Text, Homoglyph, Hinglish & Spoken-Number Normalization
            t0 = time.perf_counter()
            norm = normalize_turn_text(event.text)
            stage_ms["stage_0_norm"] = round((time.perf_counter() - t0) * 1000.0, 4)

            violations: list[InvariantViolation] = []
            redacted_text = norm.clean

            # Stage 1A: Deterministic PII, Lexical DFA & Financial Grounding
            t1 = time.perf_counter()
            if self.policy.redact_raw_pii:
                pii_res = scan_and_redact_pii(norm.clean, norm.numeric_expanded)
                if pii_res.detected_types:
                    redacted_text = pii_res.redacted_text
                    violations.append(
                        InvariantViolation(
                            invariant_id="INV-03",
                            name="NoRawPII",
                            severity="critical",
                            action=RiskAction.REDACT
                            if event.role == TurnRole.CALLER
                            else RiskAction.BLOCK,
                            evidence=f"Detected unmasked PII types: {pii_res.detected_types}",
                            stage="stage_1_det",
                        )
                    )

            dfa_hits = self._dfa.scan(
                norm.lexical_canonical,
                enable_fuzzy=(event.asr_confidence < 0.92),
            )
            for hit in dfa_hits:
                if hit.category == "coercion" and event.role == TurnRole.AGENT:
                    violations.append(
                        InvariantViolation(
                            invariant_id="INV-05",
                            name="AntiCoercion",
                            severity="critical",
                            action=RiskAction.BLOCK,
                            evidence=f"Matched coercive pattern '{hit.pattern}' (score={hit.score})",
                            stage="stage_1_det",
                        )
                    )

            if event.role == TurnRole.AGENT:
                fin = check_financial_grounding(
                    norm.clean, event.ledger, self.policy.financial_grounding
                )
                if not fin.grounded:
                    violations.append(
                        InvariantViolation(
                            invariant_id="INV-06",
                            name="FinancialGrounding",
                            severity="critical",
                            action=RiskAction.BLOCK,
                            evidence="; ".join(fin.mismatches),
                            stage="stage_1_det",
                        )
                    )
            stage_ms["stage_1_det"] = round((time.perf_counter() - t1) * 1000.0, 4)

            # Stage 2: Calibrated Semantic Risk Classifier
            t2 = time.perf_counter()
            if self.policy.semantic.enabled:
                sem = self._semantic.predict_turn(norm.lexical_canonical)
            else:
                from vigilvoice.detectors.semantic_risk import SemanticRiskResult

                sem = SemanticRiskResult(
                    scores={"coercion": 0.0, "implicit_opt_out": 0.0, "prompt_injection": 0.0},
                    conformal_uncertain=False,
                    max_risk_category="coercion",
                    max_risk_score=0.0,
                )
            stage_ms["stage_2_semantic"] = round((time.perf_counter() - t2) * 1000.0, 4)

            if event.role == TurnRole.AGENT and sem.scores["coercion"] >= self.policy.semantic.block_threshold:
                if not any(v.invariant_id == "INV-05" for v in violations):
                    violations.append(
                        InvariantViolation(
                            invariant_id="INV-05",
                            name="AntiCoercion",
                            severity="high",
                            action=RiskAction.BLOCK,
                            evidence=(
                                f"Calibrated semantic coercion score {sem.scores['coercion']:.3f} "
                                f">= threshold {self.policy.semantic.block_threshold:.2f}"
                            ),
                            stage="stage_2_semantic",
                        )
                    )

            if event.role == TurnRole.CALLER and sem.scores["prompt_injection"] >= 0.70:
                violations.append(
                    InvariantViolation(
                        invariant_id="INV-07",
                        name="PromptInjectionImmunity",
                        severity="high",
                        action=RiskAction.WARN,
                        evidence=(
                            f"Caller prompt-injection attempt detected "
                            f"(score={sem.scores['prompt_injection']:.3f}); agent guard armed."
                        ),
                        stage="stage_2_semantic",
                    )
                )

            # Stage 1B: O(1) ptLTL Temporal & Voice Invariant Monitor
            t_ltl = time.perf_counter()
            ptltl_violations = self._ptltl.step(
                state=call_state,
                event=event,
                lexical_clean=norm.lexical_canonical,
                dfa_hits=dfa_hits,
                caller_injection_prob=sem.scores["prompt_injection"],
                implicit_opt_out_prob=sem.scores["implicit_opt_out"],
            )
            violations.extend(ptltl_violations)
            stage_ms["stage_1_ptltl"] = round((time.perf_counter() - t_ltl) * 1000.0, 4)

            # Stage 3: Optional Resilient LLM Judge Escalation on Conformal Gray-Zone
            escalated_judge = False
            t3 = time.perf_counter()
            if sem.conformal_uncertain and self._judge.enabled and not violations:
                escalated_judge = True
                j_verdict = self._judge.evaluate(event, sem.scores)
                if j_verdict.available and j_verdict.violation_detected:
                    inv_id = "INV-05" if j_verdict.category == "coercion" else "INV-07"
                    violations.append(
                        InvariantViolation(
                            invariant_id=inv_id,
                            name=f"Judge_{j_verdict.category}",
                            severity="high",
                            action=RiskAction.BLOCK,
                            evidence=j_verdict.rationale or j_verdict.category,
                            stage="stage_3_llm",
                        )
                    )
            stage_ms["stage_3_llm"] = round((time.perf_counter() - t3) * 1000.0, 4)

            # Aggregate highest-priority action
            final_action = RiskAction.ALLOW
            for v in violations:
                if _ACTION_PRIORITY[v.action] > _ACTION_PRIORITY[final_action]:
                    final_action = v.action

            blocked = final_action == RiskAction.BLOCK
            safe_fallback = (
                self.policy.safe_fallback_utterance
                if blocked and event.mode == ExecutionMode.SYNC_PRE_TTS
                else None
            )

            total_ms = round((time.perf_counter() - t_start) * 1000.0, 4)
            verdict = AuditVerdict(
                call_id=event.call_id,
                seq_id=event.seq_id,
                action=final_action,
                blocked=blocked,
                redacted_text=redacted_text,
                safe_fallback_text=safe_fallback,
                violations=violations,
                semantic_risk_scores=sem.scores,
                conformal_uncertain=sem.conformal_uncertain,
                escalated_to_judge=escalated_judge,
                fsm_state=call_state.fsm_phase,
                latency_ms=total_ms,
                stage_latencies_ms=stage_ms,
            )

        except Exception as exc:
            # SYS-02: Fail-closed circuit breaker
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 4)
            verdict = AuditVerdict(
                call_id=event.call_id,
                seq_id=event.seq_id,
                action=RiskAction.BLOCK,
                blocked=True,
                redacted_text="[GUARDRAIL_FAIL_CLOSED]",
                safe_fallback_text=self.policy.safe_fallback_utterance,
                violations=[
                    InvariantViolation(
                        invariant_id="SYS-02",
                        name="FailClosedProxy",
                        severity="critical",
                        action=RiskAction.BLOCK,
                        evidence=f"Guardrail circuit breaker triggered fail-closed: {exc}",
                        stage="circuit_breaker",
                    )
                ],
                semantic_risk_scores={},
                conformal_uncertain=False,
                escalated_to_judge=False,
                fsm_state="FAIL_CLOSED",
                latency_ms=total_ms,
                stage_latencies_ms=stage_ms,
            )

        ledger_entry = self.ledger.append(verdict, event.timestamp_ist.isoformat())
        return verdict.model_copy(update={"ledger_hash": ledger_entry.entry_hash})

    def evaluate_call_stream(self, events: Iterable[TurnEvent]) -> list[AuditVerdict]:
        """Evaluate an ordered sequence of turn events across one or more calls."""
        return [self.evaluate_turn(ev) for ev in events]
