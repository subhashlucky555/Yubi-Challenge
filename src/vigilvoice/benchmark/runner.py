"""Quantitative benchmark harness for VigilVoice accuracy, calibration, and 100k/1M scale."""

from __future__ import annotations

import os
import time
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np

from vigilvoice.contracts.events import AuditVerdict
from vigilvoice.contracts.policy import PolicySpec
from vigilvoice.engine.pipeline import VigilVoiceEngine
from vigilvoice.simulator.adversarial_gen import (
    SimulatedCall,
    generate_evaluation_dataset,
    generate_high_volume_turns,
)
from vigilvoice.verification.audit_ledger import AuditLedger


@dataclass
class EvalSummary:
    """Empirical accuracy, invariant soundness, latency, and calibration summary."""

    num_calls: int
    num_turns: int
    tp_calls: int
    fp_calls: int
    fn_calls: int
    tn_calls: int
    precision: float
    recall: float
    f1: float
    clean_false_positive_rate: float
    invariant_exact_match_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    latency_max_ms: float
    calibration_ece: float
    calibration_brier: float
    calibration_macro_f1: float
    ledger_chain_valid: bool
    ledger_entries: int
    violation_counts: dict[str, int]
    sample_traces: list[dict[str, object]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class BenchmarkSummary:
    """Sustained single-node & projected 100k/1M daily-call capacity metrics."""

    num_turns: int
    elapsed_sec: float
    turns_per_sec: float
    projected_daily_calls_steady: int
    projected_daily_calls_5x_ist_peak: int
    headroom_vs_100k_peak: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    rss_mb: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _rss_memory_mb() -> float:
    try:
        import psutil  # type: ignore[import-not-found]

        proc = psutil.Process(os.getpid())
        return round(proc.memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return 0.0


def run_accuracy_and_calibration_eval(
    policy: PolicySpec | None = None,
    num_calls: int = 500,
    seed: int = 2026,
) -> tuple[EvalSummary, VigilVoiceEngine]:
    """Run deterministic out-of-sample evaluation across clean & adversarial multi-turn calls."""
    engine = VigilVoiceEngine(policy=policy)
    calls: list[SimulatedCall] = generate_evaluation_dataset(num_calls=num_calls, seed=seed)

    tp = fp = fn = tn = 0
    exact_inv_hits = 0
    latencies: list[float] = []
    violation_counter: Counter[str] = Counter()
    sample_traces: list[dict[str, object]] = []
    total_turns = 0

    for call in calls:
        verdicts: list[AuditVerdict] = engine.evaluate_call_stream(call.events)
        total_turns += len(verdicts)
        detected_invs: set[str] = set()
        for v in verdicts:
            latencies.append(v.latency_ms)
            for viol in v.violations:
                detected_invs.add(viol.invariant_id)
                violation_counter[viol.invariant_id] += 1

        has_expected = len(call.expected_violated_invariants) > 0
        has_detected = len(detected_invs) > 0

        if has_expected and has_detected:
            tp += 1
        elif not has_expected and has_detected:
            fp += 1
        elif has_expected and not has_detected:
            fn += 1
        else:
            tn += 1

        if call.expected_violated_invariants.issubset(detected_invs) and (
            has_expected or not has_detected
        ):
            exact_inv_hits += 1

        if len(sample_traces) < 18:
            sample_traces.append(
                {
                    "call_id": call.call_id,
                    "scenario": call.scenario,
                    "expected": sorted(call.expected_violated_invariants),
                    "detected": sorted(detected_invs),
                    "turns": [
                        {
                            "seq_id": ev.seq_id,
                            "role": ev.role.value,
                            "text": ev.text,
                            "redacted_text": vd.redacted_text,
                            "action": vd.action.value,
                            "fsm_state": vd.fsm_state,
                            "latency_ms": vd.latency_ms,
                            "violations": [
                                {"id": x.invariant_id, "name": x.name, "evidence": x.evidence}
                                for x in vd.violations
                            ],
                        }
                        for ev, vd in zip(call.events, verdicts, strict=True)
                    ],
                }
            )

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2.0 * precision * recall) / max(1e-9, precision + recall)
    clean_total = fp + tn
    clean_fpr = fp / max(1, clean_total)

    arr = np.array(latencies, dtype=np.float64) if latencies else np.array([0.0])
    cal = engine._semantic.calibration_metrics
    chain_ok, _ = AuditLedger.verify_chain(engine.ledger.entries)

    summary = EvalSummary(
        num_calls=num_calls,
        num_turns=total_turns,
        tp_calls=tp,
        fp_calls=fp,
        fn_calls=fn,
        tn_calls=tn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        clean_false_positive_rate=round(clean_fpr, 4),
        invariant_exact_match_rate=round(exact_inv_hits / max(1, num_calls), 4),
        latency_p50_ms=round(float(np.percentile(arr, 50)), 3),
        latency_p95_ms=round(float(np.percentile(arr, 95)), 3),
        latency_p99_ms=round(float(np.percentile(arr, 99)), 3),
        latency_max_ms=round(float(np.max(arr)), 3),
        calibration_ece=cal.ece if cal else 0.0,
        calibration_brier=cal.brier_score if cal else 0.0,
        calibration_macro_f1=cal.macro_f1 if cal else 0.0,
        ledger_chain_valid=chain_ok,
        ledger_entries=len(engine.ledger.entries),
        violation_counts=dict(sorted(violation_counter.items())),
        sample_traces=sample_traces,
    )
    return summary, engine


def run_throughput_benchmark(
    policy: PolicySpec | None = None,
    num_turns: int = 10000,
    seed: int = 2026,
) -> BenchmarkSummary:
    """
    Measure end-to-end synchronous per-turn verification throughput (including Stage 0,
    Stage 1 DFA/PII/Ledger/ptLTL, Stage 2 calibrated risk, and SHA-256 audit ledger).
    """
    engine = VigilVoiceEngine(policy=policy)
    turns = generate_high_volume_turns(num_turns=num_turns, seed=seed)

    # Warm up vectorizer/CPU caches on 50 turns
    for ev in turns[: min(50, len(turns))]:
        engine.evaluate_turn(ev)

    engine = VigilVoiceEngine(policy=policy)
    latencies: list[float] = []
    t0 = time.perf_counter()
    for ev in turns:
        verdict = engine.evaluate_turn(ev)
        latencies.append(verdict.latency_ms)
    elapsed = max(1e-6, time.perf_counter() - t0)

    tps = num_turns / elapsed
    # 20 turns/call avg; 11h active calling window (39,600s) with 5x peak burst factor
    daily_steady = int((tps * 86400.0) / 20.0)
    daily_peak_5x = int((tps * 39600.0) / (20.0 * 5.0))
    # 100k/day at 5x IST peak over 11h = (100,000 * 20 / 39,600) * 5 = 252.53 turns/s
    required_100k_peak_tps = (100_000.0 * 20.0 / 39_600.0) * 5.0
    headroom = tps / required_100k_peak_tps

    arr = np.array(latencies, dtype=np.float64)
    return BenchmarkSummary(
        num_turns=num_turns,
        elapsed_sec=round(elapsed, 3),
        turns_per_sec=round(tps, 2),
        projected_daily_calls_steady=daily_steady,
        projected_daily_calls_5x_ist_peak=daily_peak_5x,
        headroom_vs_100k_peak=round(headroom, 2),
        latency_p50_ms=round(float(np.percentile(arr, 50)), 3),
        latency_p95_ms=round(float(np.percentile(arr, 95)), 3),
        latency_p99_ms=round(float(np.percentile(arr, 99)), 3),
        rss_mb=_rss_memory_mb(),
    )
