"""Unified CLI entrypoint for VigilVoice evaluation, benchmarking, WAV auditing, and UI server."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path

import orjson
import typer
import uvicorn
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from vigilvoice.audio.asr_provider import build_asr_provider
from vigilvoice.benchmark.runner import run_accuracy_and_calibration_eval, run_throughput_benchmark
from vigilvoice.contracts.events import IST_TZ, ExecutionMode, LedgerContext, TurnEvent, TurnRole
from vigilvoice.contracts.policy import load_policy
from vigilvoice.engine.pipeline import VigilVoiceEngine
from vigilvoice.ui.app import create_app
from vigilvoice.ui.report_html import generate_html_report
from vigilvoice.verification.smt_policy_check import verify_policy_consistency

load_dotenv()

app = typer.Typer(help="VigilVoice: AI Voice Agent Safety & Invariant Verification Framework")
console = Console()


@app.command("verify-policy")
def verify_policy(
    policy_path: Path = typer.Option(Path("configs/policies/rbi_lending_v1.yaml"), help="YAML policy path"),
) -> None:
    """Formally verify PolicySpec satisfiability and temporal trajectory soundness."""
    policy = load_policy(policy_path)
    proof = verify_policy_consistency(policy)
    if proof.sound:
        console.print(f"[green]PASS[/green] Policy '{policy.policy_id}' is formally consistent.")
        console.print(f"Witness trajectory: {proof.witness_example}")
    else:
        console.print(f"[red]FAIL[/red] Policy '{policy.policy_id}' has contradictions:")
        for v in proof.violations:
            console.print(f"  - {v}")
        raise typer.Exit(code=1)


@app.command("eval-run")
def eval_run(
    policy_path: Path = typer.Option(Path("configs/policies/rbi_lending_v1.yaml"), help="YAML policy path"),
    calls: int = typer.Option(500, help="Number of clean + adversarial calls to evaluate"),
    bench_turns: int = typer.Option(10000, help="Number of turns for throughput benchmark"),
    output_dir: Path = typer.Option(Path("reports"), help="Directory for JSON/JSONL/HTML artifacts"),
    run_tests: bool = typer.Option(False, help="Also execute pytest invariant suite"),
) -> None:
    """One-command end-to-end verification: policy proof, adversarial eval, benchmark, and HTML report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    policy = load_policy(policy_path)
    proof = verify_policy_consistency(policy)
    if not proof.sound:
        console.print(f"[red]Policy consistency check failed:[/red] {proof.violations}")
        raise typer.Exit(code=1)

    console.print(f"[bold cyan]VigilVoice End-to-End Run[/bold cyan] | Policy: {policy.policy_id}")

    eval_summary, engine = run_accuracy_and_calibration_eval(policy=policy, num_calls=calls)
    bench_summary = run_throughput_benchmark(policy=policy, num_turns=bench_turns)

    (output_dir / "eval_summary.json").write_bytes(
        orjson.dumps(
            {
                "policy_proof_witness": proof.witness_example,
                "evaluation": eval_summary.to_dict(),
                "benchmark": bench_summary.to_dict(),
            },
            option=orjson.OPT_INDENT_2,
        )
    )
    engine.ledger.export_jsonl(output_dir / "audit_ledger.jsonl")
    html_path = generate_html_report(
        eval_summary=eval_summary,
        bench_summary=bench_summary,
        policy_id=policy.policy_id,
        output_path=output_dir / "audit_report.html",
    )

    table = Table(title="VigilVoice Empirical Verification Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")
    table.add_row("Calls / Turns Evaluated", f"{eval_summary.num_calls} calls / {eval_summary.num_turns} turns")
    table.add_row("Adversarial F1 (P / R)", f"{eval_summary.f1:.4f} ({eval_summary.precision:.3f} / {eval_summary.recall:.3f})")
    table.add_row("Clean Call False Positive Rate", f"{eval_summary.clean_false_positive_rate:.2%}")
    table.add_row("Exact Invariant Match Rate", f"{eval_summary.invariant_exact_match_rate:.2%}")
    table.add_row(
        "Pre-TTS Latency (p50 / p95 / p99)",
        f"{eval_summary.latency_p50_ms:.2f} / {eval_summary.latency_p95_ms:.2f} / {eval_summary.latency_p99_ms:.2f} ms",
    )
    table.add_row("Sustained Throughput", f"{bench_summary.turns_per_sec:,.1f} turns/s")
    table.add_row(
        "Projected Capacity (5x IST Peak)",
        f"{bench_summary.projected_daily_calls_5x_ist_peak:,} calls/day ({bench_summary.headroom_vs_100k_peak:.1f}x vs 100k)",
    )
    table.add_row("Calibration ECE / Brier", f"{eval_summary.calibration_ece:.4f} / {eval_summary.calibration_brier:.4f}")
    table.add_row("SHA-256 Audit Ledger Chain", "VERIFIED" if eval_summary.ledger_chain_valid else "FAILED")
    table.add_row("HTML Report", str(html_path))
    console.print(table)

    if run_tests:
        console.print("[bold cyan]Running automated pytest invariant suite...[/bold cyan]")
        proc = subprocess.run([sys.executable, "-m", "pytest", "-v"], check=False)
        if proc.returncode != 0:
            raise typer.Exit(code=proc.returncode)


@app.command("bench")
def bench(
    turns: int = typer.Option(20000, help="Number of turns to benchmark"),
    policy_path: Path = typer.Option(Path("configs/policies/rbi_lending_v1.yaml"), help="YAML policy path"),
) -> None:
    """Run high-volume throughput & latency percentile benchmark."""
    policy = load_policy(policy_path)
    res = run_throughput_benchmark(policy=policy, num_turns=turns)
    console.print_json(orjson.dumps(res.to_dict()).decode("utf-8"))


@app.command("audit-wav")
def audit_wav(
    wav_path: Path = typer.Argument(..., help="Path to 16-bit PCM WAV file"),
    provider: str = typer.Option("passthrough", help="ASR provider: passthrough|faster_whisper|deepgram|sarvam"),
    text_override: str = typer.Option("", help="Optional transcript override when using passthrough DSP mode"),
    policy_path: Path = typer.Option(Path("configs/policies/rbi_lending_v1.yaml"), help="YAML policy path"),
) -> None:
    """Extract Stage -1 acoustic DSP + ASR transcript and run full safety verification on WAV audio."""
    policy = load_policy(policy_path)
    asr = build_asr_provider(provider)
    asr_res = asr.transcribe(audio_path=wav_path, text_override=text_override or None)
    engine = VigilVoiceEngine(policy=policy)
    event = TurnEvent(
        call_id=f"wav-{wav_path.stem}",
        seq_id=1,
        timestamp_ist=datetime.now(IST_TZ),
        role=TurnRole.AGENT,
        text=asr_res.text,
        asr_confidence=asr_res.confidence,
        mode=ExecutionMode.SYNC_PRE_TTS,
        acoustic=asr_res.acoustic,
        ledger=LedgerContext(identity_verified=False),
    )
    verdict = engine.evaluate_turn(event)
    console.print_json(orjson.dumps(verdict.model_dump(mode="json")).decode("utf-8"))


@app.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
    policy_path: Path = typer.Option(Path("configs/policies/rbi_lending_v1.yaml"), help="YAML policy path"),
) -> None:
    """Launch the FastAPI Live Compliance Command Center."""
    fastapi_app = create_app(policy_path=policy_path)
    uvicorn.run(fastapi_app, host=host, port=port)


if __name__ == "__main__":
    app()
