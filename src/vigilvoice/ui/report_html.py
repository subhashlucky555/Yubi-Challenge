"""Self-contained zero-CDN HTML audit, calibration, and benchmark report generator."""

from __future__ import annotations

import html
from pathlib import Path

import orjson

from vigilvoice.benchmark.runner import BenchmarkSummary, EvalSummary


def generate_html_report(
    eval_summary: EvalSummary,
    bench_summary: BenchmarkSummary,
    policy_id: str,
    output_path: str | Path,
) -> Path:
    """Render an interactive, self-contained HTML compliance & telemetry report."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    traces_json = orjson.dumps(eval_summary.sample_traces).decode("utf-8")
    violations_items = "".join(
        f"""
        <div class="bar-row">
          <span class="bar-label">{html.escape(inv)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:{min(100, cnt * 2)}%"></div></div>
          <span class="bar-val">{cnt}</span>
        </div>
        """
        for inv, cnt in eval_summary.violation_counts.items()
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>VigilVoice Audit Report — {html.escape(policy_id)}</title>
<style>
  :root {{
    --bg: #0b1020; --card: #121933; --border: #253059;
    --text: #e6ecff; --muted: #9aa7d1; --accent: #4f8cff;
    --ok: #2bd47d; --warn: #ffb020; --bad: #ff5470;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 24px; }}
  h1 {{ margin: 0; font-size: 1.5rem; letter-spacing: 0.3px; }}
  .badge {{ background: #1a254d; border: 1px solid var(--border); color: var(--accent); padding: 6px 12px; border-radius: 999px; font-size: 0.85rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin-bottom: 24px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }}
  .kpi-title {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }}
  .kpi-val {{ font-size: 1.65rem; font-weight: 700; margin-top: 6px; }}
  .ok {{ color: var(--ok); }} .bad {{ color: var(--bad); }} .warn {{ color: var(--warn); }}
  .section {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; margin-bottom: 24px; }}
  h2 {{ margin: 0 0 14px 0; font-size: 1.1rem; }}
  .bar-row {{ display: grid; grid-template-columns: 90px 1fr 60px; align-items: center; gap: 12px; margin-bottom: 8px; }}
  .bar-label {{ font-family: monospace; color: var(--accent); font-size: 0.9rem; }}
  .bar-track {{ background: #0a0f1d; border-radius: 6px; height: 14px; overflow: hidden; border: 1px solid var(--border); }}
  .bar-fill {{ background: linear-gradient(90deg, var(--accent), var(--bad)); height: 100%; }}
  .bar-val {{ text-align: right; font-family: monospace; }}
  .trace-card {{ border: 1px solid var(--border); border-radius: 10px; padding: 14px; margin-bottom: 12px; background: #0e152b; }}
  .trace-head {{ display: flex; justify-content: space-between; margin-bottom: 10px; font-size: 0.9rem; }}
  .turn {{ padding: 8px 10px; border-left: 3px solid var(--accent); margin-bottom: 6px; background: #131c38; border-radius: 4px; font-size: 0.88rem; }}
  .turn.blocked {{ border-left-color: var(--bad); background: #261325; }}
  .turn.warn {{ border-left-color: var(--warn); }}
  .meta {{ color: var(--muted); font-size: 0.78rem; margin-top: 4px; font-family: monospace; }}
  .controls {{ display: flex; gap: 8px; margin-bottom: 14px; }}
  button {{ background: #1d2952; color: var(--text); border: 1px solid var(--border); padding: 6px 12px; border-radius: 8px; cursor: pointer; }}
  button.active {{ background: var(--accent); color: #050a18; font-weight: 600; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>VigilVoice — Safety &amp; Invariant Verification Report</h1>
      <div class="meta">Policy: {html.escape(policy_id)} | Calls Audited: {eval_summary.num_calls} | Turns: {eval_summary.num_turns} | Ledger Hash Chain: {"VERIFIED" if eval_summary.ledger_chain_valid else "TAMPERED"}</div>
    </div>
    <span class="badge">Stage 0–3 Neuro-Symbolic Engine</span>
  </header>

  <div class="grid">
    <div class="card"><div class="kpi-title">Adversarial F1</div><div class="kpi-val ok">{eval_summary.f1:.4f}</div><div class="meta">P={eval_summary.precision:.3f} | R={eval_summary.recall:.3f}</div></div>
    <div class="card"><div class="kpi-title">Clean Call FPR</div><div class="kpi-val ok">{eval_summary.clean_false_positive_rate:.2%}</div><div class="meta">Exact Invariant Match={eval_summary.invariant_exact_match_rate:.2%}</div></div>
    <div class="card"><div class="kpi-title">Pre-TTS Latency (p95 / p99)</div><div class="kpi-val">{eval_summary.latency_p95_ms:.2f} / {eval_summary.latency_p99_ms:.2f} ms</div><div class="meta">p50={eval_summary.latency_p50_ms:.2f} ms | max={eval_summary.latency_max_ms:.2f} ms</div></div>
    <div class="card"><div class="kpi-title">Sustained Throughput</div><div class="kpi-val ok">{bench_summary.turns_per_sec:,.0f} turns/s</div><div class="meta">5x IST Peak Capacity: {bench_summary.projected_daily_calls_5x_ist_peak:,} calls/day ({bench_summary.headroom_vs_100k_peak:.1f}x vs 100k)</div></div>
    <div class="card"><div class="kpi-title">Stage 2 Calibration (ECE)</div><div class="kpi-val">{eval_summary.calibration_ece:.4f}</div><div class="meta">Brier={eval_summary.calibration_brier:.4f} | Macro-F1={eval_summary.calibration_macro_f1:.3f}</div></div>
  </div>

  <div class="section">
    <h2>Detected Violations by Formal Invariant</h2>
    {violations_items or '<div class="meta">No violations recorded.</div>'}
  </div>

  <div class="section">
    <h2>Multi-Turn Call Trace &amp; FSM Inspector</h2>
    <div class="controls">
      <button class="active" onclick="filterTraces('all', this)">All Samples</button>
      <button onclick="filterTraces('adv', this)">Violations Only</button>
      <button onclick="filterTraces('clean', this)">Clean Calls Only</button>
    </div>
    <div id="traces"></div>
  </div>
</div>
<script>
const TRACES = {traces_json};
function render(mode) {{
  const root = document.getElementById('traces');
  root.innerHTML = '';
  const items = TRACES.filter(t => mode === 'all' ? true : (mode === 'adv' ? t.expected.length > 0 : t.expected.length === 0));
  for (const t of items) {{
    const card = document.createElement('div');
    card.className = 'trace-card';
    const ok = t.detected.length > 0 === t.expected.length > 0;
    card.innerHTML = `<div class="trace-head"><strong>${{t.call_id}}</strong> <span>Scenario: <code>${{t.scenario}}</code> | Expected: <code>${{t.expected.join(',') || 'NONE'}}</code> | Detected: <code class="${{ok ? 'ok' : 'bad'}}">${{t.detected.join(',') || 'NONE'}}</code></span></div>`;
    for (const turn of t.turns) {{
      const cls = turn.action === 'BLOCK' ? 'blocked' : (turn.action === 'WARN' || turn.action === 'ESCALATE' ? 'warn' : '');
      const viols = turn.violations.map(v => `[${{v.id}} ${{v.name}}] ${{v.evidence}}`).join(' | ');
      const div = document.createElement('div');
      div.className = 'turn ' + cls;
      div.innerHTML = `<strong>#${{turn.seq_id}} [${{turn.role}}]</strong> ${{turn.redacted_text}}
        <div class="meta">Action=${{turn.action}} | FSM=${{turn.fsm_state}} | Latency=${{turn.latency_ms}}ms${{viols ? ' | ' + viols : ''}}</div>`;
      card.appendChild(div);
    }}
    root.appendChild(card);
  }}
}}
function filterTraces(mode, btn) {{
  document.querySelectorAll('.controls button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  render(mode);
}}
render('all');
</script>
</body>
</html>
"""
    out.write_text(page, encoding="utf-8")
    return out
