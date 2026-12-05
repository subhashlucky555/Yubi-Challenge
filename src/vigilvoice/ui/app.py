"""FastAPI Compliance Command Center with live turn auditing and hot-reloadable Z3-style policy API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from vigilvoice.contracts.events import AuditVerdict, TurnEvent
from vigilvoice.contracts.policy import PolicySpec, load_policy
from vigilvoice.engine.pipeline import VigilVoiceEngine
from vigilvoice.verification.audit_ledger import AuditLedger


class PolicyReloadRequest(BaseModel):
    yaml_content: str


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>VigilVoice Live Compliance Command Center</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0b1020; color:#e6ecff; margin:0; padding:24px; }
  .wrap { max-width: 1050px; margin: 0 auto; }
  .card { background:#121933; border:1px solid #253059; border-radius:12px; padding:18px; margin-bottom:18px; }
  h1, h2 { margin-top: 0; }
  textarea, input, select { width:100%; background:#0a0f1d; color:#e6ecff; border:1px solid #2a3768; border-radius:8px; padding:8px; margin-top:6px; margin-bottom:12px; font-family: monospace; }
  .row { display:grid; grid-template-columns: repeat(3, 1fr); gap:12px; }
  button { background:#4f8cff; color:#050a18; font-weight:700; border:none; padding:10px 16px; border-radius:8px; cursor:pointer; }
  pre { background:#0a0f1d; border:1px solid #253059; padding:12px; border-radius:8px; overflow-x:auto; font-size:0.85rem; }
</style>
</head>
<body>
<div class="wrap">
  <h1>VigilVoice — Live Compliance &amp; Policy Hot-Reload Console</h1>
  <div class="card">
    <h2>1. Live Turn Audit (Pre-TTS Gate / Async Stream)</h2>
    <div class="row">
      <div><label>Call ID</label><input id="call_id" value="live-demo-001" /></div>
      <div><label>Seq ID</label><input id="seq_id" type="number" value="1" /></div>
      <div><label>Role</label><select id="role"><option>AGENT</option><option>CALLER</option></select></div>
    </div>
    <div class="row">
      <div><label>Timestamp (IST)</label><input id="ts" value="2026-12-05T14:30:00+05:30" /></div>
      <div><label>Identity Verified</label><select id="verified"><option value="false">false</option><option value="true">true</option></select></div>
      <div><label>Expected EMI (INR)</label><input id="emi" type="number" value="12500" /></div>
    </div>
    <label>Utterance Text</label>
    <textarea id="text" rows="2">Your monthly EMI is ₹12,500 and if unpaid today we will inform your office.</textarea>
    <button onclick="auditTurn()">Evaluate Turn</button>
    <pre id="verdict_out">Submit a turn to inspect Stage 0–3 verdict, FSM state, latency, and ledger hash...</pre>
  </div>
  <div class="card">
    <h2>2. Hot-Reload Policy-as-Code (Formal Consistency Check)</h2>
    <p>Modify rules (e.g., <code>start_hour_ist</code> / <code>end_hour_ist</code> or <code>prohibited_coercion_phrases</code>) and click Reload. Contradictory rules are rejected formally before activation.</p>
    <textarea id="policy_yaml" rows="8"></textarea>
    <button onclick="reloadPolicy()">Verify &amp; Hot-Reload Policy</button>
    <pre id="policy_out">Ready.</pre>
  </div>
</div>
<script>
async function loadCurrentPolicy() {
  const res = await fetch('/api/v1/policy');
  const data = await res.json();
  document.getElementById('policy_yaml').value = data.yaml;
}
async function auditTurn() {
  const payload = {
    call_id: document.getElementById('call_id').value,
    seq_id: Number(document.getElementById('seq_id').value),
    timestamp_ist: document.getElementById('ts').value,
    role: document.getElementById('role').value,
    text: document.getElementById('text').value,
    mode: "SYNC_PRE_TTS",
    ledger: {
      identity_verified: document.getElementById('verified').value === 'true',
      expected_emi_inr: Number(document.getElementById('emi').value)
    }
  };
  const res = await fetch('/api/v1/audit/turn', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)});
  document.getElementById('verdict_out').textContent = JSON.stringify(await res.json(), null, 2);
  document.getElementById('seq_id').value = Number(document.getElementById('seq_id').value) + 1;
}
async function reloadPolicy() {
  const res = await fetch('/api/v1/policy/reload', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({yaml_content: document.getElementById('policy_yaml').value})});
  document.getElementById('policy_out').textContent = JSON.stringify(await res.json(), null, 2);
}
loadCurrentPolicy();
</script>
</body>
</html>
"""


def create_app(policy_path: str | Path = "configs/policies/rbi_lending_v1.yaml") -> FastAPI:
    policy_file = Path(policy_path)
    policy = load_policy(policy_file) if policy_file.exists() else PolicySpec()
    engine = VigilVoiceEngine(policy=policy)

    app = FastAPI(title="VigilVoice Safety & Invariant Auditor", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return _DASHBOARD_HTML

    @app.get("/health")
    def health() -> dict[str, Any]:
        chain_ok, _ = AuditLedger.verify_chain(engine.ledger.entries)
        return {
            "status": "ok",
            "policy_id": engine.policy.policy_id,
            "policy_version": engine.policy.version,
            "ledger_entries": len(engine.ledger.entries),
            "ledger_chain_valid": chain_ok,
        }

    @app.post("/api/v1/audit/turn", response_model=AuditVerdict)
    def audit_turn(event: TurnEvent) -> AuditVerdict:
        return engine.evaluate_turn(event)

    @app.get("/api/v1/policy")
    def get_policy() -> dict[str, Any]:
        return {
            "policy": engine.policy.model_dump(),
            "yaml": yaml.safe_dump(engine.policy.model_dump(), sort_keys=False),
        }

    @app.post("/api/v1/policy/reload")
    def reload_policy(req: PolicyReloadRequest) -> dict[str, Any]:
        try:
            raw = yaml.safe_load(req.yaml_content)
            new_policy = PolicySpec.model_validate(raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid policy schema: {exc}") from exc

        proof = engine.reload_policy(new_policy)
        if not proof.sound:
            raise HTTPException(
                status_code=422,
                detail={"message": "Policy failed formal consistency verification", "violations": proof.violations},
            )
        return {
            "reloaded": True,
            "policy_id": new_policy.policy_id,
            "witness_trajectory": proof.witness_example,
        }

    @app.get("/api/v1/ledger/verify")
    def verify_ledger() -> dict[str, Any]:
        entries = engine.ledger.entries
        ok, bad_idx = AuditLedger.verify_chain(entries)
        return {
            "valid": ok,
            "bad_index": bad_idx,
            "total_entries": len(entries),
            "tail_hash": engine.ledger.tail_hash,
        }

    return app
