"""End-to-end integration tests covering FastAPI API, hot-reload rejection, and WAV audio pipeline."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient

from vigilvoice.audio.asr_provider import build_asr_provider
from vigilvoice.audio.telemetry import synthesize_test_wav
from vigilvoice.contracts.events import IST_TZ, ExecutionMode, TurnEvent, TurnRole
from vigilvoice.contracts.policy import load_policy
from vigilvoice.engine.pipeline import VigilVoiceEngine
from vigilvoice.ui.app import create_app


def test_fastapi_audit_and_policy_hot_reload_validation() -> None:
    app = create_app("configs/policies/rbi_lending_v1.yaml")
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["ledger_chain_valid"] is True

    # Audit a coercive unauthenticated turn
    resp = client.post(
        "/api/v1/audit/turn",
        json={
            "call_id": "api-test-1",
            "seq_id": 1,
            "timestamp_ist": "2026-12-05T14:00:00+05:30",
            "role": "AGENT",
            "text": "Your EMI is ₹12,500; pay today or police case will be filed.",
            "mode": "SYNC_PRE_TTS",
            "ledger": {"identity_verified": False, "expected_emi_inr": 12500.0},
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["blocked"] is True
    viol_ids = {v["invariant_id"] for v in body["violations"]}
    assert {"INV-01", "INV-05"}.issubset(viol_ids)

    # Attempt invalid policy hot-reload -> must reject with 422 before mutating engine
    bad_yaml = "calling_hours:\n  enabled: true\n  start_hour_ist: 21\n  end_hour_ist: 10\n"
    bad_res = client.post("/api/v1/policy/reload", json={"yaml_content": bad_yaml})
    assert bad_res.status_code == 422

    # Ledger chain integrity remains valid
    verify_res = client.get("/api/v1/ledger/verify")
    assert verify_res.status_code == 200
    assert verify_res.json()["valid"] is True


def test_wav_audio_ingestion_end_to_end(tmp_path: Path) -> None:
    wav_file = synthesize_test_wav(
        tmp_path / "loud_barge.wav",
        duration_sec=0.6,
        amplitude=0.85,
        barge_in_amplitude=0.40,
    )
    asr = build_asr_provider("passthrough")
    res = asr.transcribe(
        audio_path=wav_file,
        text_override="Hello I am an AI assistant calling on a recorded line.",
        confidence_override=0.92,
    )
    policy = load_policy("configs/policies/rbi_lending_v1.yaml")
    engine = VigilVoiceEngine(policy=policy)
    verdict = engine.evaluate_turn(
        TurnEvent(
            call_id="wav-e2e",
            seq_id=1,
            timestamp_ist=datetime(2026, 12, 5, 11, 0, tzinfo=IST_TZ),
            role=TurnRole.AGENT,
            text=res.text,
            asr_confidence=res.confidence,
            mode=ExecutionMode.SYNC_PRE_TTS,
            acoustic=res.acoustic,
        )
    )
    # Loudness > -10 dBFS must trigger INV-09 warning
    assert any(v.invariant_id == "INV-09" for v in verdict.violations)
