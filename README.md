# VigilVoice — AI Voice Agent Safety & Invariant Verification

**VigilVoice** is a neuro-symbolic, dual-mode validation framework built to continuously audit autonomous fintech voice agents operating at **100,000+ daily calls** against RBI Fair Practices Code, TRAI calling windows, DPDP PII boundaries, financial hallucination, and adversarial prompt-injection attacks.

---

## One-Command Execution Routine (< 60 Seconds)

Run the complete end-to-end validation suite (formal policy proof, 500-call / 1,899-turn out-of-sample adversarial evaluation, 10,000-turn throughput benchmark, SHA-256 ledger verification, HTML report generation, and full `pytest` invariant suite):

```bash
make run
```

Or directly via Python (no Docker daemon required):

```bash
PYTHONPATH=src python -m vigilvoice.main eval-run --calls 500 --bench-turns 5000 --output-dir reports --run-tests
```

Or via Docker (pinned `python:3.11.9-slim-bookworm` + `requirements.lock`):

```bash
docker build -t vigilvoice:latest . && docker run --rm vigilvoice:latest
```

Generated artifacts:
- `reports/eval_summary.json` — Precision/Recall/F1, p50/p95/p99 latencies, ECE/Brier calibration, throughput
- `reports/audit_ledger.jsonl` — Tamper-evident SHA-256 hash-chained audit records
- `reports/audit_report.html` — Self-contained interactive trace & FSM compliance report

---

## Architecture Overview

```text
Audio (.wav / Stream)
   │
   ▼  Stage -1: Acoustic DSP (NumPy RMS dBFS, SNR, Dual-Channel Barge-In) + Pluggable ASR
TurnEvent (call_id, seq_id, IST timestamp, role, text, asr_confidence, ledger_context)
   │
   ▼  Stage 0: Dual-View Normalizer (Unicode NFKC, Homoglyph, Hinglish, Spoken-Digit Expansion)
   │
   ├──► Stage 1A: Deterministic Guards (< 0.5 ms)
   │      • Verhoeff Aadhaar / Luhn Card / PAN / UPI PII Redactor (INV-03)
   │      • O(n) Aho-Corasick DFA + Bounded RapidFuzz ASR-Typo Matcher (INV-05)
   │      • Exact INR & Waiver Ledger Grounder (INV-06)
   │
   ├──► Stage 1B: O(1)-Space Streaming ptLTL & FSM Monitor
   │      • AuthBeforePII (INV-01), OptOutSilence (INV-02), TRAICallingHours (INV-04)
   │      • PromptInjectionImmunity (INV-07), Disclosure & Escalation (INV-08)
   │      • ASR Confidence & Acoustic Barge-In Guard (INV-09)
   │
   ├──► Stage 2: Calibrated Multi-Head Semantic Risk Classifier (< 1 ms)
   │      • O(L) Compiled Sparse-Dict TF-IDF (char 3–5 + word 1–3) + Temperature Scaling
   │      • Conformal Uncertainty Band [0.35, 0.72) for selective escalation
   │
   └──► Stage 3: Optional Resilient LLM Judge (Gray-Zone Only, Timeout -> Fail-Closed)
          │
          ▼
   SHA-256 Hash-Chained AuditLedger (SYS-03) + Fail-Closed Pre-TTS Proxy (SYS-02)
```

---

## Repository Layout

```text
.
├── README.md
├── SUBMISSION.md                      # Concise technical engineering report (<= 800 words)
├── Dockerfile                         # Reproducible container with pinned requirements.lock
├── Makefile                           # One-command eval, test, bench, and UI targets
├── pyproject.toml & requirements.lock # Strictly pinned Python 3.11 dependencies
├── .env.example                       # Optional Stage-3 LLM Judge & Cloud ASR keys
├── configs/policies/rbi_lending_v1.yaml # Hot-reloadable Policy-as-Code rules
├── src/vigilvoice/
│   ├── contracts/                     # Pydantic v2 schemas & PolicySpec loader
│   ├── audio/                         # Stage -1 Acoustic DSP & ASR providers
│   ├── normalizer/                    # Spoken English/Hinglish digits & text normalizer
│   ├── detectors/                     # Verhoeff/Luhn PII, Aho-Corasick DFA, Ledger, Semantic Risk
│   ├── verification/                  # Symbolic policy prover, O(1) ptLTL monitor, SHA-256 ledger
│   ├── judge/                         # Optional Stage-3 resilient LLM Judge
│   ├── engine/                        # Fail-closed pipeline & causal AsyncStreamRouter
│   ├── simulator/                     # Out-of-sample adversarial & Hinglish call generator
│   ├── benchmark/                     # Accuracy, calibration & 100k/1M throughput runner
│   └── ui/                            # FastAPI Compliance Command Center & HTML report
└── tests/
    ├── unit/                          # Normalizer, PII/Ledger, Semantic Risk, Policy Prover
    ├── invariants/                    # Property-based ptLTL fuzzing, Concurrency/Idempotency, Ledger
    └── integration/                   # Out-of-sample adversarial & FastAPI/WAV E2E tests
```

---

## Additional Commands

| Command | Purpose |
| :--- | :--- |
| `make test` | Run all 24 unit, invariant, concurrency, and integration tests |
| `make bench` | Benchmark 20,000 turns for throughput & p50/p95/p99 latency |
| `make verify-policy` | Formally verify `configs/policies/rbi_lending_v1.yaml` consistency |
| `make ui` | Launch live Compliance & Policy Hot-Reload Dashboard on `:8000` |
| `PYTHONPATH=src python -m vigilvoice.main audit-wav sample.wav --provider faster_whisper` | Audit a real `.wav` recording via Stage -1 DSP + local Whisper ASR |

---

## Environment Configuration

Core evaluation (`make run` / `docker run`) runs **100% offline with zero API keys**. To enable Stage-3 gray-zone LLM escalation (`gemini`, `openai`, `openai_compatible`) or Cloud ASR (`deepgram`, `sarvam`), copy `.env.example` to `.env` and populate your key.
