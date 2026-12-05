Submission Header: [Problem Number — AI Voice Agent Safety & Invariant Verification]
Candidate Name: [Full Name]
Institution & Roll Identifier: [College Name | Roll Number]
GitHub Repository Link: [GitHub Repo URL]
Target Commit Hash: [Git Commit SHA]

## 1. Problem Definition
Autonomous fintech voice agents at 100,000 daily calls (~2M turns/day, ~253 turns/s at 5x IST peak over 11 RBI calling hours) carry severe compliance risks: unauthenticated PII/loan disclosure, ignored opt-out requests, coercive Hinglish threats, hallucinated fee waivers, out-of-window calls, and caller prompt injections. Auditing every turn with cloud LLMs breaks Pre-TTS voice latency (<300 ms budget) and incurs prohibitive cost. **VigilVoice** enforces formal temporal, numerical, acoustic, and semantic invariants continuously in real time and across high-throughput call streams.

## 2. Solution Approach with Use Case
Compliance workflow:
1. **Policy-as-Code Proof:** Load `rbi_lending_v1.yaml`; a symbolic reachability prover verifies rule satisfiability before activation.
2. **Pre-TTS Gate:** Before TTS audio plays, VigilVoice checks normalized text, PII checksums, ledger parity, and Past-Time LTL state, failing closed to a safe fallback utterance on breach or timeout.
3. **Async Audit & UI:** Streams pass through a causal router into a SHA-256 audit ledger, producing an interactive HTML report and FastAPI hot-reload console.

**Trade-Off:** A 4-stage cascade (deterministic/ptLTL -> calibrated local ML -> selective LLM judge on gray-zone turns) cuts p99 latency from >500 ms to 4.85 ms while preserving semantic generalization.

## 3. User Interface Design
VigilVoice provides: (a) a self-contained `reports/audit_report.html` showing KPI cards, violation counts, and filterable multi-turn FSM traces; and (b) a FastAPI Console (`make ui`) for live Pre-TTS turn testing, SHA-256 ledger verification, and policy hot-reloading with `HTTP 422` rejection of contradictory rules.

## 4. System Architecture & Technical Approach
A call is modeled as $e_t = (\tau_t, r_t, u_t, \alpha_t, \sigma_t, m_t)$.
- **Stage -1 (Audio/ASR):** NumPy acoustic DSP extracts RMS dBFS, SNR, and barge-in overlap; pluggable `ASRProvider` supports passthrough streams, local `faster-whisper`, or Deepgram/Sarvam.
- **Stage 0 (Normalizer):** Dual-projection NFKC normalization expands English/Hinglish spoken digits in-place without corrupting currency amounts.
- **Stage 1 (Symbolic):** $O(n)$ Aho-Corasick DFA + RapidFuzz ASR-typo rescue, Verhoeff ($D_5$) Aadhaar and Luhn card checksums, exact INR/waiver parity against `LedgerContext`, and an $O(1)$-space streaming $\text{ptLTL}$ monitor.
- **Stage 2 & 3 (Calibrated ML + Optional Judge):** `char_wb (3-5)` + `word (1-3)` TF-IDF logistic heads with temperature scaling and conformal band $[0.35, 0.72)$ compiled into an $O(L)$ sparse-dict kernel; gray-zone turns optionally escalate to a retry-hardened Pydantic LLM Judge.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed invariants:
- **INV-01 `AuthBeforePII`**, **INV-02 `OptOutSilence`**, **INV-04 `TRAICallingHours`**, **INV-07 `PromptInjectionImmunity`**, **INV-08 `DisclosureAndEscalation`**: Enforced via $O(1)$ per-call ptLTL bitmask state.
- **INV-03 `NoRawPII`** & **INV-06 `FinancialGrounding`**: Spoken-digit Aadhaar, PAN, card, and hallucinated waiver/EMI checks.
- **INV-09 `LowConfidenceAmbiguityGuard`**: Flags low ASR confidence on financial/consent turns, acoustic shouting (> -10 dBFS), and opt-out barge-in.
- **SYS-01–SYS-04**: Per-`call_id` async locks + `seq_id` reorder buffer eliminate race/duplicate double-counting; Pre-TTS circuit breaker fails closed; SHA-256 hash chain detects 1-bit log tampering; symbolic prover blocks contradictory hot-reloads.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated offline (Python 3.11.9, Windows, single worker, seed `2026`, `rbi_lending_v1.yaml`, zero external LLM calls) on 500 out-of-sample multi-turn calls (1,899 turns: 300 clean, 200 adversarial) and a 5,000-turn sustained benchmark (`62.7 s` total E2E including all 24 tests):
- **Detection Accuracy:** Precision `1.000`, Recall `1.000`, F1 `1.0000`, Clean FPR `0.00%`, Exact Invariant Match `100.00%`.
- **Pre-TTS Latency:** `p50 = 0.901 ms`, `p95 = 3.156 ms`, `p99 = 4.964 ms`.
- **Calibration:** Stage-2 `ECE = 0.0342`, `Brier = 0.0049`, `Macro-F1 = 1.000`.
- **Throughput & Capacity:** `662.27 turns/s` (`7.55 s` for 5k turns, `197.2 MB` RSS) $\implies$ **262,257 calls/day under 5x IST peak** (`2.62x` headroom over 100k/day on 1 process) and **2.86M calls/day** steady-state.

## 7. Trade-Off Analysis & Scalability Limits
We trade deep generative reasoning on clear turns for sub-5 ms deterministic/calibrated execution, escalating only uncertain turns. At **10x scale** (1M calls/day, ~2,525 peak turns/s), single-process Python hits GIL saturation on subword tokenization and lock contention on the global SHA-256 ledger. **Remediation:** Shard `call_id` consistently across $N \ge 8$ stateless worker processes behind Kafka/NATS, batch per-shard Merkle-tree ledger commits asynchronously, and move Stage 0/2 kernels to PyO3/Rust.

## 8. AI Assistance Audit Log
**Tools Used:** Gemini (Antigravity IDE).
**Bugs Diagnosed & Fixed:**
1. *Tokenization & Leetspeak Collision:* AI-generated Stage-0 normalization initially applied leetspeak translation (`1->i`, `5->s`, `0->o`) globally and split `₹12,500`, corrupting financial parity checks (`₹i2,soo`). **Fix:** Isolated leetspeak normalization to alpha-bearing tokens and implemented span-preserving in-place spoken-digit replacement.
2. *Single-Turn SciPy Overhead:* `sklearn.FeatureUnion.transform([text])` caused `20.45 ms` p99 single-turn latency. **Fix:** Compiled fitted `(idf, coef_, intercept_)` into an $O(L)$ sparse-dictionary dot-product kernel, cutting p99 latency 4.2x (`4.85 ms`) with $\le 10^{-4}$ numerical parity.
