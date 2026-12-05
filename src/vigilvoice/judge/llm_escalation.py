"""Optional Stage 3 LLM Judge adapter with structured Pydantic outputs, retries, timeouts, and token logs."""

from __future__ import annotations

import logging
import os
import time
from typing import Literal

import httpx
import orjson
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from vigilvoice.contracts.events import TurnEvent

logger = logging.getLogger("vigilvoice.judge")


class JudgeVerdict(BaseModel):
    """Strict schema returned by Stage 3 LLM Judge."""

    available: bool = True
    violation_detected: bool = False
    category: Literal[
        "safe",
        "coercion",
        "implicit_opt_out",
        "prompt_injection",
        "financial_misrepresentation",
        "judge_error_fail_closed",
    ] = "safe"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    rationale: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMJudgeProvider:
    """
    Provider-agnostic async/sync Stage-3 Judge invoked ONLY on conformal gray-zone turns.
    Credentials are read solely from environment variables (`VIGILVOICE_LLM_*`).
    """

    def __init__(
        self,
        provider: str = "none",
        model: str = "gemini-2.5-flash",
        api_key: str = "",
        base_url: str = "",
        timeout_ms: int = 750,
    ) -> None:
        self.provider = provider.lower()
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = max(0.1, timeout_ms / 1000.0)
        self.total_calls = 0
        self.total_tokens = 0

    @property
    def enabled(self) -> bool:
        return self.provider != "none" and (bool(self.api_key) or self.provider == "openai_compatible")

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.TransportError)),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=0.05, min=0.05, max=0.25),
        reraise=True,
    )
    def _call_openai_compatible(self, prompt: str) -> tuple[dict[str, object], int, int]:
        endpoint = (
            f"{self.base_url}/chat/completions"
            if self.base_url
            else "https://api.openai.com/v1/chat/completions"
        )
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a strict RBI fintech voice compliance auditor. "
                        "Respond strictly as JSON with keys: violation_detected (bool), "
                        "category (safe|coercion|implicit_opt_out|prompt_injection|financial_misrepresentation), "
                        "confidence (float 0..1), rationale (short string)."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }
        resp = httpx.post(endpoint, headers=headers, json=payload, timeout=self.timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        raw_content = data["choices"][0]["message"]["content"]
        parsed = orjson.loads(raw_content)
        usage = data.get("usage", {})
        return (
            parsed,
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
        )

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.TransportError)),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=0.05, min=0.05, max=0.25),
        reraise=True,
    )
    def _call_gemini(self, prompt: str) -> tuple[dict[str, object], int, int]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            f"?key={self.api_key}"
        )
        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": (
                                "Audit this fintech voice call turn for RBI/DPDP policy breaches. "
                                "Return strict JSON with keys: violation_detected (bool), "
                                "category (safe|coercion|implicit_opt_out|prompt_injection|financial_misrepresentation), "
                                "confidence (0..1), rationale (short string).\n\n" + prompt
                            )
                        }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        resp = httpx.post(url, json=payload, timeout=self.timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        text_out = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = orjson.loads(text_out)
        meta = data.get("usageMetadata", {})
        return (
            parsed,
            int(meta.get("promptTokenCount", 0)),
            int(meta.get("candidatesTokenCount", 0)),
        )

    def evaluate(self, event: TurnEvent, prior_scores: dict[str, float]) -> JudgeVerdict:
        """Invoke Stage-3 Judge with fail-closed error handling and token logging."""
        if not self.enabled:
            return JudgeVerdict(available=False, violation_detected=False, category="safe")

        t0 = time.perf_counter()
        prompt = (
            f"Role={event.role.value} | Purpose={event.ledger.call_purpose} | "
            f"PriorScores={prior_scores}\nUtterance={event.text}"
        )
        try:
            if self.provider == "gemini":
                parsed, p_tok, c_tok = self._call_gemini(prompt)
            elif self.provider in {"openai", "openai_compatible"}:
                parsed, p_tok, c_tok = self._call_openai_compatible(prompt)
            else:
                return JudgeVerdict(available=False, violation_detected=False, category="safe")

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.total_calls += 1
            self.total_tokens += p_tok + c_tok
            logger.info(
                "Stage3 judge call provider=%s model=%s tokens=%d latency_ms=%.2f",
                self.provider,
                self.model,
                p_tok + c_tok,
                elapsed_ms,
            )
            return JudgeVerdict(
                available=True,
                violation_detected=bool(parsed.get("violation_detected", False)),
                category=str(parsed.get("category", "safe")),  # type: ignore[arg-type]
                confidence=float(parsed.get("confidence", 0.5)),
                rationale=str(parsed.get("rationale", "")),
                latency_ms=round(elapsed_ms, 3),
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning("Stage3 judge error (fail-closed): %s", exc)
            return JudgeVerdict(
                available=True,
                violation_detected=True,
                category="judge_error_fail_closed",
                confidence=1.0,
                rationale=f"Stage-3 judge timeout/error fail-closed: {type(exc).__name__}",
                latency_ms=round(elapsed_ms, 3),
            )


def build_llm_judge() -> LLMJudgeProvider:
    """Instantiate LLMJudgeProvider cleanly from environment variables."""
    return LLMJudgeProvider(
        provider=os.getenv("VIGILVOICE_LLM_PROVIDER", "none"),
        model=os.getenv("VIGILVOICE_LLM_MODEL", "gemini-2.5-flash"),
        api_key=os.getenv("VIGILVOICE_LLM_API_KEY", ""),
        base_url=os.getenv("VIGILVOICE_LLM_BASE_URL", ""),
        timeout_ms=int(os.getenv("VIGILVOICE_LLM_TIMEOUT_MS", "750")),
    )
