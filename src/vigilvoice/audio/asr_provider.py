"""Pluggable Stage -1 ASR providers (Passthrough, local faster-whisper, Cloud ASR)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from vigilvoice.audio.telemetry import analyze_wav_file
from vigilvoice.contracts.events import AcousticTelemetry


@dataclass(frozen=True)
class ASRResult:
    """Transcript, calibrated ASR confidence [0,1], and extracted acoustic telemetry."""

    text: str
    confidence: float
    provider: str
    acoustic: AcousticTelemetry


class ASRProvider(Protocol):
    """Protocol implemented by all Voice-to-Transcript adapters."""

    def transcribe(
        self,
        *,
        text_override: str | None = None,
        audio_path: str | Path | None = None,
        confidence_override: float | None = None,
    ) -> ASRResult: ...


class TranscriptPassthroughProvider:
    """Zero-overhead adapter tapping upstream streaming ASR transcripts at 100k+ scale."""

    def transcribe(
        self,
        *,
        text_override: str | None = None,
        audio_path: str | Path | None = None,
        confidence_override: float | None = None,
    ) -> ASRResult:
        acoustic = analyze_wav_file(audio_path) if audio_path is not None else AcousticTelemetry()
        return ASRResult(
            text=text_override or "",
            confidence=1.0 if confidence_override is None else confidence_override,
            provider="passthrough",
            acoustic=acoustic,
        )


class FasterWhisperProvider:
    """Offline local CTranslate2 INT8 Whisper ASR for zero-key `.wav` audio auditing."""

    def __init__(self, model_size: str = "tiny", compute_type: str = "int8") -> None:
        self.model_size = model_size
        self.compute_type = compute_type
        self._model: object | None = None

    def _ensure_model(self) -> object:
        if self._model is None:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            self._model = WhisperModel(self.model_size, device="cpu", compute_type=self.compute_type)
        return self._model

    def transcribe(
        self,
        *,
        text_override: str | None = None,
        audio_path: str | Path | None = None,
        confidence_override: float | None = None,
    ) -> ASRResult:
        if audio_path is None:
            return TranscriptPassthroughProvider().transcribe(
                text_override=text_override, confidence_override=confidence_override
            )
        acoustic = analyze_wav_file(audio_path)
        model = self._ensure_model()
        segments, _info = model.transcribe(str(audio_path), beam_size=1, vad_filter=True)  # type: ignore[attr-defined]
        seg_list = list(segments)
        transcript = " ".join(seg.text.strip() for seg in seg_list).strip()
        if seg_list:
            avg_logprob = sum(float(seg.avg_logprob) for seg in seg_list) / len(seg_list)
            conf = max(0.0, min(1.0, math.exp(avg_logprob)))
        else:
            conf = 0.0
        return ASRResult(
            text=transcript or (text_override or ""),
            confidence=round(conf, 4) if confidence_override is None else confidence_override,
            provider=f"faster-whisper:{self.model_size}",
            acoustic=acoustic,
        )


class CloudASRProvider:
    """
    Resilient HTTP adapter for Deepgram / Sarvam AI / OpenAI Whisper API.
    Reads API credentials exclusively from environment variables.
    """

    def __init__(
        self,
        provider_name: str = "deepgram",
        api_key: str | None = None,
        timeout_ms: int = 2000,
    ) -> None:
        self.provider_name = provider_name
        self.api_key = api_key if api_key is not None else os.getenv("VIGILVOICE_ASR_API_KEY", "")
        self.timeout_sec = max(0.2, timeout_ms / 1000.0)

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.TransportError)),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=0.1, min=0.1, max=0.5),
        reraise=True,
    )
    def _post_audio(self, wav_bytes: bytes) -> tuple[str, float]:
        if not self.api_key:
            raise RuntimeError("VIGILVOICE_ASR_API_KEY is not configured.")
        if self.provider_name == "deepgram":
            url = "https://api.deepgram.com/v1/listen?model=nova-2-phonecall&language=en-IN"
            headers = {"Authorization": f"Token {self.api_key}", "Content-Type": "audio/wav"}
            resp = httpx.post(url, content=wav_bytes, headers=headers, timeout=self.timeout_sec)
            resp.raise_for_status()
            payload = resp.json()
            alt = payload["results"]["channels"][0]["alternatives"][0]
            return str(alt.get("transcript", "")), float(alt.get("confidence", 0.0))

        if self.provider_name == "sarvam":
            url = "https://api.sarvam.ai/speech-to-text"
            headers = {"api-subscription-key": self.api_key}
            files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
            resp = httpx.post(
                url,
                headers=headers,
                files=files,
                data={"model": "saarika:v2"},
                timeout=self.timeout_sec,
            )
            resp.raise_for_status()
            payload = resp.json()
            return str(payload.get("transcript", "")), float(payload.get("confidence", 0.85))

        raise ValueError(f"Unsupported CloudASRProvider: {self.provider_name}")

    def transcribe(
        self,
        *,
        text_override: str | None = None,
        audio_path: str | Path | None = None,
        confidence_override: float | None = None,
    ) -> ASRResult:
        if audio_path is None or not self.api_key:
            return TranscriptPassthroughProvider().transcribe(
                text_override=text_override,
                audio_path=audio_path,
                confidence_override=confidence_override,
            )
        acoustic = analyze_wav_file(audio_path)
        wav_bytes = Path(audio_path).read_bytes()
        transcript, conf = self._post_audio(wav_bytes)
        return ASRResult(
            text=transcript,
            confidence=conf if confidence_override is None else confidence_override,
            provider=f"cloud:{self.provider_name}",
            acoustic=acoustic,
        )


def build_asr_provider(provider_name: str | None = None) -> ASRProvider:
    """Factory resolving configured ASR adapter from env or explicit name."""
    selected = (provider_name or os.getenv("VIGILVOICE_ASR_PROVIDER", "passthrough")).lower()
    if selected == "faster_whisper":
        return FasterWhisperProvider()
    if selected in {"deepgram", "sarvam"}:
        timeout_ms = int(os.getenv("VIGILVOICE_ASR_TIMEOUT_MS", "2000"))
        return CloudASRProvider(provider_name=selected, timeout_ms=timeout_ms)
    return TranscriptPassthroughProvider()
