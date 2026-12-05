"""Stage -1 audio DSP telemetry and pluggable ASR providers."""

from vigilvoice.audio.asr_provider import (
    ASRResult,
    ASRProvider,
    CloudASRProvider,
    FasterWhisperProvider,
    TranscriptPassthroughProvider,
    build_asr_provider,
)
from vigilvoice.audio.telemetry import analyze_pcm_telemetry, analyze_wav_file, synthesize_test_wav

__all__ = [
    "ASRProvider",
    "ASRResult",
    "CloudASRProvider",
    "FasterWhisperProvider",
    "TranscriptPassthroughProvider",
    "analyze_pcm_telemetry",
    "analyze_wav_file",
    "build_asr_provider",
    "synthesize_test_wav",
]
