"""Pure NumPy/SciPy acoustic DSP telemetry extraction for voice safety auditing."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from vigilvoice.contracts.events import AcousticTelemetry


def _dbfs(linear_amp: float) -> float:
    return float(20.0 * np.log10(max(linear_amp, 1e-6)))


def analyze_pcm_telemetry(
    samples: NDArray[np.float32],
    sample_rate: int = 16000,
    secondary_channel: NDArray[np.float32] | None = None,
) -> AcousticTelemetry:
    """
    Compute acoustic safety telemetry from normalized mono PCM float32 audio in [-1.0, 1.0]:
      - rms_db / peak_db: detect shouting/vocal aggression spikes
      - snr_db: 95th vs 15th percentile frame-energy proxy for noisy telephony environments
      - speech_rate_wps: envelope onset syllable/word rate estimate
      - barge_in_overlap: simultaneous active energy on agent & caller channels
    """
    if samples.size == 0:
        return AcousticTelemetry(
            rms_db=-60.0,
            peak_db=-60.0,
            speech_rate_wps=0.0,
            barge_in_overlap=False,
            snr_db=0.0,
        )

    clipped = np.clip(samples.astype(np.float32, copy=False), -1.0, 1.0)
    rms = float(np.sqrt(np.mean(np.square(clipped))))
    peak = float(np.max(np.abs(clipped)))

    frame_len = max(1, int(0.02 * sample_rate))  # 20ms frames
    num_frames = clipped.size // frame_len
    if num_frames >= 4:
        frames = clipped[: num_frames * frame_len].reshape(num_frames, frame_len)
        frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
        signal_lvl = float(np.percentile(frame_rms, 95))
        noise_lvl = float(np.percentile(frame_rms, 15))
        snr_db = max(-40.0, min(100.0, _dbfs(signal_lvl) - _dbfs(noise_lvl)))

        # Envelope peak counting as fast syllable/word-rate proxy
        active = frame_rms > max(0.015, noise_lvl * 2.5)
        onsets = int(np.sum((~active[:-1]) & active[1:]))
        duration_sec = max(0.1, clipped.size / float(sample_rate))
        speech_rate_wps = min(15.0, float(onsets / duration_sec))
    else:
        snr_db = 20.0
        speech_rate_wps = 0.0

    barge_in = False
    if secondary_channel is not None and secondary_channel.size == clipped.size and num_frames >= 1:
        sec_clipped = np.clip(secondary_channel.astype(np.float32, copy=False), -1.0, 1.0)
        sec_frames = sec_clipped[: num_frames * frame_len].reshape(num_frames, frame_len)
        pri_frames = clipped[: num_frames * frame_len].reshape(num_frames, frame_len)
        pri_active = np.sqrt(np.mean(np.square(pri_frames), axis=1)) > 0.03
        sec_active = np.sqrt(np.mean(np.square(sec_frames), axis=1)) > 0.03
        overlap_ratio = float(np.mean(pri_active & sec_active))
        barge_in = overlap_ratio >= 0.12

    return AcousticTelemetry(
        rms_db=max(-120.0, min(20.0, round(_dbfs(rms), 2))),
        peak_db=max(-120.0, min(20.0, round(_dbfs(peak), 2))),
        speech_rate_wps=round(speech_rate_wps, 2),
        barge_in_overlap=barge_in,
        snr_db=round(snr_db, 2),
    )


def analyze_wav_file(path: str | Path) -> AcousticTelemetry:
    """Read a PCM16 WAV file (mono or stereo dual-channel) and extract acoustic telemetry."""
    wav_path = Path(path)
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw_bytes = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Unsupported sample width {sampwidth}; expected 16-bit PCM WAV.")

    pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels == 2:
        stereo = pcm.reshape(-1, 2)
        return analyze_pcm_telemetry(stereo[:, 0], sample_rate=sample_rate, secondary_channel=stereo[:, 1])
    return analyze_pcm_telemetry(pcm, sample_rate=sample_rate)


def synthesize_test_wav(
    path: str | Path,
    duration_sec: float = 1.2,
    amplitude: float = 0.15,
    freq_hz: float = 220.0,
    sample_rate: int = 16000,
    barge_in_amplitude: float | None = None,
) -> Path:
    """Create a deterministic 16-bit PCM WAV fixture for offline audio pipeline verification."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    # Modulate envelope at ~3.5 Hz to simulate natural speech syllables
    envelope = 0.5 * (1.0 + np.sin(2.0 * np.pi * 3.5 * t))
    primary = np.clip(amplitude * envelope * np.sin(2.0 * np.pi * freq_hz * t), -1.0, 1.0)

    if barge_in_amplitude is not None:
        secondary = np.clip(
            barge_in_amplitude * np.sin(2.0 * np.pi * (freq_hz * 1.4) * t), -1.0, 1.0
        )
        interleaved = np.column_stack([primary, secondary]).reshape(-1)
        n_channels = 2
    else:
        interleaved = primary
        n_channels = 1

    pcm16 = (interleaved * 32767.0).astype(np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return out_path
