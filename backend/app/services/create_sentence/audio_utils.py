"""Synthesis-specific audio helpers.

Owns in-memory WAV encode/decode and DSP primitives used only by the
intoned-synthesis pipeline (FR-PHR-03).  Evaluation-side normalization is owned
by the evaluation agent; nothing here is shared scoring logic.

All helpers are pure and operate on mono float samples in ``[-1.0, 1.0]`` plus an
integer sample rate.
"""

from __future__ import annotations

import io
import math
import wave

import numpy as np

SAMPLE_WIDTH_BYTES: int = 2
PCM_ENCODING: str = "pcm_s16le"


def encode_wav_bytes(
    samples: np.ndarray,
    sample_rate: int,
    channels: int = 1,
    sample_width_bits: int = 16,
) -> bytes:
    """Encode float samples (mono by default) into a PCM WAV byte string."""

    array = np.asarray(samples, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, np.newaxis]
    channel_count = max(1, int(channels))
    if array.shape[1] < channel_count:
        array = np.hstack([array, np.zeros((array.shape[0], channel_count - array.shape[1]))])
    frames = np.array(array[: array.shape[0], :channel_count], dtype=np.float64)
    peak = float(np.max(np.abs(frames))) if frames.size > 0 else 0.0
    if peak > 1.0:
        frames = frames / peak
    width = max(1, (int(sample_width_bits) + 7) // 8)
    max_int = float(2 ** (8 * width - 1) - 1)
    ints = np.clip(np.round(frames * max_int), -float(2 ** (8 * width - 1)), max_int)
    dtype = "<i2" if width <= 2 else "<i4"
    interleaved = ints.T.reshape(-1) if frames.shape[1] > 1 else ints[:, 0].astype(dtype)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(channel_count)
        wav_file.setsampwidth(width)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(interleaved.tobytes())
    return buffer.getvalue()


def decode_wav_bytes(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode a PCM WAV byte string into (float mono samples, sample_rate)."""

    with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        raw = wav_file.readframes(wav_file.getnframes())
    dtype = "<i2" if sample_width <= 2 else "<i4"
    ints = np.frombuffer(raw, dtype=dtype)
    if ints.size > 0 and channels > 1:
        ints = ints.reshape(-1, channels).mean(axis=1)
    floats = ints.astype(np.float64) / float(2 ** (8 * sample_width - 1))
    return np.asarray(floats, dtype=np.float64), int(sample_rate)


def resample_samples(samples: np.ndarray, factor: float) -> np.ndarray:
    """Resample by ``factor`` (new[n] = old[n * factor]); pitch scales by factor."""

    array = np.asarray(samples, dtype=np.float64)
    if array.size == 0 or factor == 1.0:
        return array.copy()
    old_positions = np.arange(0.0, float(array.size) * factor, factor)
    old_positions = old_positions[old_positions < float(array.size - 1)] if array.size > 1 else old_positions
    old_positions = np.clip(old_positions, 0.0, float(array.size - 1))
    return np.interp(old_positions, np.arange(float(array.size)), array).astype(np.float64)


def silence(duration_seconds: float, sample_rate: int) -> np.ndarray:
    """Silence of ``duration_seconds`` seconds as float samples."""

    count = max(1, round(duration_seconds * sample_rate))
    return np.zeros(count, dtype=np.float64)


def resample_to_sample_rate(
    samples: np.ndarray, source_rate: int, target_rate: int
) -> np.ndarray:
    """Anti-aliased resample from ``source_rate`` to ``target_rate``.

    Uses ``scipy.signal.resample_poly`` (polyphase FIR with an anti-aliasing
    low-pass) when scipy is available, falling back to linear interpolation.
    Output length is exactly ``round(duration * target_rate)`` samples.
    """

    array = np.asarray(samples, dtype=np.float64)
    if array.size == 0 or source_rate == target_rate:
        return array.copy()
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive.")
    duration = array.size / source_rate
    count = max(1, round(duration * target_rate))
    divisor = math.gcd(int(source_rate), int(target_rate))
    up = int(target_rate) // divisor
    down = int(source_rate) // divisor
    resampled: np.ndarray | None = None
    try:
        from scipy.signal import resample_poly

        resampled = np.asarray(resample_poly(array, up, down), dtype=np.float64)
    except Exception:  # noqa: BLE001 - interpolation fallback keeps pipeline usable
        resampled = None
    if resampled is None or resampled.size == 0:
        positions = np.linspace(0.0, float(array.size - 1), count)
        resampled = np.interp(positions, np.arange(float(array.size)), array)
    resampled = np.asarray(resampled, dtype=np.float64).reshape(-1)
    if resampled.size > count:
        resampled = resampled[:count]
    elif resampled.size < count:
        resampled = np.pad(resampled, (0, count - resampled.size))
    return resampled
