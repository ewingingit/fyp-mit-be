"""Tests for imported WAV validation + contract normalization (FR-07)."""

from __future__ import annotations

import numpy as np
import pytest

from backend.app.services.audio_utils import encode_wav_bytes
from backend.app.services.wav_validation import (
    SynthesisError,
    normalize_to_contract_wav,
    validate_wav_bytes,
)


def _sine_tone(
    duration_s: float = 0.6,
    sample_rate: int = 16_000,
    freq: float = 220.0,
) -> np.ndarray:
    t = np.arange(int(duration_s * sample_rate)) / float(sample_rate)
    return (0.5 * np.sin(2.0 * np.pi * freq * t)).astype(np.float64)


def test_validate_sine_tone_returns_duration() -> None:
    result = validate_wav_bytes(encode_wav_bytes(_sine_tone(), 16_000))
    assert result.duration_ms > 0
    assert result.sample_rate == 16_000


@pytest.mark.parametrize(
    "wav_bytes",
    [
        b"",
        b"not a wav",
        encode_wav_bytes(np.zeros(16_000), 16_000),
    ],
)
def test_validate_rejects_invalid_inputs(wav_bytes: bytes) -> None:
    with pytest.raises(SynthesisError):
        validate_wav_bytes(wav_bytes)


def test_normalize_to_contract_wav_returns_riff_wave() -> None:
    wav_bytes = normalize_to_contract_wav(_sine_tone(), 16_000)
    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"
