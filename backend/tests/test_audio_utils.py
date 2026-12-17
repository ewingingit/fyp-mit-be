"""Tests for the synthesis audio helpers used by FR-PHR-03.

Focus: ``resample_to_sample_rate`` must preserve duration.  A previous bug
applied the rate ratio twice and time-compressed 24 kHz base speech by 1.5x
before beat placement.
"""

from __future__ import annotations

import numpy as np

from backend.app.services.create_sentence.audio_utils import resample_to_sample_rate

SOURCE_RATE = 24_000
TARGET_RATE = 16_000


def test_resample_24k_to_16k_preserves_duration() -> None:
    duration_seconds = 1.5
    source = np.zeros(round(duration_seconds * SOURCE_RATE), dtype=np.float64)

    output = resample_to_sample_rate(source, SOURCE_RATE, TARGET_RATE)

    assert output.size == round(duration_seconds * TARGET_RATE) == 24_000
    assert output.dtype == np.float64


def test_resample_keeps_trailing_audio_in_the_last_tenth_of_the_output() -> None:
    """Regression: duration-preserving resampling must not drop the tail."""

    duration_seconds = 1.5
    source = np.zeros(round(duration_seconds * SOURCE_RATE), dtype=np.float64)
    tone_start = round(source.size * 0.9)
    tone_times = np.arange(source.size - tone_start, dtype=np.float64) / SOURCE_RATE
    source[tone_start:] = 0.8 * np.sin(2.0 * np.pi * 440.0 * tone_times)

    output = resample_to_sample_rate(source, SOURCE_RATE, TARGET_RATE)

    assert output.size == 24_000
    tail = output[round(output.size * 0.9) :]
    assert float(np.max(np.abs(tail))) > 0.1
    assert float(np.max(np.abs(output[: round(output.size * 0.5)]))) == 0.0


def test_resample_empty_input_returns_empty_output() -> None:
    source = np.zeros(0, dtype=np.float64)

    output = resample_to_sample_rate(source, SOURCE_RATE, TARGET_RATE)

    assert output.size == 0
    assert output.dtype == np.float64


def test_resample_same_rate_returns_equal_copy() -> None:
    source = np.linspace(-0.5, 0.5, 101, dtype=np.float64)

    output = resample_to_sample_rate(source, 16_000, 16_000)

    assert output is not source
    np.testing.assert_array_equal(output, source)
