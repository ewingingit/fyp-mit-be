from __future__ import annotations

import numpy as np
import pytest

from backend.app.core.constants import (
    CALIBRATION_F0_MAX_HZ,
    CALIBRATION_F0_MIN_HZ,
    MELODY_INTERVAL_SEMITONES,
)
from backend.app.services.vocal_calibration.comfortable_pitch import (
    EXTRACTOR_VERSION,
    CalibrationError,
    estimate_comfortable_pitch,
    pitch_targets_from_f0,
    PitchTargets,
)

SR = 16_000


def harmonic_vowel(f0_hz, duration_s=2.0, glide_hz_per_s=0.0):
    t = np.arange(int(duration_s * SR)) / SR
    if glide_hz_per_s:
        f = f0_hz + glide_hz_per_s * t
    else:
        f = np.full(t.size, f0_hz)
    sig = (np.sin(2*np.pi*f*t) + 0.35*np.sin(2*np.pi*2*f*t) + 0.2*np.sin(2*np.pi*3*f*t))
    env = np.minimum(1.0, np.arange(t.size) / max(1, int(0.1 * SR)))
    env *= np.minimum(1.0, np.arange(t.size)[::-1] / max(1, int(0.1 * SR)))
    return 0.3 * env * sig


def test_pitch_targets_from_f0_derives_high_as_plus_three_semitones() -> None:
    targets = pitch_targets_from_f0(110.0)
    assert targets.low_hz == 110.0
    assert targets.high_hz == pytest.approx(110.0 * 2 ** (3 / 12))
    assert targets.interval_semitones == 3.0

    other = pitch_targets_from_f0(98.0)
    assert other.low_hz == 98.0


def test_pitch_targets_validation_rejects_invalid() -> None:
    with pytest.raises(ValueError):
        PitchTargets(0.0, 155.6)
    with pytest.raises(ValueError):
        PitchTargets(155.6, 130.8)
    with pytest.raises(ValueError):
        PitchTargets(130.8, 155.6, interval_semitones=0)
    with pytest.raises(ValueError):
        PitchTargets(float("nan"), 155.6)
    with pytest.raises(ValueError):
        PitchTargets(50.0, 90.0)
    with pytest.raises(ValueError):
        PitchTargets(130.8, 600.0)


@pytest.mark.parametrize("f0_hz", [98.0, 110.0, 220.0])
def test_estimate_comfortable_pitch_synthetic_vowels_at_98_110_220(f0_hz: float) -> None:
    result = estimate_comfortable_pitch(harmonic_vowel(f0_hz), SR)
    assert result.f0_hz == pytest.approx(f0_hz, abs=1.5)
    assert result.low_hz == pytest.approx(f0_hz, abs=1.5)
    assert result.high_hz == pytest.approx(f0_hz * 2 ** (3 / 12), rel=1e-2)
    assert result.interval_semitones == pytest.approx(3.0)
    assert result.extractor_version == EXTRACTOR_VERSION
    assert result.voiced_frame_count > 0
    assert 0 <= result.voiced_ratio <= 1
    assert result.stability_semitones < 1.0


def test_silence_and_noise_rejected_as_not_voiced() -> None:
    with pytest.raises(CalibrationError) as excinfo:
        estimate_comfortable_pitch(np.zeros(SR * 2), SR)
    assert excinfo.value.code == "CALIBRATION_NOT_VOICED"

    noise = np.random.default_rng(0).normal(0, 0.001, SR * 2)
    with pytest.raises(CalibrationError) as excinfo:
        estimate_comfortable_pitch(noise, SR)
    assert excinfo.value.code == "CALIBRATION_NOT_VOICED"


def test_too_short_rejected() -> None:
    with pytest.raises(CalibrationError) as excinfo:
        estimate_comfortable_pitch(np.zeros(100), SR)
    assert excinfo.value.code == "CALIBRATION_NOT_VOICED"

    t = np.arange(int(0.05 * SR)) / SR
    short_sine = np.sin(2 * np.pi * 110.0 * t)
    with pytest.raises(CalibrationError) as excinfo:
        estimate_comfortable_pitch(short_sine, SR)
    assert excinfo.value.code == "CALIBRATION_NOT_VOICED"


def test_unstable_gliding_pitch_rejected() -> None:
    with pytest.raises(CalibrationError) as excinfo:
        estimate_comfortable_pitch(harmonic_vowel(100.0, glide_hz_per_s=50.0), SR)
    assert excinfo.value.code == "CALIBRATION_UNSTABLE"


def test_out_of_range_high_rejected() -> None:
    with pytest.raises(CalibrationError) as excinfo:
        estimate_comfortable_pitch(harmonic_vowel(400.0), SR)
    assert excinfo.value.code == "CALIBRATION_OUT_OF_RANGE"


def test_non_16khz_and_nonfinite_rejected() -> None:
    with pytest.raises(ValueError):
        estimate_comfortable_pitch(harmonic_vowel(110.0), 22050)
    with pytest.raises(ValueError):
        estimate_comfortable_pitch(np.array([1.0, float("nan")] * 2000), SR)


def test_octave_outlier_robustness() -> None:
    signal = np.concatenate(
        [
            harmonic_vowel(110.0, duration_s=1.8),
            harmonic_vowel(440.0, duration_s=0.2),
        ]
    )
    result = estimate_comfortable_pitch(signal, SR)
    assert result.f0_hz == pytest.approx(110.0, abs=3.0)
