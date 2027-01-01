"""Melodic F0 + DTW pitch accuracy for Phases 3 and 4 only.

* ``librosa.pyin`` F0 extraction, fmin=60 Hz, fmax=500 Hz.
* 16 kHz mono input; 25 ms frames; 10 ms hop; ``frame_length=1024`` samples
  (sufficient low-frequency resolution at fmin=60 Hz); unvoiced/NaN frames are
  removed during F0 extraction, and a syllable with no voiced user F0 counts
  as maximum pitch error.
* Voiced F0 in Hz is converted to semitones relative to explicit F_LOW_HZ
  (130.8 Hz): ``semitones = 12 * log2(f0_hz / F_LOW_HZ)``.
* Target F_LOW_HZ maps to semitone target 0; F_HIGH_HZ (+3 semitones in this
  prototype) maps to target 3.  No octave folding is applied.  An explicit
  optional octave-folding test helper exists but evaluation calls it disabled.
* Reference + user contours are evaluated *per syllable* using syllable windows
  supplied by MFCC-DTW.  Per-syllable voiced contours are aligned with
  ``librosa.sequence.dtw`` (through :func:`.dtw_alignment.run_dtw`); voiced
  contours/spikes are not DTW-compressed across 55 BPM inter-syllable silence.
* Mean absolute semitone error is converted by named provisional monotonic
  calibration.  Pitch score is null/not-gated for Phase 5 and all other phases;
  Phase 5 never calculates or requires pitch.

Reference target F0 per syllable is the phrase's low/high melody target (default
``F_LOW_HZ``/``F_HIGH_HZ``; calibrated phrases use their calibration targets) in
rendered phrases; rendered reference pyin is used when voiced, with supplied
reference_f0_hz as a truthful target fallback, never as invented *user* F0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import librosa
import numpy as np

from ...core.constants import F_HIGH_HZ, F_LOW_HZ
from ..dtw_alignment.dtw_alignment import run_dtw
from ..pronunciation.pronunciation import (
    HOP_LENGTH_SAMPLES,
    SAMPLE_RATE_HZ,
    SyllableMapping,
    SyllableWindow,
)
from ..scoring.scoring import clamp_score

PITCH_PHASES: Final[tuple[int, int]] = (3, 4)
PITCH_FMIN_HZ: Final[float] = 60.0
PITCH_FMAX_HZ: Final[float] = 500.0
PITCH_FRAME_LENGTH_SAMPLES: Final[int] = 1024
PITCH_HOP_LENGTH_SAMPLES: Final[int] = HOP_LENGTH_SAMPLES
PITCH_FRAME_LENGTH_MS: Final[float] = (
    PITCH_FRAME_LENGTH_SAMPLES / SAMPLE_RATE_HZ * 1000.0
)
PITCH_HOP_LENGTH_MS: Final[float] = PITCH_HOP_LENGTH_SAMPLES / SAMPLE_RATE_HZ * 1000.0
PITCH_REFERENCE_HZ: Final[float] = F_LOW_HZ
F_LOW_TARGET_SEMITONES: Final[float] = 0.0
F_HIGH_TARGET_SEMITONES: Final[float] = 12.0 * math.log2(F_HIGH_HZ / F_LOW_HZ)
PITCH_SEMITONE_ERROR_CEILING: Final[float] = 12.0
PITCH_CALIBRATION_VERSION: Final[str] = "provisional-absolute-semitone-linear-v1"
OCTAVE_FOLDING_ENABLED: Final[bool] = False

assert math.isclose(F_HIGH_TARGET_SEMITONES, 3.0, abs_tol=0.1)


@dataclass(frozen=True)
class PitchEvaluation:
    score: float
    mean_absolute_semitone_error: float
    per_syllable_errors: list[float]
    reference_syllable_count: int
    scored_syllable_count: int
    user_voiced_frame_count: int
    reference_voiced_frame_count: int
    octave_folding: bool = False


def hz_to_semitones(
    f0_hz: np.ndarray | list[float] | float, reference_hz: float = PITCH_REFERENCE_HZ
) -> np.ndarray:
    """Convert positive voiced Hz to semitones relative to explicit reference."""

    if reference_hz <= 0 or not math.isfinite(reference_hz):
        raise ValueError("reference_hz must be positive and finite")
    array = np.asarray(f0_hz, dtype=float)
    valid = np.isfinite(array) & (array > 0)
    output = np.full(array.shape, np.nan, dtype=float)
    output[valid] = 12.0 * np.log2(array[valid] / reference_hz)
    return output


def semitones_to_hz(
    semitones: np.ndarray | list[float] | float,
    reference_hz: float = PITCH_REFERENCE_HZ,
) -> np.ndarray:
    array = np.asarray(semitones, dtype=float)
    output = np.full(array.shape, np.nan, dtype=float)
    valid = np.isfinite(array)
    output[valid] = reference_hz * np.power(2.0, array[valid] / 12.0)
    return output


def fold_octaves_to_target(
    semitones: np.ndarray | list[float] | float, target_semitones: float
) -> np.ndarray:
    """Explicit optional octave-folding helper; evaluation uses it disabled."""

    array = np.asarray(semitones, dtype=float)
    output = np.full(array.shape, np.nan, dtype=float)
    valid = np.isfinite(array)
    output[valid] = (
        target_semitones + np.mod(array[valid] - target_semitones + 6.0, 12.0) - 6.0
    )
    return output


def pitch_calibration(mean_absolute_semitone_error: float) -> float:
    """Named provisional monotonic semitone-error -> percentage calibration."""

    error = float(mean_absolute_semitone_error)
    if not math.isfinite(error):
        raise ValueError("non-finite pitch error")
    if error <= 0.0:
        return 100.0
    if error >= PITCH_SEMITONE_ERROR_CEILING:
        return 0.0
    return clamp_score(100.0 * (1.0 - error / PITCH_SEMITONE_ERROR_CEILING))


def pitch_accuracy_from_mean_absolute_semitone_error(
    mean_absolute_semitone_error: float,
) -> float:
    return pitch_calibration(mean_absolute_semitone_error)


def extract_f0_hz(
    samples: np.ndarray,
    sample_rate: int = SAMPLE_RATE_HZ,
    *,
    frame_length: int = PITCH_FRAME_LENGTH_SAMPLES,
    hop_length: int = PITCH_HOP_LENGTH_SAMPLES,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (frame_times_ms, voiced_f0_hz); unvoiced NaNs are removed."""

    array = np.asarray(samples, dtype=float).reshape(-1)
    if array.size == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError("non-finite audio")
    if sample_rate != SAMPLE_RATE_HZ:
        raise ValueError("pitch evaluation requires 16 kHz audio")
    if array.size < frame_length:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)

    f0_hz, _voiced_flag, _voiced_probability = librosa.pyin(
        array,
        fmin=PITCH_FMIN_HZ,
        fmax=PITCH_FMAX_HZ,
        sr=sample_rate,
        frame_length=frame_length,
        hop_length=hop_length,
        center=False,
    )
    f0_array = np.asarray(f0_hz, dtype=float)
    frames = np.arange(f0_array.size, dtype=float) * hop_length / sample_rate * 1000.0
    voiced = np.isfinite(f0_array) & (f0_array > 0)
    return frames, f0_array[voiced]


def extract_voiced_f0_hz(
    samples: np.ndarray, sample_rate: int = SAMPLE_RATE_HZ
) -> np.ndarray:
    _times, voiced = extract_f0_hz(samples, sample_rate)
    return voiced


def extract_voiced_semitones(
    samples: np.ndarray, sample_rate: int = SAMPLE_RATE_HZ
) -> np.ndarray:
    voiced = extract_voiced_f0_hz(samples, sample_rate)
    semitones = hz_to_semitones(voiced, PITCH_REFERENCE_HZ)
    return semitones[np.isfinite(semitones)]


def extract_f0_frames_hz(
    samples: np.ndarray, sample_rate: int = SAMPLE_RATE_HZ
) -> np.ndarray:
    """Full F0 contour including NaNs; provided for voiced/unvoiced checks."""

    array = np.asarray(samples, dtype=float).reshape(-1)
    if array.size < PITCH_FRAME_LENGTH_SAMPLES:
        return np.asarray([], dtype=float)
    f0, _voiced, _probability = librosa.pyin(
        array,
        fmin=PITCH_FMIN_HZ,
        fmax=PITCH_FMAX_HZ,
        sr=sample_rate,
        frame_length=PITCH_FRAME_LENGTH_SAMPLES,
        hop_length=PITCH_HOP_LENGTH_SAMPLES,
        center=False,
    )
    return np.asarray(f0, dtype=float)


def voiced_f0_in_window(
    samples: np.ndarray,
    sample_rate: int,
    start_ms: float,
    end_ms: float,
) -> np.ndarray:
    """Voiced F0 frames whose pyin frame timestamps fall inside a window."""

    array = np.asarray(samples, dtype=float).reshape(-1)
    if array.size < PITCH_FRAME_LENGTH_SAMPLES or end_ms <= start_ms:
        return np.asarray([], dtype=float)
    f0, _voiced, _probability = librosa.pyin(
        array,
        fmin=PITCH_FMIN_HZ,
        fmax=PITCH_FMAX_HZ,
        sr=sample_rate,
        frame_length=PITCH_FRAME_LENGTH_SAMPLES,
        hop_length=PITCH_HOP_LENGTH_SAMPLES,
        center=False,
    )
    f0_array = np.asarray(f0, dtype=float)
    times_ms = np.arange(f0_array.size, dtype=float) * PITCH_HOP_LENGTH_MS
    in_window = (times_ms >= start_ms) & (times_ms <= end_ms)
    voiced = in_window & np.isfinite(f0_array) & (f0_array > 0)
    return f0_array[voiced]


def _voiced_f0_in_window_from_contour(
    f0_array: np.ndarray, start_ms: float, end_ms: float
) -> np.ndarray:
    values = np.asarray(f0_array, dtype=float).reshape(-1)
    if values.size == 0 or end_ms <= start_ms:
        return np.asarray([], dtype=float)
    times_ms = np.arange(values.size, dtype=float) * PITCH_HOP_LENGTH_MS
    in_window = (times_ms >= start_ms) & (times_ms <= end_ms)
    voiced = in_window & np.isfinite(values) & (values > 0)
    return values[voiced]


def align_voiced_contour(
    reference_semitones: np.ndarray | list[float],
    user_semitones: np.ndarray | list[float],
) -> list[tuple[int, int]]:
    """DTW-align one syllable's voiced pitch contour in chronological order."""

    reference = np.asarray(reference_semitones, dtype=float).reshape(-1)
    user = np.asarray(user_semitones, dtype=float).reshape(-1)
    reference = reference[np.isfinite(reference)]
    user = user[np.isfinite(user)]
    if reference.size == 0 or user.size == 0:
        raise ValueError("no voiced F0 frames")
    result = run_dtw(reference.reshape(1, -1), user.reshape(1, -1))
    return result.warping_path


def pitch_distance_for_syllable(
    reference_semitones: np.ndarray | list[float],
    user_semitones: np.ndarray | list[float],
) -> float:
    """Mean absolute semitone error after per-syllable voiced DTW."""

    reference = np.asarray(reference_semitones, dtype=float).reshape(-1)
    user = np.asarray(user_semitones, dtype=float).reshape(-1)
    reference = reference[np.isfinite(reference)]
    user = user[np.isfinite(user)]
    if reference.size == 0 or user.size == 0:
        raise ValueError("no voiced F0 frames")
    result = run_dtw(reference.reshape(1, -1), user.reshape(1, -1))
    aligned_errors = [abs(reference[i] - user[j]) for i, j in result.warping_path]
    if not aligned_errors:
        raise ValueError("unalignable pitch contour")
    return float(sum(aligned_errors) / len(aligned_errors))


def evaluate_pitch_phases_3_4(
    phase_number: int,
    reference_samples: np.ndarray,
    user_samples: np.ndarray,
    reference_windows: list[SyllableWindow],
    syllable_mappings: list[SyllableMapping],
    reference_f0_hz: list[float],
    *,
    sample_rate: int = SAMPLE_RATE_HZ,
    octave_folding: bool = OCTAVE_FOLDING_ENABLED,
) -> PitchEvaluation:
    """Evaluate per-syllable melodic accuracy for Phases 3/4 only."""

    if phase_number not in PITCH_PHASES:
        raise ValueError("pitch is scored only for Phases 3 and 4")
    if phase_number == 5:  # pragma: no cover - defensive contract check
        raise ValueError("Phase 5 pitch is exempt/not gated")

    reference = np.asarray(reference_samples, dtype=float).reshape(-1)
    user = np.asarray(user_samples, dtype=float).reshape(-1)
    if len(reference_f0_hz) < len(reference_windows):
        raise ValueError("missing per-syllable reference F0 metadata")
    if len(syllable_mappings) != len(reference_windows):
        raise ValueError("syllable mapping count mismatch")

    # Run pyin on reference + user as required. Per-syllable windows constrain
    # scoring; frames in inter-syllable silence are not DTW-compressed into a
    # false full-utterance match. Full contours are extracted once, then sliced
    # per syllable (no accidental full-utterance DTW across silence).
    reference_f0_frames = extract_f0_frames_hz(reference, sample_rate)
    reference_voiced_count = int(
        np.sum(np.isfinite(reference_f0_frames) & (reference_f0_frames > 0))
    )
    user_f0_frames = extract_f0_frames_hz(user, sample_rate)
    user_voiced_count = int(np.sum(np.isfinite(user_f0_frames) & (user_f0_frames > 0)))
    if user_voiced_count == 0:
        raise ValueError("NO_VOICED_F0")

    per_syllable_errors: list[float] = []
    for syllable_index, (window, mapping) in enumerate(
        zip(reference_windows, syllable_mappings)
    ):
        reference_hz_values = _voiced_f0_in_window_from_contour(
            reference_f0_frames,
            window.start_ms,
            window.end_ms,
        )
        if reference_hz_values.size == 0:
            # Use rendered target metadata, not fabricated user F0. Synthesis
            # emits F_LOW/F_HIGH per syllable; pyin can miss very short notes.
            target_hz = float(reference_f0_hz[syllable_index])
            if not math.isfinite(target_hz) or target_hz <= 0:
                raise ValueError("missing reference F0 for syllable")
            reference_hz_values = np.asarray([target_hz], dtype=float)
        reference_semitones = hz_to_semitones(reference_hz_values, PITCH_REFERENCE_HZ)
        reference_semitones = reference_semitones[np.isfinite(reference_semitones)]
        if reference_semitones.size == 0:
            raise ValueError("unalignable reference pitch syllable")

        user_start_ms = max(0.0, mapping.user_start_ms)
        user_end_ms = max(user_start_ms, mapping.user_end_ms)
        user_hz_values = _voiced_f0_in_window_from_contour(
            user_f0_frames, user_start_ms, user_end_ms
        )
        if user_hz_values.size == 0:
            # Missing/silent syllables count as maximum pitch error; the
            # overall user_voiced_count guard above still rejects total silence.
            per_syllable_errors.append(PITCH_SEMITONE_ERROR_CEILING)
            continue
        user_semitones = hz_to_semitones(user_hz_values, PITCH_REFERENCE_HZ)
        user_semitones = user_semitones[np.isfinite(user_semitones)]
        if user_semitones.size == 0:
            per_syllable_errors.append(PITCH_SEMITONE_ERROR_CEILING)
            continue
        if octave_folding:
            # Apply only when explicitly enabled. Reference F0 is per phrase:
            # uncalibrated phrases use F_LOW_HZ/F_HIGH_HZ, calibrated phrases
            # use their own targets. The F_HIGH_HZ comparison below only detects
            # the *default* high note; it is not used for calibrated targets.
            target = F_LOW_TARGET_SEMITONES
            if math.isclose(
                float(reference_f0_hz[syllable_index]), F_HIGH_HZ, abs_tol=0.1
            ):
                target = F_HIGH_TARGET_SEMITONES
            user_semitones = fold_octaves_to_target(user_semitones, target)
        per_syllable_errors.append(
            pitch_distance_for_syllable(reference_semitones, user_semitones)
        )

    if not per_syllable_errors:
        raise ValueError("INSUFFICIENT_SYLLABLES")
    mean_error = float(sum(per_syllable_errors) / len(per_syllable_errors))
    return PitchEvaluation(
        score=pitch_calibration(mean_error),
        mean_absolute_semitone_error=mean_error,
        per_syllable_errors=per_syllable_errors,
        reference_syllable_count=len(reference_windows),
        scored_syllable_count=len(per_syllable_errors),
        user_voiced_frame_count=user_voiced_count,
        reference_voiced_frame_count=reference_voiced_count,
        octave_folding=octave_folding,
    )


# Concise alias
def evaluate_pitch(*args: object, **kwargs: object) -> PitchEvaluation:
    return evaluate_pitch_phases_3_4(*args, **kwargs)  # type: ignore[arg-type]


__all__ = [
    "F_HIGH_TARGET_SEMITONES",
    "F_LOW_TARGET_SEMITONES",
    "OCTAVE_FOLDING_ENABLED",
    "PITCH_FMAX_HZ",
    "PITCH_FMIN_HZ",
    "PITCH_FRAME_LENGTH_SAMPLES",
    "PITCH_HOP_LENGTH_SAMPLES",
    "PITCH_PHASES",
    "PITCH_REFERENCE_HZ",
    "PITCH_SEMITONE_ERROR_CEILING",
    "align_voiced_contour",
    "evaluate_pitch_phases_3_4",
    "extract_f0_hz",
    "extract_voiced_f0_hz",
    "extract_voiced_semitones",
    "fold_octaves_to_target",
    "hz_to_semitones",
    "pitch_accuracy_from_mean_absolute_semitone_error",
    "pitch_calibration",
    "pitch_distance_for_syllable",
    "semitones_to_hz",
]
