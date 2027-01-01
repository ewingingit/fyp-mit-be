"""DTW warping-intensity and onset-timing prosodic rhythm score.

This module intentionally does *not* reuse pronunciation MFCC frame cost.
Prosody measures timing/alignment deviation in chronological warping path
``W = [(i_k, j_k)]`` relative to an unwarped 1:1 diagonal.

Named path diagnostics (offset frames are normalized by the on-beat tolerance
window, so small drift is not amplified):

* :func:`diagonal_variance`: variance of normalized ``(i_k - j_k)``;
* :func:`slope_deviation`: local consecutive step deviation from 1:1;
* :func:`mean_offset_deviation`: mean absolute normalized offset.

Timing mode maps reference syllable onset times through ``W`` and scores the
resulting onset error distribution.  A uniform latency within
``BEAT_TOLERANCE_MS`` is allowed; residual jitter and latency beyond tolerance
reduce the score.

Output calibration is a named pure monotonic transform.  Constants are
provisional prototype choices, not clinical calibration.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np

from ...core.constants import BEAT_TOLERANCE_MS
from ..dtw_alignment.dtw_alignment import WarpingPath
from ..scoring.scoring import clamp_score

PROSODY_HOP_LENGTH_MS: Final[float] = 10.0
PROSODY_TOLERANCE_FRAMES: Final[float] = BEAT_TOLERANCE_MS / PROSODY_HOP_LENGTH_MS
PROSODY_TIMING_ERROR_CEILING_MS: Final[float] = 2.0 * BEAT_TOLERANCE_MS
PROSODY_INTENSITY_SCALE: Final[float] = 1.0
PROSODY_CALIBRATION_VERSION: Final[str] = "provisional-normalized-v2"
DIAGONAL_VARIANCE_WEIGHT: Final[float] = 0.5
SLOPE_DEVIATION_WEIGHT: Final[float] = 0.5
MEAN_OFFSET_DEVIATION_WEIGHT: Final[float] = 0.1


def diagonal_variance(warping_path: WarpingPath | np.ndarray) -> float:
    """Variance of normalized ``i_k - j_k`` for chronological or reverse W.

    Ordering does not affect variance.  An empty path is invalid rather than
    silently returning perfect prosody.  A one-point diagonal has variance 0;
    callers evaluating real phrases require sufficient frames/syllables to fail
    before scoring.
    """

    pairs = _as_pairs(warping_path)
    if not pairs:
        raise ValueError("empty warping path")
    offsets = np.asarray(
        [(i - j) / PROSODY_TOLERANCE_FRAMES for i, j in pairs], dtype=float
    )
    return float(np.var(offsets))


def mean_offset_deviation(warping_path: WarpingPath | np.ndarray) -> float:
    """Mean absolute normalized ``i_k - j_k`` offset; diagonal W returns 0."""

    pairs = _as_pairs(warping_path)
    if not pairs:
        raise ValueError("empty warping path")
    offsets = np.asarray(
        [(i - j) / PROSODY_TOLERANCE_FRAMES for i, j in pairs], dtype=float
    )
    return float(np.mean(np.abs(offsets)))


def slope_deviation(warping_path: WarpingPath | np.ndarray) -> float:
    """Mean local consecutive DTW step deviation from a 1:1 diagonal.

    Each step's deviation is ``abs(di - dj) / max(abs(di), abs(dj))`` so
    gradual accumulated warp is not amplified and diagonal steps contribute
    zero.  A duplicate step contributes 1.0.  Diagonal paths, including
    reverse-ordered ones, return exactly 0.
    """

    pairs = _as_pairs(warping_path)
    if not pairs:
        raise ValueError("empty warping path")
    if len(pairs) == 1:
        return 0.0 if pairs[0] == (0, 0) else 1.0

    deviations: list[float] = []
    for (previous_i, previous_j), (i, j) in zip(pairs, pairs[1:]):
        di = i - previous_i
        dj = j - previous_j
        magnitude = max(abs(di), abs(dj))
        if magnitude == 0:
            deviations.append(1.0)
        else:
            deviations.append(abs(di - dj) / magnitude)
    if not deviations:
        return 0.0
    return max(0.0, float(sum(deviations) / len(deviations)))


def prosody_intensity(warping_path: WarpingPath | np.ndarray) -> float:
    """Non-negative normalized diagonal deviation intensity."""

    intensity = (
        DIAGONAL_VARIANCE_WEIGHT * diagonal_variance(warping_path)
        + SLOPE_DEVIATION_WEIGHT * slope_deviation(warping_path)
        + MEAN_OFFSET_DEVIATION_WEIGHT * mean_offset_deviation(warping_path)
    )
    if not math.isfinite(intensity):
        raise ValueError("non-finite prosody intensity")
    return max(0.0, intensity)


def syllable_onset_timing_errors_ms(
    warping_path: WarpingPath | np.ndarray,
    reference_start_ms: list[float] | np.ndarray,
    *,
    hop_length_ms: float = PROSODY_HOP_LENGTH_MS,
) -> list[float]:
    """Signed user-minus-reference onset errors in ms for each window start."""

    pairs = _as_pairs(warping_path)
    if not pairs:
        raise ValueError("empty warping path")
    if not math.isfinite(hop_length_ms) or hop_length_ms <= 0.0:
        raise ValueError("hop_length_ms must be positive finite")
    starts = [float(value) for value in reference_start_ms]
    if not starts:
        raise ValueError("reference_start_ms must be non-empty")
    if not all(math.isfinite(value) and value >= 0.0 for value in starts):
        raise ValueError("reference_start_ms must be finite and non-negative")
    if any(starts[index + 1] < starts[index] for index in range(len(starts) - 1)):
        raise ValueError("reference_start_ms must be non-decreasing")

    reference_to_user: dict[int, list[int]] = {}
    for reference_frame, user_frame in pairs:
        reference_to_user.setdefault(reference_frame, []).append(user_frame)
    max_reference_frame = max(reference_to_user)

    errors: list[float] = []
    for syllable_index, start_ms in enumerate(starts):
        reference_frame = math.ceil((start_ms - 1e-9) / hop_length_ms)
        if reference_frame < 0 or reference_frame > max_reference_frame:
            raise ValueError(
                f"reference syllable {syllable_index} reference frame "
                f"{reference_frame} exceeds DTW warping path"
            )
        if reference_frame == 0 and max_reference_frame >= 1:
            reference_frame = 1
        user_frames = reference_to_user.get(reference_frame)
        if not user_frames:
            raise ValueError(
                f"reference syllable {syllable_index} has no DTW-aligned frames"
            )
        median_user_frame = float(np.median(user_frames))
        errors.append((median_user_frame - reference_frame) * hop_length_ms)
    return errors


def prosody_intensity_from_timing_errors(errors_ms: list[float] | np.ndarray) -> float:
    """Normalized onset-timing deviation after allowing on-beat latency."""

    errors = [float(value) for value in errors_ms]
    if not errors:
        raise ValueError("empty timing errors")
    if not all(math.isfinite(value) for value in errors):
        raise ValueError("non-finite timing errors")
    median_offset = float(np.median(errors))
    allowed_offset = min(
        BEAT_TOLERANCE_MS, max(-BEAT_TOLERANCE_MS, median_offset)
    )
    residuals = np.asarray(errors, dtype=float) - allowed_offset
    effective_error = float(np.mean(np.abs(residuals))) + max(
        0.0, abs(median_offset) - BEAT_TOLERANCE_MS
    )
    intensity = max(0.0, effective_error / PROSODY_TIMING_ERROR_CEILING_MS)
    if not math.isfinite(intensity):
        raise ValueError("non-finite prosody intensity")
    return intensity


def prosody_calibration(intensity: float) -> float:
    """Pure monotonic intensity -> percentage calibration with clamping."""

    numeric = float(intensity)
    if not math.isfinite(numeric):
        raise ValueError("non-finite intensity")
    if numeric <= 0.0:
        return 100.0
    if numeric >= PROSODY_INTENSITY_SCALE:
        return 0.0
    score = 100.0 * (1.0 - numeric / PROSODY_INTENSITY_SCALE)
    return clamp_score(score)


def prosody_score_from_warping_path(warping_path: WarpingPath | np.ndarray) -> float:
    return prosody_calibration(prosody_intensity(warping_path))


def prosody_score_from_timing_errors(errors_ms: list[float] | np.ndarray) -> float:
    return prosody_calibration(prosody_intensity_from_timing_errors(errors_ms))


def evaluate_prosody(
    warping_path: WarpingPath | np.ndarray,
    *,
    reference_start_ms: list[float] | np.ndarray | None = None,
    hop_length_ms: float = PROSODY_HOP_LENGTH_MS,
) -> float:
    """Score DTW W with onset timing when reference starts are supplied."""

    if reference_start_ms is not None:
        timing_errors = syllable_onset_timing_errors_ms(
            warping_path, reference_start_ms, hop_length_ms=hop_length_ms
        )
        return prosody_score_from_timing_errors(timing_errors)
    return prosody_score_from_warping_path(warping_path)


def _as_pairs(value: WarpingPath | np.ndarray) -> list[tuple[int, int]]:
    array = np.asarray(value, dtype=int)
    if array.size == 0:
        return []
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("warping path must have shape (L, 2)")
    return [(int(i), int(j)) for i, j in array.tolist()]


__all__ = [
    "PROSODY_CALIBRATION_VERSION",
    "PROSODY_HOP_LENGTH_MS",
    "PROSODY_INTENSITY_SCALE",
    "PROSODY_TIMING_ERROR_CEILING_MS",
    "PROSODY_TOLERANCE_FRAMES",
    "diagonal_variance",
    "evaluate_prosody",
    "mean_offset_deviation",
    "prosody_calibration",
    "prosody_intensity",
    "prosody_intensity_from_timing_errors",
    "prosody_score_from_timing_errors",
    "prosody_score_from_warping_path",
    "slope_deviation",
    "syllable_onset_timing_errors_ms",
]
