"""DTW warping-intensity prosodic rhythm score.

This module intentionally does *not* reuse pronunciation MFCC frame cost.
Prosody measures only timing/alignment deviation in chronological warping path
``W = [(i_k, j_k)]`` relative to an unwarped 1:1 diagonal.

Two named diagnostics are provided:

* :func:`diagonal_variance`: variance of ``i_k - j_k`` (offset variance);
* :func:`slope_deviation`: cumulative slope deviation from 1:1.

``slope_deviation`` compares cumulative local slope ``i_k / j_k`` when
``j_k > 0`` with slope 1, plus explicit unit penalties for user-side inserted
steps.  It is symmetric enough for rushed/dragged detection while keeping
diagonal W at exactly zero.  DTW legitimate inter-syllable gaps count as
warping only when W deviates from diagonal; no silence frames are added to the
pronunciation score.

Output calibration is a named pure monotonic transform.  Constants are
provisional prototype choices, not clinical calibration.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np

from ..dtw_alignment.dtw_alignment import WarpingPath
from ..scoring.scoring import clamp_score

PROSODY_INTENSITY_SCALE: Final[float] = 8.0
PROSODY_CALIBRATION_VERSION: Final[str] = "provisional-diagonal-linear-v1"
DIAGONAL_VARIANCE_WEIGHT: Final[float] = 0.5
SLOPE_DEVIATION_WEIGHT: Final[float] = 0.5


def diagonal_variance(warping_path: WarpingPath | np.ndarray) -> float:
    """Variance of ``i_k - j_k`` for chronological or reverse-ordered W.

    Ordering does not affect variance.  An empty path is invalid rather than
    silently returning perfect prosody.  A one-point diagonal has variance 0;
    callers evaluating real phrases require insufficient frames/syllables to
    fail before scoring.
    """

    pairs = _as_pairs(warping_path)
    if not pairs:
        raise ValueError("empty warping path")
    offsets = np.asarray([i - j for i, j in pairs], dtype=float)
    return float(np.var(offsets))


def slope_deviation(warping_path: WarpingPath | np.ndarray) -> float:
    """Cumulative slope deviation from a 1:1 diagonal, normalized per point.

    For each point after the first, ``slope = i_k / j_k`` when ``j_k > 0``;
    deviation is ``abs(slope - 1)``.  Steps with ``j_k == 0`` are leading or
    user-space inserted steps; at those points no finite slope exists, so a
    unit penalty is returned for that point.  The first point contributes no
    slope.  Diagonal W returns exactly 0.  The result is clamped below at 0;
    upper clamping happens in :func:`prosody_intensity`.
    """

    pairs = _as_pairs(warping_path)
    if not pairs:
        raise ValueError("empty warping path")
    if len(pairs) == 1:
        return 0.0 if pairs[0] == (0, 0) else 1.0

    deviations: list[float] = []
    for k, (i, j) in enumerate(pairs):
        if k == 0:
            continue
        if j <= 0:
            deviations.append(1.0)
        else:
            cumulative_slope = i / j
            deviations.append(abs(cumulative_slope - 1.0))
    if not deviations:
        return 0.0
    return max(0.0, float(sum(deviations) / len(deviations)))


def prosody_intensity(warping_path: WarpingPath | np.ndarray) -> float:
    """Non-negative diagonal deviation intensity; diagonal W returns 0."""

    intensity = DIAGONAL_VARIANCE_WEIGHT * diagonal_variance(
        warping_path
    ) + SLOPE_DEVIATION_WEIGHT * slope_deviation(warping_path)
    if not math.isfinite(intensity):
        raise ValueError("non-finite prosody intensity")
    return max(0.0, intensity)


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


def evaluate_prosody(warping_path: WarpingPath | np.ndarray) -> float:
    """Alias used by evaluation; score only DTW W, never pronunciation cost."""

    return prosody_score_from_warping_path(warping_path)


def _as_pairs(value: WarpingPath | np.ndarray) -> list[tuple[int, int]]:
    array = np.asarray(value, dtype=int)
    if array.size == 0:
        return []
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("warping path must have shape (L, 2)")
    return [(int(i), int(j)) for i, j in array.tolist()]


__all__ = [
    "PROSODY_INTENSITY_SCALE",
    "diagonal_variance",
    "evaluate_prosody",
    "prosody_calibration",
    "prosody_intensity",
    "prosody_score_from_warping_path",
    "slope_deviation",
]
