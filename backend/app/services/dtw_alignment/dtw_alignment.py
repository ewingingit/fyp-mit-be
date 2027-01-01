"""Dynamic time warping helpers for the shared MFCC/prosody/pitch pipeline.

The single DTW implementation in this prototype is ``librosa.sequence.dtw``.
This module documents and verifies the details that are easy to get wrong:

* feature matrices are shaped ``(n_features, n_frames)``;
* librosa receives chronological reference (``X``) and user (``Y``) frames;
* pairs are ``(reference_index, user_index)``;
* librosa returns ``wp`` in **reverse chronological order**; it is reversed
  here into ascending chronological order;
* librosa's default accumulated-cost recursion uses steps
  ``[[1, 1], [0, 1], [1, 0]]`` with multiplicative/additive weights of one /
  zero and Euclidean local frame cost;
* no Sakoe-Chiba window is applied (``global_constraints=False``), because
  large legitimate inter-syllable silence gaps must remain alignable;
* per-score normalization happens after selecting relevant aligned frames,
  not by dividing librosa's total accumulated cost by a guessed length.

Returned paths are ordered pairs ``(i, j)`` where ``i`` indexes reference
frames and ``j`` indexes user frames, both chronological.  Monotonicity is
checked; endpoint ordering is explicit rather than inferred from reversed
librosa output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import librosa
import numpy as np

DTW_METRIC: Final[str] = "euclidean"
DTW_STEP_SIZES_SIGMA: Final[tuple[tuple[int, int], ...]] = ((1, 1), (0, 1), (1, 0))
DTW_WEIGHTS_ADD: Final[tuple[float, float, float]] = (0.0, 0.0, 0.0)
DTW_WEIGHTS_MUL: Final[tuple[float, float, float]] = (1.0, 1.0, 1.0)
DTW_GLOBAL_CONSTRAINTS: Final[bool] = False
DTW_BAND_RAD: Final[float] = 0.25  # unused while DTW_GLOBAL_CONSTRAINTS is false
DTW_SUBSEQ: Final[bool] = False

WarpingPath = list[tuple[int, int]]


@dataclass(frozen=True)
class DtwResult:
    """Chronological DTW path + local cost matrix + accumulated cost matrix."""

    warping_path: WarpingPath
    local_costs: np.ndarray
    accumulated_costs: np.ndarray
    total_cost: float

    @property
    def reference_user_pairs(self) -> WarpingPath:
        return self.warping_path


def run_dtw(reference_features: np.ndarray, user_features: np.ndarray) -> DtwResult:
    """Run gap-compensated DTW on chronological features shaped (K, N/M)."""

    reference = _as_feature_matrix(reference_features, "reference_features")
    user = _as_feature_matrix(user_features, "user_features")
    if reference.shape[0] != user.shape[0]:
        raise ValueError("reference/user feature dimensions differ")
    if reference.shape[1] == 0 or user.shape[1] == 0:
        raise ValueError("DTW requires non-empty chronological frames")
    if reference.shape[1] == 1 and user.shape[1] == 1:
        local = _euclidean_distance_matrix(reference, user)
        return DtwResult(
            warping_path=[(0, 0)],
            local_costs=local,
            accumulated_costs=local.copy(),
            total_cost=float(local[0, 0]),
        )

    local_costs = _euclidean_distance_matrix(reference, user)
    if not np.all(np.isfinite(local_costs)):
        raise ValueError("DTW local costs contain non-finite values")

    accumulated, reversed_wp = librosa.sequence.dtw(
        C=local_costs,
        metric=DTW_METRIC,
        weights_add=DTW_WEIGHTS_ADD,
        weights_mul=DTW_WEIGHTS_MUL,
        subseq=DTW_SUBSEQ,
        backtrack=True,
        global_constraints=DTW_GLOBAL_CONSTRAINTS,
        band_rad=DTW_BAND_RAD,
    )
    chronological = np.asarray(reversed_wp, dtype=int)[::-1].tolist()
    warping_path = [(int(i), int(j)) for i, j in chronological]
    assert_chronological_path(warping_path, reference.shape[1], user.shape[1])
    return DtwResult(
        warping_path=warping_path,
        local_costs=local_costs,
        accumulated_costs=np.asarray(accumulated, dtype=float),
        total_cost=float(np.asarray(accumulated, dtype=float)[-1, -1]),
    )


def reverse_librosa_warping_path(
    reversed_wp: np.ndarray | list[list[int]] | list[tuple[int, int]],
) -> WarpingPath:
    """Convert librosa's reverse-ordered wp into chronological reference,user pairs."""

    array = np.asarray(reversed_wp, dtype=int)
    if array.size == 0:
        return []
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("warping path must have shape (L, 2)")
    return [(int(i), int(j)) for i, j in array[::-1].tolist()]


def assert_chronological_path(
    path: WarpingPath, reference_length: int, user_length: int
) -> None:
    """Validate monotonicity, bounds, endpoints, and contiguous DTW steps."""

    if not path:
        raise ValueError("empty warping path")
    if path[0] != (0, 0):
        raise ValueError("warping path must start at (0, 0)")
    if path[-1] != (reference_length - 1, user_length - 1):
        raise ValueError("warping path must end at final reference/user frames")

    previous = (-1, -1)
    for i, j in path:
        if i < 0 or j < 0 or i >= reference_length or j >= user_length:
            raise ValueError("warping path index out of bounds")
        if i < previous[0] or j < previous[1]:
            raise ValueError("warping path is not monotonic")
        if previous != (-1, -1):
            di = i - previous[0]
            dj = j - previous[1]
            if (di, dj) not in DTW_STEP_SIZES_SIGMA:
                raise ValueError("warping path contains an unsupported step")
        previous = (i, j)


def path_costs(local_costs: np.ndarray, warping_path: WarpingPath) -> np.ndarray:
    """Local frame costs in chronological warping-path order."""

    if not warping_path:
        return np.asarray([], dtype=float)
    return np.asarray([local_costs[i, j] for i, j in warping_path], dtype=float)


def _euclidean_distance_matrix(reference: np.ndarray, user: np.ndarray) -> np.ndarray:
    """Euclidean local costs for reference columns vs user columns."""

    reference_frames = reference.T[:, np.newaxis, :]
    user_frames = user.T[np.newaxis, :, :]
    return np.sqrt(np.sum(np.square(reference_frames - user_frames), axis=2))


def _as_feature_matrix(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D feature matrix")
    if array.shape[0] == 0:
        raise ValueError(f"{name} has no feature channels")
    if array.shape[1] and not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array
