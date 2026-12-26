from __future__ import annotations

import numpy as np
import pytest

from backend.app.services.dtw_alignment.dtw_alignment import run_dtw
from backend.app.services.pronunciation.pronunciation import pronunciation_calibration


def test_dtw_diagonal_warped_monotonicity_clamp_and_real_librosa() -> None:
    rng = np.random.default_rng(2026)
    reference = rng.normal(size=(13, 40))
    diagonal = run_dtw(reference, reference)
    diagonal_path = diagonal.warping_path
    assert diagonal_path == [(i, i) for i in range(reference.shape[1])]
    assert diagonal.local_costs[0, 0] == pytest.approx(0)

    # Inserted user frames force a non-diagonal but valid warping path.
    user_with_insertion = np.concatenate(
        [reference[:, :10], np.zeros((13, 5)), reference[:, 10:]], axis=1
    )
    warped = run_dtw(reference, user_with_insertion)
    assert warped.warping_path != diagonal_path
    offsets = [i - j for i, j in warped.warping_path]
    assert len(set(offsets)) > 1

    i = np.asarray([p[0] for p in warped.warping_path])
    j = np.asarray([p[1] for p in warped.warping_path])
    assert np.all(np.diff(i) >= 0)
    assert np.all(np.diff(j) >= 0)
    assert warped.warping_path[0] == (0, 0)
    assert warped.warping_path[-1] == (
        reference.shape[1] - 1,
        user_with_insertion.shape[1] - 1,
    )


def test_score_calibration_clamped_0_100_and_direction() -> None:
    low = pronunciation_calibration(0)
    high_distance = pronunciation_calibration(1000)
    assert low == 100
    assert high_distance == 0
    assert 0 <= high_distance <= low <= 100
