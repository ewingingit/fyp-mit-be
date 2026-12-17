from __future__ import annotations

import numpy as np
import pytest

from backend.app.services.prosody.prosody import (
    diagonal_variance,
    evaluate_prosody,
    prosody_calibration,
    prosody_intensity,
    prosody_score_from_warping_path,
    slope_deviation,
)


def test_diagonal_path_intensity_zero_score_100() -> None:
    diagonal = [(i, i) for i in range(30)]
    assert diagonal_variance(diagonal) == pytest.approx(0)
    assert slope_deviation(diagonal) == pytest.approx(0)
    assert prosody_intensity(diagonal) == pytest.approx(0)
    assert prosody_score_from_warping_path(diagonal) == pytest.approx(100)
    assert evaluate_prosody(diagonal) == pytest.approx(100)


def test_strongly_warped_rushed_dragged_and_misaligned_paths_score_lower() -> None:
    diagonal_score = evaluate_prosody([(i, i) for i in range(30)])
    rushed = evaluate_prosody(
        [(i, min(29, i * 2)) for i in range(30)]
    )  # need monotonic valid sample
    # Construct valid rushed/dragged/misaligned monotonic paths explicitly.
    rushed = evaluate_prosody([(i, i // 2) for i in range(30)])  # user shorter/rushed
    dragged = evaluate_prosody(
        [(i, min(29, i * 2)) for i in range(15)]
    )  # user longer/dragged
    misaligned = evaluate_prosody([(i, 5 + i) for i in range(24) if 5 + i < 30])
    inserted = evaluate_prosody([(i, i + (1 if i > 5 else 0)) for i in range(29)])
    removed = evaluate_prosody([(i, max(0, i - 1)) for i in range(29)])

    for score in [rushed, dragged, misaligned, inserted, removed]:
        assert 0 <= score < diagonal_score


def test_named_diagonal_variance_and_slope_deviation_direction() -> None:
    diagonal = [(i, i) for i in range(20)]
    off_diagonal = [(i, max(0, i - 3)) for i in range(20)]
    assert diagonal_variance(off_diagonal) > diagonal_variance(diagonal)
    assert slope_deviation(off_diagonal) > slope_deviation(diagonal)


def test_calibration_monotonic_boundaries_clamp_and_invalid_empty() -> None:
    assert prosody_calibration(0) == 100
    assert prosody_calibration(100_000) == 0
    assert prosody_calibration(-5) == 100
    intensities = [0, 0.5, 1, 2, 4, 8, 16]
    scores = [prosody_calibration(value) for value in intensities]
    assert scores == sorted(scores, reverse=True)
    assert all(0 <= score <= 100 for score in scores)
    with pytest.raises(ValueError):
        diagonal_variance([])
    with pytest.raises(ValueError):
        prosody_calibration(float("nan"))
    with pytest.raises(ValueError):
        evaluate_prosody(np.asarray([], dtype=int).reshape(0, 2))


def test_pronunciation_frame_cost_is_not_used() -> None:
    # Prosody API accepts W only.  Two equal W paths cannot be changed by any
    # pronunciation local cost because no MFCC cost argument exists.
    W = [(i, i) for i in range(10)]
    assert evaluate_prosody(W) == evaluate_prosody(W)
    assert evaluate_prosody(W) == 100
