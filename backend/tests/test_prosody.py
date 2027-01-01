from __future__ import annotations

import numpy as np
import pytest

from backend.app.core.constants import BEAT_TOLERANCE_MS
from backend.app.services.prosody.prosody import (
    PROSODY_TIMING_ERROR_CEILING_MS,
    PROSODY_TOLERANCE_FRAMES,
    diagonal_variance,
    evaluate_prosody,
    mean_offset_deviation,
    prosody_calibration,
    prosody_intensity,
    prosody_intensity_from_timing_errors,
    prosody_score_from_timing_errors,
    prosody_score_from_warping_path,
    slope_deviation,
    syllable_onset_timing_errors_ms,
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


def test_normalized_diagnostics_and_local_step_deviation() -> None:
    drift = np.arange(0, 40, dtype=int) // 8
    path = [(int(i), int(i - drift[i])) for i in range(40)]
    raw_offsets = np.asarray([i - j for i, j in path], dtype=float)
    assert diagonal_variance(path) == pytest.approx(
        float(np.var(raw_offsets / PROSODY_TOLERANCE_FRAMES))
    )
    assert mean_offset_deviation(path) == pytest.approx(
        float(np.mean(np.abs(raw_offsets)) / PROSODY_TOLERANCE_FRAMES)
    )
    step_deviations = []
    for (previous_i, previous_j), (i, j) in zip(path, path[1:]):
        di = i - previous_i
        dj = j - previous_j
        magnitude = max(abs(di), abs(dj))
        step_deviations.append(abs(di - dj) / magnitude if magnitude else 1.0)
    assert slope_deviation(path) == pytest.approx(
        float(np.mean(step_deviations))
    )
    assert slope_deviation([(i, i) for i in range(20)]) == pytest.approx(0)
    assert slope_deviation([(i, i) for i in range(20)][::-1]) == pytest.approx(0)
    assert slope_deviation([(0, 0)]) == 0.0
    assert slope_deviation([(5, 5)]) == pytest.approx(1.0)
    assert slope_deviation([(0, 0), (0, 0)]) == pytest.approx(1.0)
    assert prosody_intensity(path) == pytest.approx(
        0.5 * diagonal_variance(path)
        + 0.5 * slope_deviation(path)
        + 0.1 * mean_offset_deviation(path)
    )


def test_small_timing_drift_does_not_clamp_prosody_to_zero() -> None:
    slight_drift = [(i, i - i // 10) for i in range(100)]
    score = evaluate_prosody(slight_drift)
    assert 80 < score < 100


def test_timing_mode_allows_uniform_on_beat_offset_and_rejects_excess() -> None:
    starts = [0.0, 100.0, 200.0]
    diagonal = [(i, i) for i in range(40)]
    assert syllable_onset_timing_errors_ms(
        diagonal, starts, hop_length_ms=10
    ) == pytest.approx([0.0, 0.0, 0.0])
    assert evaluate_prosody(
        diagonal, reference_start_ms=starts, hop_length_ms=10
    ) == pytest.approx(100)

    for frame_offset in (10, 25):
        path = [(i, i + frame_offset) for i in range(40)]
        assert syllable_onset_timing_errors_ms(
            path, starts, hop_length_ms=10
        ) == pytest.approx([frame_offset * 10.0] * 3)
        assert evaluate_prosody(
            path, reference_start_ms=starts, hop_length_ms=10
        ) == pytest.approx(100)

    for uniform_ms in (-BEAT_TOLERANCE_MS, 0.0, BEAT_TOLERANCE_MS):
        assert prosody_intensity_from_timing_errors(
            [uniform_ms, uniform_ms, uniform_ms]
        ) == pytest.approx(0)

    exceeded = [(i, i + 30) for i in range(40)]
    assert syllable_onset_timing_errors_ms(
        exceeded, starts, hop_length_ms=10
    ) == pytest.approx([300.0, 300.0, 300.0])
    expected_intensity = 100.0 / PROSODY_TIMING_ERROR_CEILING_MS
    assert prosody_intensity_from_timing_errors(
        [300.0, 300.0, 300.0]
    ) == pytest.approx(expected_intensity)
    assert evaluate_prosody(
        exceeded, reference_start_ms=starts, hop_length_ms=10
    ) == pytest.approx(80)
    assert evaluate_prosody(
        [(i, i + 60) for i in range(40)],
        reference_start_ms=starts,
        hop_length_ms=10,
    ) == pytest.approx(0)


def test_timing_mode_jitter_and_trailing_silence() -> None:
    starts = [0.0, 100.0, 200.0]
    jittery = [
        (i, i + (0 if i < 10 else 10 if i < 20 else 20))
        for i in range(30)
    ]
    errors = syllable_onset_timing_errors_ms(jittery, starts, hop_length_ms=10)
    assert errors == pytest.approx([0.0, 100.0, 200.0])
    assert 0 < prosody_intensity_from_timing_errors(errors) < 1
    assert 0 < prosody_score_from_timing_errors(errors) < 100
    assert prosody_score_from_timing_errors(errors) == pytest.approx(
        prosody_calibration(prosody_intensity_from_timing_errors(errors))
    )

    trailing = [(i, i) for i in range(30)] + [(29, j) for j in range(31, 45)]
    trailing_starts = [0.0, 100.0, 150.0]
    assert syllable_onset_timing_errors_ms(
        trailing, trailing_starts, hop_length_ms=10
    ) == pytest.approx([0.0, 0.0, 0.0])
    assert evaluate_prosody(
        trailing, reference_start_ms=trailing_starts, hop_length_ms=10
    ) == pytest.approx(100)


def test_timing_mode_missing_syllable_and_validation_errors() -> None:
    path = [(0, 0), (1, 1), (5, 5)]
    with pytest.raises(
        ValueError, match=r"reference syllable 1 has no DTW-aligned frames"
    ):
        syllable_onset_timing_errors_ms(path, [0.0, 20.0], hop_length_ms=10)
    with pytest.raises(
        ValueError, match=r"reference syllable 1 has no DTW-aligned frames"
    ):
        evaluate_prosody(path, reference_start_ms=[0.0, 20.0], hop_length_ms=10)

    assert syllable_onset_timing_errors_ms([(0, 0)], [0.0]) == [0.0]
    with pytest.raises(ValueError):
        syllable_onset_timing_errors_ms([(i, i) for i in range(5)], [])
    with pytest.raises(ValueError):
        prosody_intensity_from_timing_errors([])
    with pytest.raises(ValueError):
        prosody_intensity_from_timing_errors([0.0, float("nan")])


def test_timing_mode_start_ordering_bounds_and_duplicate_policy() -> None:
    diagonal = [(i, i) for i in range(20)]
    assert syllable_onset_timing_errors_ms(
        diagonal, [0.0, 0.0, 100.0], hop_length_ms=10
    ) == pytest.approx([0.0, 0.0, 0.0])
    assert syllable_onset_timing_errors_ms(
        diagonal, [100.0, 100.0], hop_length_ms=10
    ) == pytest.approx([0.0, 0.0])
    assert syllable_onset_timing_errors_ms(
        [(0, 0), (1, 3)], [0.0], hop_length_ms=10
    ) == pytest.approx([20.0])
    with pytest.raises(ValueError, match="non-decreasing"):
        syllable_onset_timing_errors_ms(
            diagonal, [100.0, 0.0], hop_length_ms=10
        )
    with pytest.raises(ValueError, match="exceeds DTW warping path"):
        syllable_onset_timing_errors_ms(diagonal, [200.0], hop_length_ms=10)
    with pytest.raises(ValueError, match="exceeds DTW warping path"):
        syllable_onset_timing_errors_ms(
            [(0, 0), (1, 1), (5, 5)], [60.0], hop_length_ms=10
        )
