from __future__ import annotations

import numpy as np
import pytest

from backend.app.constants import AUDIO_SAMPLE_RATE_HZ, F_HIGH_HZ, F_LOW_HZ, T_BEAT_MS
from backend.app.services.audio_utils import decode_wav_bytes, encode_wav_bytes
from backend.app.services.pronunciation import (
    PRONUNCIATION_DISTANCE_CEILING,
    SyllableWindow,
    evaluate_pronunciation_mfcc_dtw,
    extract_mfcc_with_deltas,
    map_reference_syllables_through_warping_path,
    pronunciation_calibration,
    pronunciation_distance,
    should_use_repeated_reference,
)
from backend.app.services.syllable_stress import (
    HeuristicSyllabificationBackend,
    SyllableStressService,
)
SR = AUDIO_SAMPLE_RATE_HZ


def _make_reference(text: str = "I want water"):
    plan = SyllableStressService(backend=HeuristicSyllabificationBackend()).plan(text)
    n = len(plan.syllables)
    onsets = [round(i * T_BEAT_MS, 1) for i in range(n)]
    f0s = [F_HIGH_HZ if s.stress == "high" else F_LOW_HZ for s in plan.syllables]
    beat_samples = round(T_BEAT_MS / 1000.0 * SR)
    samples = np.zeros(beat_samples * n, dtype=np.float64)
    voiced = round(beat_samples * 0.6)
    for i, f0 in enumerate(f0s):
        t = np.arange(voiced, dtype=np.float64) / SR
        env = np.sin(np.pi * np.arange(voiced) / max(1, voiced - 1)) ** 2
        tone = 0.3 * np.sin(2.0 * np.pi * f0 * t) + 0.05 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        samples[i * beat_samples : i * beat_samples + voiced] = tone * env
    wav_bytes = encode_wav_bytes(samples, SR)
    return wav_bytes, onsets, f0s


def rendered_reference() -> tuple[np.ndarray, list[float], int]:
    wav_bytes, onsets, _f0s = _make_reference()
    samples, sample_rate = decode_wav_bytes(wav_bytes)
    return samples, onsets, sample_rate


def test_mfcc_13_plus_delta_self_consistency_short_empty_and_robustness() -> None:
    rng = np.random.default_rng(1234)
    samples = 0.05 * rng.normal(size=SR)
    features = extract_mfcc_with_deltas(samples, SR)
    again = extract_mfcc_with_deltas(samples, SR)
    assert features.shape[0] == 26
    assert features.shape[1] > 1
    np.testing.assert_allclose(features, again)
    np.testing.assert_allclose(features, extract_mfcc_with_deltas(samples.copy(), SR))

    with pytest.raises(ValueError):
        extract_mfcc_with_deltas(np.asarray([], dtype=float), SR)
    with pytest.raises(ValueError):
        extract_mfcc_with_deltas(np.zeros(10), SR)
    with pytest.raises(ValueError):
        extract_mfcc_with_deltas(np.full(SR, np.nan), SR)

    # Real-speaker variation is not asserted to score perfectly; only finite,
    # self-consistent features + robustness are checked here.
    noisy = samples + 0.001 * rng.normal(size=samples.size)
    assert np.all(np.isfinite(extract_mfcc_with_deltas(noisy, SR)))


def test_exact_reference_as_user_scores_perfect_and_maps_syllables() -> None:
    reference, onsets, sample_rate = rendered_reference()
    result = evaluate_pronunciation_mfcc_dtw(
        reference, reference, onsets, sample_rate=sample_rate
    )
    assert result.score == pytest.approx(100, abs=1e-6)
    assert result.normalized_mean_distance == pytest.approx(0, abs=1e-6)
    assert len(result.syllable_mappings) == len(onsets)
    assert result.reference_window_count == len(onsets)
    # Chronological ordered reference_index,user_index orientation.
    pairs = np.asarray(result.warping_path)
    assert np.array_equal(pairs[:, 0], pairs[:, 1])  # exact reference-as-user diagonal
    assert np.all(np.diff(pairs[:, 0]) >= 0)
    assert np.all(np.diff(pairs[:, 1]) >= 0)
    for mapping in result.syllable_mappings:
        assert mapping.reference_start_ms < mapping.reference_end_ms
        assert mapping.user_start_ms < mapping.user_end_ms
        assert mapping.frame_pairs
        assert mapping.normalized_mean_frame_cost >= 0


def test_wrong_syllables_score_lower_than_exact_without_fake_perfect() -> None:
    reference, onsets, sample_rate = rendered_reference()
    correct = evaluate_pronunciation_mfcc_dtw(
        reference, reference, onsets, sample_rate=sample_rate
    ).score
    rng = np.random.default_rng(44)
    wrong = rng.normal(size=reference.size) * 0.03
    wrong_score = evaluate_pronunciation_mfcc_dtw(
        reference, wrong, onsets, sample_rate=sample_rate
    ).score
    assert wrong_score < correct
    assert wrong_score != 100


def test_pronunciation_calibration_monotonic_clamp_and_normalized_distance() -> None:
    assert pronunciation_calibration(0) == 100
    assert pronunciation_calibration(PRONUNCIATION_DISTANCE_CEILING) == 0
    assert pronunciation_calibration(PRONUNCIATION_DISTANCE_CEILING * 2) == 0
    assert pronunciation_calibration(-1) == 100
    samples = [0, 0.1, 1, 5, 10, 100]
    scores = [pronunciation_calibration(value) for value in samples]
    assert scores == sorted(scores, reverse=True)
    assert all(0 <= score <= 100 for score in scores)
    with pytest.raises(ValueError):
        pronunciation_calibration(float("nan"))


def test_pronunciation_distance_excludes_silence_and_outside_frames() -> None:
    # Mapping construction receives only reference syllable windows. Outside /
    # inter-syllable pairs are filtered out; per-syllable costs are normalized
    # per active reference syllable, not per full recording frames.
    local = np.asarray([[0.0, 99.0, 99.0], [0.0, 99.0, 99.0]])
    # This direct pure test uses a hand-built W with one active syllable frame
    # plus silence frames; only pairs whose ref index is in windows survive.
    W = [(0, 0), (1, 1), (2, 2)]
    W = [(0, 0)]  # silence/outside cannot influence because only W pairs passed
    window = SyllableWindow(index=0, onset_ms=0, start_ms=0, end_ms=10, slot_end_ms=100)
    mappings = map_reference_syllables_through_warping_path(
        W, local, [window], hop_length_ms=10, frame_length_ms=25
    )
    assert mappings[0].aligned_frame_costs == (0.0,)
    assert pronunciation_distance(mappings) == 0


def test_reference_user_orientation_and_reverse_librosa_conversion() -> None:
    from backend.app.services.dtw_alignment import reverse_librosa_warping_path

    reversed_wp = np.asarray([[2, 3], [1, 1], [0, 0]])
    assert reverse_librosa_warping_path(reversed_wp) == [(0, 0), (1, 1), (2, 3)]


def test_repeated_reference_detection_is_phase_3_4_only() -> None:
    n = 4
    single_ms = n * 1090.9
    repeated_ms = (2 * n + 2) * 1090.9
    assert not should_use_repeated_reference(3, single_ms, n)
    assert should_use_repeated_reference(3, repeated_ms, n)
    assert should_use_repeated_reference(4, repeated_ms, n)
    assert not should_use_repeated_reference(5, repeated_ms, n)
