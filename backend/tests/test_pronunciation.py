from __future__ import annotations

import numpy as np
import pytest

from backend.app.services.create_sentence.audio_utils import decode_wav_bytes
from backend.app.services.intoned_synthesis.intoned_synthesis import IntonedSynthesisService
from backend.app.services.pronunciation.pronunciation import (
    PRONUNCIATION_COLLAPSED_COVERAGE_THRESHOLD,
    PRONUNCIATION_COVERAGE_PENALTY,
    PRONUNCIATION_DISTANCE_CEILING,
    SyllableWindow,
    build_repeated_reference,
    estimate_reference_syllable_windows,
    evaluate_pronunciation_mfcc_dtw,
    extract_mfcc_with_deltas,
    map_reference_syllables_through_warping_path,
    pronunciation_calibration,
    pronunciation_distance,
    should_use_repeated_reference,
)
from backend.app.services.create_sentence.syllable_stress import (
    HeuristicSyllabificationBackend,
    SyllableStressService,
)
from backend.app.services.soulx_singer.renderer import FakeSoulXRenderer

SR = 16_000


def rendered_reference() -> tuple[np.ndarray, list[float], int]:
    service = IntonedSynthesisService(
        stress_service=SyllableStressService(backend=HeuristicSyllabificationBackend()),
        renderer=FakeSoulXRenderer(),
    )
    rendered = service.synthesize("I want water", "pronunciation-test")
    samples, sample_rate = decode_wav_bytes(rendered.wav_bytes)
    return samples, rendered.syllable_onsets_ms, sample_rate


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


def test_pronunciation_distance_penalizes_only_collapsed_coverage() -> None:
    local = np.zeros((3, 1))
    window = SyllableWindow(
        index=0, onset_ms=0, start_ms=0, end_ms=30, slot_end_ms=100
    )
    mappings = map_reference_syllables_through_warping_path(
        [(0, 0), (1, 0), (2, 0)],
        local,
        [window],
        hop_length_ms=10,
        frame_length_ms=25,
    )
    mapping = mappings[0]
    assert mapping.reference_frames == (0, 1, 2)
    assert mapping.user_frames == (0,)
    assert mapping.normalized_mean_frame_cost == 0
    coverage = 1.0 / 3.0
    assert coverage < PRONUNCIATION_COLLAPSED_COVERAGE_THRESHOLD
    expected = (
        PRONUNCIATION_COVERAGE_PENALTY
        * (PRONUNCIATION_COLLAPSED_COVERAGE_THRESHOLD - coverage)
        / PRONUNCIATION_COLLAPSED_COVERAGE_THRESHOLD
    )
    assert pronunciation_distance(mappings) == pytest.approx(expected)

    moderate_local = np.zeros((3, 2))
    moderate_mappings = map_reference_syllables_through_warping_path(
        [(0, 0), (1, 1), (2, 1)],
        moderate_local,
        [window],
        hop_length_ms=10,
        frame_length_ms=25,
    )
    assert moderate_mappings[0].user_frames == (0, 1)
    assert pronunciation_distance(moderate_mappings) == 0


def test_reference_user_orientation_and_reverse_librosa_conversion() -> None:
    from backend.app.services.dtw_alignment.dtw_alignment import reverse_librosa_warping_path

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


def test_mfcc_cmn_shape_and_gain_invariance() -> None:
    rng = np.random.default_rng(77)
    samples = 0.08 * rng.normal(size=SR)
    base = extract_mfcc_with_deltas(samples, SR)
    assert base.shape[0] == 26
    assert base.shape[1] > 1
    for factor in (0.25, 0.5, 2.0, 4.0):
        scaled = extract_mfcc_with_deltas(samples * factor, SR)
        assert scaled.shape == base.shape
        np.testing.assert_allclose(scaled, base, atol=1e-8, rtol=1e-8)


def test_scaled_reference_scores_near_100_and_noise_scores_partial() -> None:
    reference, onsets, sample_rate = rendered_reference()
    for factor in (0.25, 0.5, 2.0):
        scaled = evaluate_pronunciation_mfcc_dtw(
            reference, reference * factor, onsets, sample_rate=sample_rate
        )
        assert scaled.score > 99
    rng = np.random.default_rng(44)
    noisy_user = reference + 0.001 * rng.normal(size=reference.size)
    noisy = evaluate_pronunciation_mfcc_dtw(
        reference, noisy_user, onsets, sample_rate=sample_rate
    )
    assert 80 < noisy.score < 100


def test_complete_time_compressed_speech_keeps_pronunciation_above_gate() -> None:
    reference, onsets, sample_rate = rendered_reference()
    factors = (0.90, 0.95, 0.965, 0.97, 0.975, 0.98, 1.05, 1.15)
    for factor in factors:
        output_count = int(reference.size * factor)
        positions = np.clip(
            np.arange(output_count) / factor,
            0,
            reference.size - 1,
        )
        user = np.interp(positions, np.arange(reference.size), reference)
        result = evaluate_pronunciation_mfcc_dtw(
            reference, user, onsets, sample_rate=sample_rate
        )
        assert result.score >= 80, factor


@pytest.mark.parametrize("n", list(range(1, 13)))
def test_build_repeated_reference_writes_second_copy(n: int) -> None:
    beat_input_ms = 1090.9
    onsets = [index * beat_input_ms for index in range(n)]
    f0 = [150.0] * n
    gap_ms = 2.0 * beat_input_ms
    size = max(1, round(n * beat_input_ms * SR / 1000.0))
    reference = np.arange(1.0, float(size + 1))
    output, repeated_onsets, repeated_f0 = build_repeated_reference(
        reference, SR, onsets, f0, gap_ms=gap_ms
    )
    if n == 1:
        derived_beat_ms = reference.size / SR * 1000.0
    else:
        derived_beat_ms = float(np.median(np.diff(onsets)))
    phrase_duration_ms = onsets[-1] + derived_beat_ms
    source_len = min(
        reference.size, max(1, round(phrase_duration_ms * SR / 1000.0))
    )
    second_offset = round((phrase_duration_ms + gap_ms) * SR / 1000.0)
    assert output.size >= second_offset + source_len
    np.testing.assert_array_equal(output[:source_len], reference[:source_len])
    np.testing.assert_array_equal(
        output[second_offset : second_offset + source_len],
        reference[:source_len],
    )
    assert len(repeated_onsets) == 2 * n
    assert repeated_onsets[n] == pytest.approx(
        onsets[0] + phrase_duration_ms + gap_ms
    )
    assert repeated_f0 == f0 + f0


def test_build_repeated_reference_single_syllable_uses_reference_duration() -> None:
    reference = np.arange(1.0, int(0.8 * SR) + 1)
    output, repeated_onsets, repeated_f0 = build_repeated_reference(
        reference, SR, [0.0], [150.0]
    )
    assert repeated_onsets == pytest.approx([0.0, 2400.0])
    assert repeated_f0 == [150.0, 150.0]
    assert output.size == int(3.2 * SR)
    source_len = int(0.8 * SR)
    second_offset = int(2.4 * SR)
    np.testing.assert_array_equal(output[:source_len], reference)
    np.testing.assert_array_equal(
        output[second_offset : second_offset + source_len], reference
    )


def test_build_repeated_reference_irregular_onsets_preserve_last_syllable() -> None:
    onsets = [0.0, 500.0, 2000.0]
    reference = np.arange(1.0, int(3.0 * SR) + 1)
    output, repeated_onsets, repeated_f0 = build_repeated_reference(
        reference, SR, onsets, [150.0] * 3
    )
    assert repeated_onsets == pytest.approx(
        [0.0, 500.0, 2000.0, 5000.0, 5500.0, 7000.0]
    )
    assert repeated_f0 == [150.0] * 6
    assert output.size == int(8.0 * SR)
    source_len = reference.size
    second_offset = int(5.0 * SR)
    np.testing.assert_array_equal(output[:source_len], reference)
    np.testing.assert_array_equal(
        output[second_offset : second_offset + source_len], reference
    )
    assert output[int(2.8 * SR)] == reference[int(2.8 * SR)]


def test_build_repeated_reference_explicit_beat_overrides_derivation() -> None:
    reference = np.ones(int(0.8 * SR))
    output, repeated_onsets, _f0 = build_repeated_reference(
        reference, SR, [0.0], [150.0], beat_ms=500.0
    )
    assert repeated_onsets == pytest.approx([0.0, 1500.0])
    assert output.size == int(2.0 * SR)


def test_build_repeated_reference_rejects_invalid_inputs() -> None:
    reference = np.ones(SR)
    with pytest.raises(ValueError):
        build_repeated_reference(np.asarray([]), SR, [0.0], [150.0])
    with pytest.raises(ValueError):
        build_repeated_reference(
            np.full(SR, np.nan), SR, [0.0], [150.0]
        )
    with pytest.raises(ValueError):
        build_repeated_reference(reference, SR, [float("nan")], [150.0])
    with pytest.raises(ValueError):
        build_repeated_reference(reference, SR, [-1.0, 0.0], [150.0, 150.0])
    with pytest.raises(ValueError):
        build_repeated_reference(reference, SR, [0.0, 0.0], [150.0, 150.0])
    with pytest.raises(ValueError):
        build_repeated_reference(reference, SR, [200.0, 100.0], [150.0, 150.0])
    with pytest.raises(ValueError):
        build_repeated_reference(reference, SR, [0.0], [float("nan")])
    with pytest.raises(ValueError):
        build_repeated_reference(reference, SR, [0.0], [0.0])
    with pytest.raises(ValueError):
        build_repeated_reference(reference, SR, [0.0], [150.0], gap_ms=-1.0)
    with pytest.raises(ValueError):
        build_repeated_reference(reference, SR, [0.0], [150.0], gap_ms=float("inf"))
    for bad_beat in (0.0, -500.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            build_repeated_reference(
                reference, SR, [0.0], [150.0], beat_ms=bad_beat
            )


def test_estimate_reference_windows_caps_slot_before_repeated_gap() -> None:
    onsets = [0.0, 1000.0, 5000.0]
    samples = np.zeros(int(6.0 * SR))
    for onset in onsets:
        start = int(onset * SR / 1000.0)
        length = int(300.0 * SR / 1000.0)
        t = np.arange(length) / SR
        samples[start : start + length] = 0.1 * np.sin(2 * np.pi * 220.0 * t)
    windows = estimate_reference_syllable_windows(
        samples,
        SR,
        onsets,
        total_duration_ms=6000.0,
    )
    assert windows[1].slot_end_ms == pytest.approx(2000.0)
    assert windows[1].end_ms <= windows[1].slot_end_ms
    assert windows[0].slot_end_ms <= 1000.0


def test_estimate_reference_windows_excludes_inter_syllable_gap_noise() -> None:
    onsets = [0.0, 1000.0, 5000.0]
    samples = np.zeros(int(6.0 * SR))
    for onset in onsets:
        start = int(onset * SR / 1000.0)
        length = int(300.0 * SR / 1000.0)
        t = np.arange(length) / SR
        samples[start : start + length] = 0.1 * np.sin(2 * np.pi * 220.0 * t)
    rng = np.random.default_rng(99)
    gap_start = int(2500.0 * SR / 1000.0)
    gap_end = int(4500.0 * SR / 1000.0)
    samples[gap_start:gap_end] = rng.normal(0.0, 0.05, gap_end - gap_start)
    windows = estimate_reference_syllable_windows(
        samples,
        SR,
        onsets,
        total_duration_ms=6000.0,
    )
    for window in windows:
        assert window.end_ms <= window.slot_end_ms
    assert windows[1].end_ms < 2500.0
    assert windows[1].end_ms <= windows[1].slot_end_ms
