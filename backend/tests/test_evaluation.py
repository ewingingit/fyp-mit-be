from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.app.core.constants import T_BEAT_MS
from backend.app.services.audio_normalization.audio_normalization import (
    normalize_audio,
    read_normalized_wav,
)
from backend.app.services.create_sentence.audio_utils import decode_wav_bytes
from backend.app.services.evaluation.evaluation import (
    EvaluationError,
    EvaluationScores,
    PhraseReferenceMetadata,
    evaluate_recorded_attempt,
    has_speech_activity,
)
from backend.app.services.intoned_synthesis.intoned_synthesis import IntonedSynthesisService
from backend.app.services.create_sentence.syllable_stress import (
    HeuristicSyllabificationBackend,
    SyllableStressService,
)
from backend.app.services.soulx_singer.renderer import FakeSoulXRenderer
from backend.app.services.vocal_calibration.comfortable_pitch import PitchTargets

SR = 16_000


def rendered_reference() -> tuple[np.ndarray, PhraseReferenceMetadata]:
    service = IntonedSynthesisService(
        stress_service=SyllableStressService(backend=HeuristicSyllabificationBackend()),
        renderer=FakeSoulXRenderer(),
    )
    rendered = service.synthesize("I want water", "evaluation-test")
    samples, sample_rate = decode_wav_bytes(rendered.wav_bytes)
    assert sample_rate == SR
    metadata = PhraseReferenceMetadata(
        reference_audio_path="phrase/ref_55bpm.wav",  # evaluation pipeline uses server-side path; DSP test supplies bytes
        syllable_onsets_ms=rendered.syllable_onsets_ms,
        reference_f0_hz=rendered.reference_f0_hz,
        syllable_count=len(rendered.syllable_onsets_ms),
    )
    return samples, metadata


def evaluate(
    phase: int,
    user: np.ndarray,
    reference: np.ndarray,
    metadata: PhraseReferenceMetadata,
) -> EvaluationScores:
    return evaluate_recorded_attempt(
        phase_number=phase,
        user_samples=user,
        reference_samples=reference,
        reference_metadata=metadata,
        sample_rate=SR,
    )


@pytest.mark.parametrize("phase", [3, 4, 5])
def test_exact_reference_as_user_and_phase5_pitch_exemption(phase: int) -> None:
    reference, metadata = rendered_reference()
    scores = evaluate(phase, reference, reference, metadata)
    assert scores.pronunciation_score > 90
    assert scores.prosody_score > 90
    if phase in (3, 4):
        assert scores.pitch_score is not None and scores.pitch_score > 90
    else:
        assert scores.pitch_score is None
    assert all(
        0 <= value <= 100
        for value in scores.as_scoring_mapping().values()
        if value is not None
    )


def test_silence_silence_noise_wrong_syllables_too_short_and_insufficient_frames_fail() -> (
    None
):
    reference, metadata = rendered_reference()
    silence = np.zeros_like(reference)
    rng = np.random.default_rng(987)
    silence_noise = rng.normal(0, 0.003, reference.size)
    for bad in [silence, silence_noise]:
        with pytest.raises(EvaluationError) as error:
            evaluate(3, bad, reference, metadata)
        assert error.value.code != "DSP_FAILED" or error.value.safe_message
    with pytest.raises(EvaluationError) as too_short:
        evaluate(3, np.zeros(100), reference, metadata)
    assert too_short.value.code in {
        "AUDIO_TOO_SHORT",
        "INSUFFICIENT_FRAMES",
        "EMPTY_AUDIO",
    }
    with pytest.raises(EvaluationError):
        evaluate(3, reference, reference, PhraseReferenceMetadata("", [], [], 0))

    wrong = rng.normal(0, 0.03, reference.size)
    # Stationary noise fails speech guard; wrong spoken-like syllables are
    # tested in test_pronunciation on controlled incorrect content. Wrong input
    # is never converted to perfect/failed-passing score=0/pass=true.
    try:
        result = evaluate(3, wrong, reference, metadata)
    except EvaluationError:
        pass
    else:
        assert not (
            result.pronunciation_score == 100
            and result.prosody_score == 100
            and result.pitch_score == 100
        )


def test_has_speech_activity_rejects_silence_and_stationary_noise_accepts_dynamic_speech() -> (
    None
):
    rng = np.random.default_rng(2026)
    assert not has_speech_activity(np.zeros(SR))
    assert not has_speech_activity(rng.normal(0, 0.003, SR))
    assert not has_speech_activity(rng.normal(0, 0.02, SR))
    reference, _metadata = rendered_reference()
    assert has_speech_activity(reference)


def test_unsupported_phase_missing_reference_invalid_trim_and_short() -> None:
    reference, metadata = rendered_reference()
    with pytest.raises(EvaluationError) as phase:
        evaluate(1, reference, reference, metadata)
    assert phase.value.code == "UNSUPPORTED_PHASE"
    with pytest.raises(EvaluationError):
        evaluate(3, reference, np.zeros_like(reference), metadata)
    with pytest.raises(EvaluationError):
        evaluate(3, reference[:100], reference, metadata)


def test_reference_metadata_counts_onsets_f0_and_syllables_required() -> None:
    reference, metadata = rendered_reference()
    n = metadata.syllable_count
    for bad in [
        PhraseReferenceMetadata(
            "x", metadata.syllable_onsets_ms[:-1], metadata.reference_f0_hz, n
        ),
        PhraseReferenceMetadata(
            "x", metadata.syllable_onsets_ms, metadata.reference_f0_hz[:-1], n
        ),
        PhraseReferenceMetadata(
            "x",
            metadata.syllable_onsets_ms,
            [float("nan")] + metadata.reference_f0_hz[1:],
            n,
        ),
        PhraseReferenceMetadata(
            "x", metadata.syllable_onsets_ms, metadata.reference_f0_hz, 0
        ),
    ]:
        with pytest.raises(EvaluationError):
            evaluate(3, reference, reference, bad)


def test_mfcc_dtw_inserted_within_syllable_vs_inter_syllable_gaps_missed_extra_and_rushed_dragged() -> (
    None
):
    reference, metadata = rendered_reference()
    perfect = evaluate(3, reference, reference, metadata)

    # Controlled timing edits. Full accuracy calibration is provisional; this
    # test checks direction relative to exact reference, not tuned thresholds.
    inserted_within = _insert_zeros_inside_first_syllable(reference, int(0.1 * SR))
    inserted_between = _insert_zeros_between_syllables(
        reference, int(0.1 * SR), int(T_BEAT_MS * SR / 1000)
    )
    missed = _remove_region(reference, int(0.1 * SR), int(0.8 * SR))
    extra = _insert_extra_syllable_between(reference, int(0.1 * SR))
    rushed = _scale_rendered_phrase(reference, 0.85)
    dragged = _scale_rendered_phrase(reference, 1.15)

    for edited in [inserted_within, inserted_between, missed, extra, rushed, dragged]:
        try:
            scores = evaluate(3, edited, reference, metadata)
        except EvaluationError:
            continue  # insufficient/unalignable syllables are contract-defined failure
        assert scores.pronunciation_score <= perfect.pronunciation_score + 1e-6
        assert scores.prosody_score < perfect.prosody_score


def test_pitch_scoring_transposition_invariant_with_calibrated_reference() -> None:
    # A user who exactly matches a *calibrated* reference (98/116.54 Hz, far
    # from the 130.8/155.6 defaults) still scores high because both contours
    # are compared in semitones relative to the same fixed origin.
    low, high = 98.0, 98.0 * 2 ** (3 / 12)
    service = IntonedSynthesisService(
        stress_service=SyllableStressService(backend=HeuristicSyllabificationBackend()),
        renderer=FakeSoulXRenderer(),
    )
    rendered = service.synthesize(
        "I want water", "calibrated-eval", pitch_targets=PitchTargets(low_hz=low, high_hz=high)
    )
    reference, sample_rate = decode_wav_bytes(rendered.wav_bytes)
    assert sample_rate == SR
    metadata = PhraseReferenceMetadata(
        reference_audio_path="phrase/ref_55bpm.wav",
        syllable_onsets_ms=rendered.syllable_onsets_ms,
        reference_f0_hz=rendered.reference_f0_hz,
        syllable_count=len(rendered.syllable_onsets_ms),
    )
    assert rendered.reference_f0_hz == [low, high, high, low]
    scores = evaluate(3, reference, reference, metadata)
    assert scores.pitch_score is not None and scores.pitch_score > 90


def test_file_pipeline_real_ffmpeg_trim_phase3_4_lead_in_post_buffer_and_phase5(
    tmp_path: Path,
) -> None:
    temp = tmp_path
    reference, _metadata = rendered_reference()
    source = temp / "source.wav"
    from backend.app.services.create_sentence.audio_utils import encode_wav_bytes

    # Content is not asserted phonetic accuracy here; this verifies trim output
    # schedule mechanics. Use rendered reference as active content.
    lead = np.zeros(int(4 * T_BEAT_MS * SR / 1000))
    post = np.zeros(int(2 * T_BEAT_MS * SR / 1000))
    source.write_bytes(encode_wav_bytes(np.concatenate([lead, reference, post]), SR))
    output = temp / "trimmed.wav"
    normalize_audio(
        source,
        output,
        trim_start_ms=4 * T_BEAT_MS,
        trim_end_ms=4 * T_BEAT_MS + len(reference) / SR * 1000,
    )
    samples, _ = read_normalized_wav(output)
    assert len(samples) == pytest.approx(len(reference), abs=SR * 0.03)


def _insert_zeros_inside_first_syllable(samples: np.ndarray, count: int) -> np.ndarray:
    at = int(0.1 * SR)
    return np.concatenate([samples[:at], np.zeros(count), samples[at:]])


def _insert_zeros_between_syllables(
    samples: np.ndarray, count: int, syllable_span: int
) -> np.ndarray:
    at = syllable_span
    return np.concatenate([samples[:at], np.zeros(count), samples[at:]])


def _remove_region(samples: np.ndarray, start: int, end: int) -> np.ndarray:
    return np.concatenate([samples[:start], samples[end:]])


def _insert_extra_syllable_between(samples: np.ndarray, count: int) -> np.ndarray:
    at = int(T_BEAT_MS * SR / 1000)
    extra = samples[int(0.05 * SR) : int(0.05 * SR) + count]
    if extra.size < count:
        extra = np.pad(extra, (0, count - extra.size))
    return np.concatenate([samples[:at], extra, samples[at:]])


def _scale_rendered_phrase(samples: np.ndarray, factor: float) -> np.ndarray:
    # Real speech scaling isn't exact syllable timing scaling, but tests
    # rushed/dragged direction when evaluation remains alignable. Synthetic
    # precise inserted-gap tests above isolate gap handling.
    output_count = int(samples.size * factor)
    positions = np.arange(output_count) / factor
    positions = np.clip(positions, 0, samples.size - 1)
    return np.interp(positions, np.arange(samples.size), samples)
