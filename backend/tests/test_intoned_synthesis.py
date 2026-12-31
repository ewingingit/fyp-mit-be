"""Tests for the intoned synthesis pipeline (FR-PHR-03)."""

from __future__ import annotations

import io
import json
import math
import wave

import numpy as np
import pytest

from backend.app.core.constants import (
    AUDIO_CHANNELS,
    AUDIO_MIME_TYPE,
    AUDIO_SAMPLE_RATE_HZ,
    AUDIO_SAMPLE_WIDTH_BITS,
    BPM,
    F_HIGH_HZ,
    F_LOW_HZ,
    T_BEAT_MS,
    beat_ms_for_bpm,
)
from backend.app.services.create_sentence import audio_utils
from backend.app.services.create_sentence.syllable_stress import (
    HeuristicSyllabificationBackend,
    SyllableStressService,
)
from backend.app.services.intoned_synthesis import intoned_synthesis
from backend.app.services.intoned_synthesis.intoned_synthesis import (
    IntonedSynthesisService,
    SynthesisDependencyError,
    SynthesisError,
    verify_rendered_phrase,
)
from backend.app.services.soulx_singer.renderer import (
    FakeSoulXRenderer,
    SoulXDependencyError,
    SoulXRenderError,
    derive_deterministic_seed,
)
from backend.app.services.vocal_calibration.comfortable_pitch import PitchTargets

SR = AUDIO_SAMPLE_RATE_HZ
BEAT_SECONDS = T_BEAT_MS / 1000.0
PHRASE_ID = "22222222-2222-4222-8222-222222222222"


def _service(text_backend: HeuristicSyllabificationBackend | None = None) -> IntonedSynthesisService:
    return IntonedSynthesisService(
        stress_service=SyllableStressService(backend=text_backend or HeuristicSyllabificationBackend()),
        renderer=FakeSoulXRenderer(),
    )


def test_contract_constants_align_with_requirements() -> None:
    assert BPM == 55
    assert T_BEAT_MS == 1090.9
    assert round(beat_ms_for_bpm(BPM), 1) == T_BEAT_MS
    assert F_LOW_HZ == 130.8
    assert F_HIGH_HZ == 155.6
    derived = F_LOW_HZ * (2.0 ** (3.0 / 12.0))
    assert math.isclose(F_HIGH_HZ, derived, abs_tol=0.1)
    assert F_HIGH_HZ > F_LOW_HZ
    assert AUDIO_MIME_TYPE == "audio/wav"
    assert AUDIO_SAMPLE_WIDTH_BITS == 16


def test_rendered_wav_is_mono_16bit_pcm_n_beats_and_not_placeholder() -> None:
    audio = _service().synthesize("Sleepy", PHRASE_ID)
    wav_bytes = audio.wav_bytes
    samples, sample_rate = audio_utils.decode_wav_bytes(wav_bytes)
    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"
    assert sample_rate == SR
    assert samples.size > 0
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    assert peak > 0.05
    assert 0.0 < peak <= 1.0

    with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
        assert wav_file.getnchannels() == AUDIO_CHANNELS == 1
        assert wav_file.getsampwidth() == AUDIO_SAMPLE_WIDTH_BITS // 8 == 2
        assert wav_file.getframerate() == SR
        assert wav_file.getnframes() == round(2 * BEAT_SECONDS * SR)

    expected_duration = 2 * BEAT_SECONDS
    assert audio.duration_seconds == pytest.approx(expected_duration, abs=1.0 / SR)
    assert samples.size / sample_rate == pytest.approx(expected_duration, abs=1.0 / SR)


def test_per_syllable_f0_low_high_assignment_onsets_and_no_overlap() -> None:
    audio = _service().synthesize("I want water", PHRASE_ID)
    n = len(audio.plan.syllables)
    assert n == 4
    assert [segment.text for segment in audio.plan.syllables] == ["I", "want", "wa", "ter"]
    assert [segment.stress for segment in audio.plan.syllables] == ["low", "high", "high", "low"]
    assert len(audio.syllable_onsets_ms) == n
    assert len(audio.reference_f0_hz) == n
    assert audio.syllable_onsets_ms == [0.0, 1090.9, 2181.8, 3272.7]
    assert audio.syllable_onsets_ms == [round(i * T_BEAT_MS, 1) for i in range(n)]
    assert audio.reference_f0_hz == [F_LOW_HZ, F_HIGH_HZ, F_HIGH_HZ, F_LOW_HZ]
    assert audio.soulx_prompt_id

    for index, segment in enumerate(audio.plan.syllables):
        assert segment.onset_ms == audio.syllable_onsets_ms[index]
        if index:
            previous_onset = audio.syllable_onsets_ms[index - 1]
            assert audio.syllable_onsets_ms[index] - previous_onset == pytest.approx(T_BEAT_MS, abs=0.1)
            assert audio.syllable_onsets_ms[index] > previous_onset

    assert len(np.asarray(audio.samples)) / audio.sample_rate == pytest.approx(n * BEAT_SECONDS, abs=1.0 / SR)

    verify_rendered_phrase(
        samples=np.asarray(audio.samples, dtype=np.float64),
        sample_rate=audio.sample_rate,
        syllable_count=n,
        syllable_onsets_ms=audio.syllable_onsets_ms,
        reference_f0_hz=audio.reference_f0_hz,
    )


def test_sampled_f0_near_target_per_syllable_and_silence_gaps() -> None:
    audio = _service().synthesize("I want water", PHRASE_ID)
    rendered = np.asarray(audio.samples, dtype=np.float64)
    sample_rate = audio.sample_rate
    import parselmouth

    sound = parselmouth.Sound(rendered, sampling_frequency=float(sample_rate), start_time=0.0)
    for index, onset_ms in enumerate(audio.syllable_onsets_ms):
        start = onset_ms / 1000.0
        end = start + BEAT_SECONDS
        target = audio.reference_f0_hz[index]
        values = intoned_synthesis._f0_values_in_window(sound, start, end)
        assert any(
            abs(1200.0 * math.log2(value / target)) <= 50.0 for value in values
        ), (index, target, values[:10])

        slot_start = round(start * sample_rate)
        slot_end = round(end * sample_rate)
        slot = rendered[slot_start:slot_end]
        silence_threshold = max(1e-5, float(np.max(np.abs(rendered))) * 0.001)
        assert np.any(np.abs(slot) <= silence_threshold), f"syllable {index} slot has no silence padding"
    # Leading/trailing silence + pads are intentional; actual voiced speech
    # verification above prevents silence-only placeholder output.


def test_soulx_render_error_surfaces_as_synthesis_error() -> None:
    class FailingRenderer:
        def render(self, metadata, *, prompt_id, control, seed, cfg):
            raise SoulXRenderError("SoulX returned silence, not rendered speech.")

    service = IntonedSynthesisService(
        stress_service=SyllableStressService(backend=HeuristicSyllabificationBackend()),
        renderer=FailingRenderer(),
    )
    with pytest.raises(SynthesisError) as excinfo:
        service.synthesize("Sleepy", PHRASE_ID)
    assert type(excinfo.value) is SynthesisError


class _HalfPitchOnSeedRenderer:
    """FakeSoulXRenderer that emits octave-low audio for one selected seed.

    ``failing_seed=None`` makes every attempt fail verification, exercising the
    bounded retry limit.
    """

    def __init__(self, failing_seed: int | None) -> None:
        self.failing_seed = failing_seed
        self.seeds: list[int] = []

    def render(self, metadata, *, prompt_id, control, seed, cfg):
        self.seeds.append(seed)
        rendered_metadata = metadata
        if self.failing_seed is None or seed == self.failing_seed:
            rendered_metadata = dict(metadata)
            rendered_metadata["f0"] = " ".join(
                f"{float(token) / 2.0:.1f}" if float(token) > 0 else "0.0"
                for token in str(metadata["f0"]).split()
            )
        return FakeSoulXRenderer().render(
            rendered_metadata, prompt_id=prompt_id, control=control, seed=seed, cfg=cfg
        )


def test_f0_verification_failure_retries_with_next_deterministic_seed() -> None:
    targets = PitchTargets(low_hz=F_LOW_HZ, high_hz=F_HIGH_HZ)
    base_seed = derive_deterministic_seed("I want water", float(BPM), targets)
    renderer = _HalfPitchOnSeedRenderer(failing_seed=base_seed)
    service = IntonedSynthesisService(
        stress_service=SyllableStressService(backend=HeuristicSyllabificationBackend()),
        renderer=renderer,
    )

    audio = service.synthesize("I want water", PHRASE_ID)

    assert renderer.seeds == [base_seed, (base_seed + 4) % (2**31)]
    assert audio.wav_bytes[:4] == b"RIFF"
    assert len(audio.plan.syllables) == 4


def test_f0_verification_retry_is_bounded_to_three_attempts() -> None:
    renderer = _HalfPitchOnSeedRenderer(failing_seed=None)
    service = IntonedSynthesisService(
        stress_service=SyllableStressService(backend=HeuristicSyllabificationBackend()),
        renderer=renderer,
    )

    with pytest.raises(SynthesisError):
        service.synthesize("I want water", PHRASE_ID)

    assert len(renderer.seeds) == 3


def test_soulx_dependency_error_is_not_retried() -> None:
    class DownRenderer:
        def __init__(self) -> None:
            self.calls = 0

        def render(self, metadata, *, prompt_id, control, seed, cfg):
            self.calls += 1
            raise SoulXDependencyError("SoulX sidecar unreachable or timed out")

    renderer = DownRenderer()
    service = IntonedSynthesisService(
        stress_service=SyllableStressService(backend=HeuristicSyllabificationBackend()),
        renderer=renderer,
    )

    with pytest.raises(SynthesisDependencyError):
        service.synthesize("Sleepy", PHRASE_ID)

    assert renderer.calls == 1


def test_metadata_jsonb_arrays_are_valid_json_and_unicode_syllables_are_preserved() -> None:
    audio = _service().synthesize("Sleepy", PHRASE_ID)
    syllables = [
        {"text": segment.text, "stress": segment.stress, "onset_ms": segment.onset_ms}
        for segment in audio.plan.syllables
    ]
    payload = {
        "syllables": syllables,
        "syllable_onsets_ms": audio.syllable_onsets_ms,
        "reference_f0_hz": audio.reference_f0_hz,
    }
    encoded = json.dumps(payload, ensure_ascii=False)
    decoded = json.loads(encoded)
    assert decoded["syllable_onsets_ms"] == audio.syllable_onsets_ms
    assert decoded["reference_f0_hz"] == audio.reference_f0_hz
    assert len(decoded["syllables"]) == len(audio.syllable_onsets_ms) == len(audio.reference_f0_hz)


def test_calibrated_targets_follow_stress_and_keep_beat_grid() -> None:
    low, high = 98.0, 98.0 * (2.0 ** (3.0 / 12.0))
    targets = PitchTargets(low_hz=low, high_hz=high)
    audio = _service().synthesize(
        "I want water", PHRASE_ID, pitch_targets=targets, calibration_id="calib-1"
    )
    n = len(audio.plan.syllables)
    assert n == 4
    assert audio.reference_f0_hz == [low, high, high, low]
    assert audio.syllable_onsets_ms == [0.0, 1090.9, 2181.8, 3272.7]
    assert audio.target_low_hz == low
    assert audio.target_high_hz == high
    assert audio.calibration_id == "calib-1"
    assert audio.duration_seconds == pytest.approx(n * BEAT_SECONDS, abs=1.0 / SR)

    verify_rendered_phrase(
        samples=np.asarray(audio.samples, dtype=np.float64),
        sample_rate=audio.sample_rate,
        syllable_count=n,
        syllable_onsets_ms=audio.syllable_onsets_ms,
        reference_f0_hz=audio.reference_f0_hz,
        pitch_targets=targets,
    )


def test_default_synthesize_has_no_calibration_metadata() -> None:
    audio = _service().synthesize("I want water", PHRASE_ID)
    assert audio.target_low_hz is None
    assert audio.target_high_hz is None
    assert audio.calibration_id is None
    assert audio.reference_f0_hz == [F_LOW_HZ, F_HIGH_HZ, F_HIGH_HZ, F_LOW_HZ]


def test_verifier_accepts_calibrated_and_rejects_unallowed_or_out_of_range() -> None:
    audio = _service().synthesize("Sleepy", PHRASE_ID)
    samples = np.asarray(audio.samples, dtype=np.float64)
    n = len(audio.plan.syllables)
    calibrated = PitchTargets(low_hz=98.0, high_hz=98.0 * 2 ** (3 / 12))

    # A target outside the supplied calibrated set is rejected.
    with pytest.raises(SynthesisError):
        verify_rendered_phrase(
            samples=samples,
            sample_rate=audio.sample_rate,
            syllable_count=n,
            syllable_onsets_ms=audio.syllable_onsets_ms,
            reference_f0_hz=[99.0] * n,
            pitch_targets=calibrated,
        )

    # An out-of-analysis-range target is rejected.
    with pytest.raises(SynthesisError):
        verify_rendered_phrase(
            samples=samples,
            sample_rate=audio.sample_rate,
            syllable_count=n,
            syllable_onsets_ms=audio.syllable_onsets_ms,
            reference_f0_hz=[600.0] * n,
            pitch_targets=calibrated,
        )
