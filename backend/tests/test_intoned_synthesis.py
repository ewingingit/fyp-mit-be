"""Tests for the intoned synthesis pipeline (FR-PHR-03)."""

from __future__ import annotations

import io
import json
import math
import os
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
)
from backend.app.services.create_sentence import audio_utils
from backend.app.services.intoned_synthesis import intoned_synthesis
from backend.app.services.tts_base import tts_base
from backend.app.services.intoned_synthesis.intoned_synthesis import (
    IntonedSynthesisService,
    SynthesisError,
    render_retargeted_syllable,
    verify_rendered_phrase,
)
from backend.app.services.create_sentence.syllable_stress import (
    HeuristicSyllabificationBackend,
    SyllableStressService,
)
from backend.app.services.vocal_calibration.comfortable_pitch import PitchTargets

SR = AUDIO_SAMPLE_RATE_HZ
BEAT_SECONDS = T_BEAT_MS / 1000.0
PHRASE_ID = "22222222-2222-4222-8222-222222222222"


def _service(text_backend: HeuristicSyllabificationBackend | None = None) -> IntonedSynthesisService:
    return IntonedSynthesisService(
        tts=tts_base.SyntheticTts(),
        stress_service=SyllableStressService(backend=text_backend or HeuristicSyllabificationBackend()),
    )


def test_contract_constants_align_with_requirements() -> None:
    assert BPM == 55
    assert T_BEAT_MS == 1090.9
    assert intoned_synthesis.T_BEAT_SECONDS == pytest.approx(T_BEAT_MS / 1000.0)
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


def test_praat_pitch_retargeting_on_synthetic_source_for_low_and_high() -> None:
    sample_rate = SR
    duration = 0.5
    t = np.arange(int(sample_rate * duration), dtype=np.float64) / sample_rate
    # Source has unrelated 220 Hz F0; output must be flattened + retargeted.
    source = 0.3 * np.sin(2.0 * np.pi * 220.0 * t) * np.minimum(1.0, np.linspace(0, 5, t.size))
    for target in (F_LOW_HZ, F_HIGH_HZ):
        rendered = render_retargeted_syllable(source, sample_rate, target)
        import parselmouth

        sound = parselmouth.Sound(rendered, sampling_frequency=float(sample_rate), start_time=0.0)
        rendered_duration = rendered.size / sample_rate
        middle_start = rendered_duration * 0.25
        middle_end = rendered_duration * 0.75
        measured = intoned_synthesis._estimate_f0(sound, middle_start, middle_end)
        assert measured is not None
        assert abs(1200.0 * math.log2(measured / target)) <= 50.0
        assert float(np.max(np.abs(rendered))) > 0.01


def test_short_syllables_are_padded_without_placeholder_and_overlong_syllable_is_compressed() -> None:
    sample_rate = SR
    short_voiced = 0.3 * np.sin(2.0 * np.pi * F_LOW_HZ * np.arange(int(sample_rate * 0.08)) / sample_rate)
    rendered_short = render_retargeted_syllable(short_voiced, sample_rate, F_HIGH_HZ, max_duration_seconds=1.0)
    assert rendered_short.size > short_voiced.size
    assert float(np.max(np.abs(rendered_short))) > 0.01

    max_duration = BEAT_SECONDS - 0.05
    t = np.arange(int(sample_rate * 3.0), dtype=np.float64) / sample_rate
    long_syllable = 0.3 * np.sin(2.0 * np.pi * F_LOW_HZ * t)
    output = render_retargeted_syllable(long_syllable, sample_rate, F_LOW_HZ, max_duration_seconds=max_duration)
    assert output.size / sample_rate <= max_duration + 0.01
    assert float(np.max(np.abs(output))) > 0.01


def test_overlong_syllable_in_one_beat_phrase_has_no_overlap_or_truncation_error() -> None:
    from backend.app.services.create_sentence.syllable_stress import WordSyllables

    sample_rate = SR

    class OneSyllableBackend:
        def is_function_word(self, word: str) -> bool:
            return False

        def segment_word(self, word: str):
            return WordSyllables(word=word, syllables=(word,), stresses=(True,), known=False)

    class OneLongSyllableTts:
        def synthesize(self, text: str) -> tts_base.SynthesizedSpeech:
            t = np.arange(int(sample_rate * 3.0), dtype=np.float64) / sample_rate
            long_voiced = 0.3 * np.sin(2.0 * np.pi * F_LOW_HZ * t)
            return tts_base.SynthesizedSpeech(samples=long_voiced, sample_rate=sample_rate, source="synthetic-test")

    service = IntonedSynthesisService(
        tts=OneLongSyllableTts(),
        stress_service=SyllableStressService(backend=OneSyllableBackend()),
    )
    audio = service.synthesize("Sleepy", PHRASE_ID)
    assert len(audio.syllable_onsets_ms) == len(audio.reference_f0_hz) == len(audio.plan.syllables) == 1
    assert audio.duration_seconds == pytest.approx(BEAT_SECONDS, abs=1.0 / sample_rate)


def test_failed_alignment_does_not_invent_metadata() -> None:
    class NoSpeechTts:
        def synthesize(self, text: str) -> tts_base.SynthesizedSpeech:
            return tts_base.SynthesizedSpeech(samples=np.zeros(16000), sample_rate=16000)

    service = IntonedSynthesisService(
        tts=NoSpeechTts(),
        stress_service=SyllableStressService(backend=HeuristicSyllabificationBackend()),
    )
    with pytest.raises(SynthesisError):
        service.synthesize("Sleepy", PHRASE_ID)


def test_real_kokoro_intoned_rendering_when_enabled() -> None:
    """Real local Kokoro + Praat rendering; opt in with ``KOKORO_RUN_REAL=1``."""

    if os.environ.get("KOKORO_RUN_REAL", "").strip() != "1":
        pytest.skip("Set KOKORO_RUN_REAL=1 to run real local Kokoro inference")
    pytest.importorskip("kokoro")
    pytest.importorskip("parselmouth")

    service = IntonedSynthesisService(
        tts=tts_base.KokoroTts(),
        stress_service=SyllableStressService(),
    )

    audio = service.synthesize("I want water", PHRASE_ID)
    n = len(audio.plan.syllables)
    assert n == 4
    assert audio.syllable_onsets_ms == [round(i * T_BEAT_MS, 1) for i in range(n)]
    assert audio.reference_f0_hz == [F_LOW_HZ, F_HIGH_HZ, F_HIGH_HZ, F_LOW_HZ]
    assert audio.duration_seconds == pytest.approx(n * BEAT_SECONDS, abs=1.0 / SR)
    verify_rendered_phrase(
        samples=np.asarray(audio.samples, dtype=np.float64),
        sample_rate=audio.sample_rate,
        syllable_count=n,
        syllable_onsets_ms=audio.syllable_onsets_ms,
        reference_f0_hz=audio.reference_f0_hz,
    )
    assert audio.wav_bytes[:4] == b"RIFF"
    assert float(np.max(np.abs(np.asarray(audio.samples, dtype=np.float64)))) > 0.01

    sleepy = service.synthesize("Sleepy", PHRASE_ID)
    assert len(sleepy.plan.syllables) == 2
    assert sleepy.duration_seconds == pytest.approx(2 * BEAT_SECONDS, abs=1.0 / SR)
    assert sleepy.reference_f0_hz == [F_HIGH_HZ, F_LOW_HZ]


def test_kokoro_shaped_24k_source_renders_exact_n_beats() -> None:
    """Guard the 24 kHz -> 16 kHz resampling path with a Kokoro-shaped source."""

    class KokoroShapedSyntheticTts:
        def synthesize(self, text: str) -> tts_base.SynthesizedSpeech:
            base = tts_base.SyntheticTts().synthesize(text)
            resampled = audio_utils.resample_to_sample_rate(
                np.asarray(base.samples, dtype=np.float64),
                base.sample_rate,
                tts_base.KOKORO_SAMPLE_RATE_HZ,
            )
            return tts_base.SynthesizedSpeech(
                samples=resampled,
                sample_rate=tts_base.KOKORO_SAMPLE_RATE_HZ,
                source="kokoro",
            )

    service = IntonedSynthesisService(
        tts=KokoroShapedSyntheticTts(),
        stress_service=SyllableStressService(backend=HeuristicSyllabificationBackend()),
    )

    audio = service.synthesize("I want water", PHRASE_ID)
    n = len(audio.plan.syllables)
    assert n == 4
    assert audio.samples is not None
    assert audio.samples.size == round(n * BEAT_SECONDS * SR)
    assert audio.duration_seconds == pytest.approx(n * BEAT_SECONDS, abs=1.0 / SR)
    verify_rendered_phrase(
        samples=np.asarray(audio.samples, dtype=np.float64),
        sample_rate=audio.sample_rate,
        syllable_count=n,
        syllable_onsets_ms=audio.syllable_onsets_ms,
        reference_f0_hz=audio.reference_f0_hz,
    )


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
