"""CI-safe unit tests for the pure SoulX score-metadata builder.

These tests exercise ``soulx_singer/score.py`` (``build_soulx_metadata``,
``midi_from_hz``) and ``soulx_singer/phonemes.py`` (``build_syllable_phonemes``,
``PhonemeError``) with no GPU, no network, and no ``kokoro``/``torch`` import.
The only external data dependency is the ``cmudict`` lexicon, which is already
used by the existing syllable/stress tests.
"""

from __future__ import annotations

import math

import pytest

from backend.app.core.constants import (
    BPM,
    F_HIGH_HZ,
    F_LOW_HZ,
    T_BEAT_MS,
    beat_ms_for_bpm,
)
from backend.app.services.create_sentence.syllable_stress import (
    HeuristicSyllabificationBackend,
    SyllableStressService,
)
from backend.app.services.soulx_singer import phonemes as phonemes_module
from backend.app.services.soulx_singer.phonemes import PhonemeError, build_syllable_phonemes
from backend.app.services.soulx_singer.score import (
    SOULX_HOP_SIZE,
    SOULX_SAMPLE_RATE_HZ,
    build_soulx_metadata,
    midi_from_hz,
)
from backend.app.services.vocal_calibration.comfortable_pitch import PitchTargets

DEFAULT_TARGETS = PitchTargets(low_hz=F_LOW_HZ, high_hz=F_HIGH_HZ)


def _plan(text: str, bpm: float = float(BPM)):
    return SyllableStressService(backend=HeuristicSyllabificationBackend()).plan(
        text, bpm=float(bpm)
    )


def _beat_seconds(bpm: float) -> float:
    beat_ms = T_BEAT_MS if float(bpm) == float(BPM) else beat_ms_for_bpm(bpm)
    return beat_ms / 1000.0


def _parse(metadata: dict) -> tuple[list[float], list[int], list[int], list[float]]:
    durations = [float(token) for token in str(metadata["duration"]).split()]
    note_pitch = [int(float(token)) for token in str(metadata["note_pitch"]).split()]
    note_type = [int(float(token)) for token in str(metadata["note_type"]).split()]
    f0 = [float(token) for token in str(metadata["f0"]).split()]
    return durations, note_pitch, note_type, f0


def test_soulx_frame_rate_contract() -> None:
    assert SOULX_SAMPLE_RATE_HZ == 24_000
    assert SOULX_HOP_SIZE == 480
    assert SOULX_SAMPLE_RATE_HZ / SOULX_HOP_SIZE == pytest.approx(50.0)


def test_midi_from_hz_rounds_to_nearest_note() -> None:
    assert midi_from_hz(65.0) == 36
    assert midi_from_hz(392.4) == 67
    assert midi_from_hz(440.0) == 69
    assert midi_from_hz(F_LOW_HZ) == 48  # C3
    assert midi_from_hz(F_HIGH_HZ) == 51  # Eb3
    assert isinstance(midi_from_hz(130.8), int)


def test_metadata_shape_and_parallel_list_token_counts() -> None:
    metadata = build_soulx_metadata(_plan("I want water"), DEFAULT_TARGETS, bpm=55)
    assert metadata["language"] == "English"
    assert metadata["index"] == "mit_4syl_55bpm"
    assert metadata["time"][0] == 0
    assert float(metadata["time"][1]) == pytest.approx(4 * T_BEAT_MS, abs=1.0)

    durations, note_pitch, note_type, _ = _parse(metadata)
    phoneme_tokens = str(metadata["phoneme"]).split()
    text_tokens = str(metadata["text"]).split()

    counts = {
        "duration": len(durations),
        "phoneme": len(phoneme_tokens),
        "note_pitch": len(note_pitch),
        "note_type": len(note_type),
        "text": len(text_tokens),
    }
    assert len(set(counts.values())) == 1, counts

    # Every unit is either a <SP> silence (pitch 0, type 1) or a voiced
    # syllable (non-zero pitch, type 2).
    for pitch, ntype, phoneme in zip(note_pitch, note_type, phoneme_tokens):
        if pitch == 0:
            assert ntype == 1
            assert phoneme == "<SP>"
        else:
            assert ntype == 2
            assert phoneme.startswith("en_")


def test_durations_sum_to_n_beats_for_multiple_bpm() -> None:
    plan = _plan("I want water")
    n = plan.syllable_count
    assert n == 4
    for bpm in (45, 55, 75):
        metadata = build_soulx_metadata(plan, DEFAULT_TARGETS, bpm=float(bpm))
        durations, _, _, _ = _parse(metadata)
        assert sum(durations) == pytest.approx(n * _beat_seconds(float(bpm)), abs=1e-3)
        assert metadata["time"][0] == 0
        beat_ms = T_BEAT_MS if float(bpm) == float(BPM) else beat_ms_for_bpm(bpm)
        assert float(metadata["time"][1]) == pytest.approx(n * beat_ms, abs=1.0)


def test_no_sp_between_mid_word_syllables() -> None:
    metadata = build_soulx_metadata(_plan("I want water"), DEFAULT_TARGETS, bpm=55)
    phoneme_tokens = str(metadata["phoneme"]).split()
    note_pitch = [int(float(token)) for token in str(metadata["note_pitch"]).split()]

    # The 3rd and 4th syllable units are "wa" and "ter" (both word "water");
    # they must be adjacent with no <SP> between them for continuous legato.
    syllable_indices = [i for i, token in enumerate(phoneme_tokens) if token != "<SP>"]
    assert len(syllable_indices) == 4
    wa_index = syllable_indices[2]
    ter_index = syllable_indices[3]
    assert ter_index == wa_index + 1  # no <SP> between mid-word syllables
    assert note_pitch[wa_index] == midi_from_hz(F_HIGH_HZ)  # 51
    assert note_pitch[ter_index] == midi_from_hz(F_LOW_HZ)  # 48


def test_note_pitch_is_int_and_matches_stress_targets() -> None:
    metadata = build_soulx_metadata(_plan("I want water"), DEFAULT_TARGETS, bpm=55)
    _, note_pitch, note_type, _ = _parse(metadata)

    # Every token must be an integer-valued MIDI note (0 for <SP>).
    for token in str(metadata["note_pitch"]).split():
        assert isinstance(int(token), int)
    for token in str(metadata["note_type"]).split():
        assert isinstance(int(token), int)

    # "I want water" stress -> [low, high, high, low] -> [48, 51, 51, 48].
    voiced_pitches = [pitch for pitch, ntype in zip(note_pitch, note_type) if ntype == 2]
    assert voiced_pitches == [48, 51, 51, 48]


def test_f0_contour_length_and_s_curve_flat_core() -> None:
    plan = _plan("I want water")
    metadata = build_soulx_metadata(plan, DEFAULT_TARGETS, bpm=55)
    durations, _, _, f0 = _parse(metadata)

    # 50 fps contour: per-unit frames = round(duration * 50), concatenated.
    expected_frames = sum(max(1, round(duration * 50.0)) for duration in durations)
    assert len(f0) == pytest.approx(expected_frames, abs=4)
    assert len(f0) > plan.syllable_count * 10

    # <SP> frames are 0.0; the voiced core is flat at a melody target.  The
    # S-curve glide is confined to the 2-4 frame transitions, so the middle
    # 70-80% of each syllable stays strictly flat (>= 70% of voiced frames).
    voiced = [value for value in f0 if value > 0.0]
    assert voiced
    targets = {F_LOW_HZ, F_HIGH_HZ}
    flat = sum(1 for value in voiced if min(abs(value - target) for target in targets) < 0.01)
    assert flat / len(voiced) >= 0.70
    assert any(value == 0.0 for value in f0)  # <SP> gaps are present


def test_phoneme_syllable_count_mismatch_raises_phoneme_error(monkeypatch) -> None:
    plan = _plan("Sleepy")  # 2 syllables
    # Force a word to resolve to a different number of phoneme syllables than
    # the plan's letter syllables; the builder must refuse, never emit <UNK>.
    monkeypatch.setattr(
        phonemes_module,
        "word_phoneme_syllables",
        lambda word: [["T"], ["EH"], ["R"]],  # 3 phoneme syllables vs 2
    )
    with pytest.raises(PhonemeError):
        build_syllable_phonemes(plan)


def test_phoneme_format_en_prefix_and_stress_digits() -> None:
    result = build_syllable_phonemes(_plan("Sleepy"))
    assert len(result) == 2
    for token in result:
        assert token.startswith("en_")
    # CMU stress digits are pronunciation data and must be preserved.
    assert "IY1" in result[0]
    assert "IY0" in result[1]


def test_phoneme_water_matches_spec_format() -> None:
    # Canonical example from the SoulX spec: "en_W-AO1 en_T-ER0".
    assert build_syllable_phonemes(_plan("water")) == ["en_W-AO1", "en_T-ER0"]


def test_onset_split_pre_unit_durations() -> None:
    plan = _plan("Sleepy")
    n = plan.syllable_count
    assert n == 2
    metadata = build_soulx_metadata(plan, DEFAULT_TARGETS, bpm=55, split_onset=True)
    durations, _, _, _ = _parse(metadata)
    phoneme_tokens = str(metadata["phoneme"]).split()

    # Total duration is still exactly N beats.
    assert sum(durations) == pytest.approx(n * _beat_seconds(55), abs=1e-3)

    # Onset consonants (S in "Slee", P in "py") are isolated into short
    # pre-units of ~onset_ms (60-90 ms), ahead of their vowel nucleus.
    pre_units = [d for d in durations if 0.05 <= d <= 0.10]
    assert pre_units, durations
    for d in pre_units:
        assert 0.05 <= d <= 0.10

    # The pre-units are separate phoneme units, so there are more syllable
    # units than the plan's syllable count.
    syllable_tokens = [token for token in phoneme_tokens if token != "<SP>"]
    assert len(syllable_tokens) > n
