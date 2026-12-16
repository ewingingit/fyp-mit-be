"""Tests for the structured synthesis representation (FR-03)."""

from __future__ import annotations

import pytest

from backend.app.constants import (
    F_LOW_HZ,
    T_BEAT_MS,
    f0_from_semitones_above,
)
from backend.app.services.structured_phrase import (
    StructuredPhraseError,
    build_structured_phrase,
)


def test_i_want_water_defaults() -> None:
    phrase = build_structured_phrase("I want water")
    assert phrase.syllable_count == 4
    assert [s.text for s in phrase.syllables] == ["I", "want", "wa", "ter"]
    assert [s.stressed for s in phrase.syllables] == [False, True, True, False]
    assert [s.midi_note for s in phrase.syllables] == [48, 51, 51, 48]
    assert phrase.syllables[0].f0_hz == F_LOW_HZ
    assert phrase.syllables[1].f0_hz == pytest.approx(f0_from_semitones_above(F_LOW_HZ, 3))
    assert [s.onset_ms for s in phrase.syllables] == [0.0, 1090.9, 2181.8, 3272.7]
    assert phrase.syllables[0].duration_ms == pytest.approx(T_BEAT_MS)


def test_interval_five_raises_high_f0() -> None:
    phrase = build_structured_phrase("I want water", interval_semitones=5)
    high = [s for s in phrase.syllables if s.stressed][0]
    assert high.f0_hz == pytest.approx(f0_from_semitones_above(F_LOW_HZ, 5))


def test_custom_syllable_stress_overrides() -> None:
    phrase = build_structured_phrase(
        "I want water",
        custom_syllable_stress=[True, False, False, True],
    )
    assert [s.stressed for s in phrase.syllables] == [True, False, False, True]


def test_invalid_interval_raises() -> None:
    with pytest.raises(StructuredPhraseError):
        build_structured_phrase("I want water", interval_semitones=4)
