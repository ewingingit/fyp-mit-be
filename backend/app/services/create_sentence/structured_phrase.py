"""Structured synthesis representation (FR-03).

Builds the engine-independent representation that the OpenUTAU project
generator consumes.  It reuses the existing NLP pipeline
(:class:`.syllable_stress.SyllableStressService`) for word/syllable
segmentation and lexical stress, then layers on the MIT musical pitch
assignment (baseline F0 + semitone interval), MIDI conversion, and syllable
timing.

The representation deliberately carries *no* OpenUTAU internals (no ticks, no
note positions): it is the shared contract between NLP, MIT pitch assignment,
and the project generator.

Phoneme fields are best-effort ARPAbet hints from ``g2p_en``/``cmudict`` and are
*illustrative only*.  Actual phonemization is performed by OpenUTAU's configured
phonemizer using the selected DiffSinger voicebank, whose phoneme inventory is
the source of truth (FR-04/FR-05).  Nothing here hardcodes a voicebank phoneme
mapping.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..constants import (
    BPM,
    DEFAULT_INTERVAL_SEMITONES,
    F_LOW_HZ,
    SUPPORTED_INTERVAL_SEMITONES,
    midi_note_from_f0,
)
from .syllable_stress import SyllableStressService

# ARPAbet vowel phoneme bases (stress digits stripped).  Shared with
# :mod:`.syllable_stress` and used only for best-effort syllable grouping.
_ARPABET_VOWELS: frozenset[str] = frozenset(
    {
        "AA",
        "AE",
        "AH",
        "AO",
        "AW",
        "AY",
        "EH",
        "ER",
        "EY",
        "IH",
        "IY",
        "OW",
        "OY",
        "UH",
        "UW",
    }
)


@dataclass(frozen=True)
class SyllableSynthesis:
    """One syllable plus its musical assignment for external synthesis."""

    text: str
    phonemes: tuple[str, ...]
    stressed: bool
    midi_note: int
    f0_hz: float
    duration_ms: float
    onset_ms: float


@dataclass(frozen=True)
class StructuredSynthesisPhrase:
    """Engine-independent synthesis representation for a full phrase."""

    text: str
    baseline_f0_hz: float
    interval_semitones: int
    reference_bpm: int
    voicebank_id: str
    syllables: tuple[SyllableSynthesis, ...]

    @property
    def syllable_count(self) -> int:
        return len(self.syllables)

    def to_dict(self) -> dict:
        """Return the FR-03 JSON shape (independent of any engine format)."""

        return {
            "text": self.text,
            "baseline_f0_hz": self.baseline_f0_hz,
            "interval_semitones": self.interval_semitones,
            "reference_bpm": self.reference_bpm,
            "voicebank_id": self.voicebank_id,
            "syllables": [
                {
                    "text": syllable.text,
                    "phonemes": list(syllable.phonemes),
                    "stressed": syllable.stressed,
                    "midi_note": syllable.midi_note,
                    "f0_hz": syllable.f0_hz,
                    "duration_ms": syllable.duration_ms,
                    "onset_ms": syllable.onset_ms,
                }
                for syllable in self.syllables
            ],
        }


class StructuredPhraseError(ValueError):
    """Raised when structured synthesis data cannot be built."""


def build_structured_phrase(
    text: str,
    *,
    baseline_f0_hz: float = F_LOW_HZ,
    interval_semitones: int = DEFAULT_INTERVAL_SEMITONES,
    bpm: int = BPM,
    voicebank_id: str = "",
    stress_service: SyllableStressService | None = None,
    custom_syllable_stress: list[bool] | None = None,
) -> StructuredSynthesisPhrase:
    """Build the FR-03 structured representation for ``text``.

    ``custom_syllable_stress``, when supplied, overrides automated stress with
    exactly one boolean per syllable (FR-02 manual override).  Pitches follow
    the calibrated ``baseline_f0_hz`` and the configured ``interval_semitones``.
    """

    normalized = " ".join(text.strip().split())
    if not normalized:
        raise StructuredPhraseError("Phrase text must be non-empty.")

    if interval_semitones not in SUPPORTED_INTERVAL_SEMITONES:
        raise StructuredPhraseError(
            f"Unsupported interval {interval_semitones}; expected one of "
            f"{SUPPORTED_INTERVAL_SEMITONES}."
        )
    if baseline_f0_hz <= 0.0:
        raise StructuredPhraseError("Baseline F0 must be positive.")
    if bpm <= 0:
        raise StructuredPhraseError("Reference BPM must be positive.")

    service = stress_service or SyllableStressService()
    plan = service.plan(normalized)
    if plan.syllable_count == 0:
        raise StructuredPhraseError("Phrase produced no syllables.")

    stress_flags = _resolve_stress_flags(plan.syllables, custom_syllable_stress)

    high_f0_hz = baseline_f0_hz * (2.0 ** (interval_semitones / 12.0))
    beat_ms = 60000.0 / bpm
    word_phonemes = _best_effort_phonemes(list(plan.words))

    syllables: list[SyllableSynthesis] = []
    syllable_index = 0
    for segment, stressed in zip(plan.syllables, stress_flags):
        f0_hz = high_f0_hz if stressed else baseline_f0_hz
        midi_note = midi_note_from_f0(f0_hz)
        syllables.append(
            SyllableSynthesis(
                text=segment.text,
                phonemes=word_phonemes.get(segment.text, ()),
                stressed=bool(stressed),
                midi_note=midi_note,
                f0_hz=float(f0_hz),
                duration_ms=float(round(beat_ms, 1)),
                onset_ms=float(round(syllable_index * beat_ms, 1)),
            )
        )
        syllable_index += 1

    return StructuredSynthesisPhrase(
        text=normalized,
        baseline_f0_hz=float(baseline_f0_hz),
        interval_semitones=int(interval_semitones),
        reference_bpm=int(bpm),
        voicebank_id=voicebank_id,
        syllables=tuple(syllables),
    )


def _resolve_stress_flags(segments, custom_syllable_stress: list[bool] | None) -> list[bool]:
    automated = [segment.stress == "high" for segment in segments]
    if custom_syllable_stress is None:
        return automated
    if len(custom_syllable_stress) != len(segments):
        raise StructuredPhraseError(
            "custom_syllable_stress must have exactly one entry per syllable."
        )
    return [bool(flag) for flag in custom_syllable_stress]


def _best_effort_phonemes(words: list[str]) -> dict[str, tuple[str, ...]]:
    """Map each syllable text to best-effort ARPAbet phonemes, or empty.

    Only populated when ``g2p_en`` or ``cmudict`` can resolve the containing
    word.  This is illustrative; OpenUTAU's phonemizer is authoritative.
    """

    if not words:
        return {}
    g2p = _load_g2p()
    result: dict[str, tuple[str, ...]] = {}
    for word in words:
        phonemes = _phonemes_for_word(g2p, word)
        if not phonemes:
            continue
        from .syllable_stress import _split_into_syllables

        letter_syllables = _split_into_syllables(word)
        groups = _group_phonemes_by_syllables(phonemes, len(letter_syllables))
        for syllable_text, group in zip(letter_syllables, groups):
            result[syllable_text] = tuple(group)
    return result


def _load_g2p():
    try:
        import g2p_en  # type: ignore[import-untyped]

        return g2p_en.G2p()  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - optional best-effort phoneme source
        return None


def _phonemes_for_word(g2p, word: str) -> list[str]:
    lowered = word.strip().lower()
    if not lowered:
        return []
    if g2p is not None:
        try:
            return [str(token) for token in g2p(lowered)]  # type: ignore[operator]
        except Exception:  # noqa: BLE001 - best-effort
            pass
    return _cmu_phonemes(lowered)


def _cmu_phonemes(word: str) -> list[str]:
    try:
        import cmudict  # type: ignore[import-untyped]

        lexicon = cmudict.dict()  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - optional best-effort phoneme source
        return []
    variants = lexicon.get(word)
    if not variants:
        return []
    return [str(token) for token in variants[0]]


def _group_phonemes_by_syllables(phonemes: list[str], syllable_count: int) -> list[list[str]]:
    """Split an ARPAbet sequence into ``syllable_count`` vowel-anchored groups."""

    if syllable_count <= 0:
        return []
    clean = [_strip_stress(phoneme) for phoneme in phonemes if _strip_stress(phoneme)]
    if not clean:
        return [[] for _ in range(syllable_count)]
    if syllable_count == 1:
        return [clean]

    vowel_indices = [index for index, phoneme in enumerate(clean) if phoneme in _ARPABET_VOWELS]
    if len(vowel_indices) != syllable_count:
        # Cannot align reliably; return evenly split groups as a conservative
        # hint rather than inventing exact boundaries.
        return _even_split(clean, syllable_count)

    groups: list[list[str]] = []
    previous = 0
    for index, vowel_position in enumerate(vowel_indices):
        # A syllable runs from the previous boundary through its vowel; the
        # following consonants attach to the next syllable's vowel.
        end = vowel_position + 1
        if index == len(vowel_indices) - 1:
            end = len(clean)
        groups.append(clean[previous:end])
        previous = end
    return groups


def _even_split(items: list[str], count: int) -> list[list[str]]:
    if count <= 1:
        return [items]
    size = len(items)
    boundaries = [0]
    for index in range(1, count):
        boundaries.append(round(index * size / count))
    boundaries.append(size)
    groups = [items[boundaries[i] : boundaries[i + 1]] for i in range(count)]
    return [group for group in groups]


def _strip_stress(phoneme: str) -> str:
    token = phoneme.strip()
    if token and token[-1] in "012":
        return token[:-1]
    return token
