"""Per-syllable SoulX phoneme units from ARPAbet pronunciations.

Pure module (stdlib only, no I/O, no torch, no GPU).  It turns a
:class:`~backend.app.services.create_sentence.syllable_stress.SyllablePlan`
into the ``en_``-prefixed, hyphen-joined phoneme strings SoulX-Singer expects
(see ``docs/soul-singerX.md`` sections 3.1 and 5.2):

- Per word, look up the ARPAbet sequence (``cmudict`` preferred, ``g2p_en``
  fallback for OOV), using the same variant-choice rule as the existing
  ``CmuDictSyllabificationBackend`` (prefer the pronunciation whose vowel count
  matches the letter syllable count).
- Split the sequence into syllables at vowel nuclei (``CMU_VOWELS``): leading
  consonants plus a vowel form a syllable; trailing consonants close the final
  syllable (maximal-onset split).
- Keep CMU stress digits (``0``/``1``/``2``) -- they are *pronunciation data
  only*; pitch is derived from the plan's stress flags in ``score.py``.
- Optionally isolate unvoiced/plosive onset clusters into a separate short
  pre-unit (``split_onset``), so the sustained vowel carries pitch cleanly.

Any OOV/empty word, or a phoneme-syllable count that disagrees with the plan's
syllable count for that word, raises :class:`PhonemeError`.  ``<UNK>`` or
invented phonemes are never emitted.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from ..create_sentence.syllable_stress import CMU_VOWELS, SyllablePlan

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..create_sentence.syllable_stress import SyllableSegment

# CMU stress digits are kept verbatim in output tokens.
_STRESS_DIGITS: frozenset[str] = frozenset("012")

# Unvoiced obstruents + plosives.  These are the leading onset consonants that
# ``split_onset`` may isolate into a short pre-unit (P, T, K, S, ST, SP, ...).
_ONSET_SPLIT_PHONEMES: frozenset[str] = frozenset(
    {
        # Plosives (voiced and unvoiced).
        "P",
        "B",
        "T",
        "D",
        "K",
        "G",
        # Unvoiced fricatives + unvoiced affricate.
        "F",
        "S",
        "SH",
        "TH",
        "HH",
        "CH",
    }
)

_cmu_dict: dict[str, list[list[str]]] | None = None
_cmu_loaded: bool = False

_g2p_instance: object | None = None
_g2p_missing: bool = False


class PhonemeError(RuntimeError):
    """A word could not be phonemized, or its syllable count mismatched the plan."""


# --------------------------------------------------------------------------- #
# Pronunciation backends (cmudict preferred, g2p_en fallback)
# --------------------------------------------------------------------------- #
def _load_cmudict() -> dict[str, list[list[str]]] | None:
    """Return the CMU lexicon, or ``None`` when unavailable (data/download)."""
    global _cmu_dict, _cmu_loaded
    if _cmu_loaded:
        return _cmu_dict
    _cmu_loaded = True
    try:
        import cmudict  # type: ignore[import-untyped]

        loaded = cmudict.dict()  # type: ignore[attr-defined]
        _cmu_dict = loaded if loaded else None
    except Exception:  # noqa: BLE001 - cmudict is optional; g2p_en fallback handles it
        _cmu_dict = None
    return _cmu_dict


def _get_g2p() -> object | None:
    """Return the ``g2p_en.G2p`` instance, or ``None`` when unavailable."""
    global _g2p_instance, _g2p_missing
    if _g2p_instance is not None or _g2p_missing:
        return _g2p_instance
    try:
        import g2p_en  # type: ignore[import-untyped]

        _g2p_instance = g2p_en.G2p()  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - g2p_en is optional; raise PhonemeError downstream
        _g2p_instance = None
        _g2p_missing = True
    return _g2p_instance


# --------------------------------------------------------------------------- #
# ARPAbet helpers
# --------------------------------------------------------------------------- #
def _phoneme_base(phoneme: str) -> str:
    """Strip a trailing CMU stress digit (0/1/2) from a phoneme token."""
    token = str(phoneme).strip()
    if token and token[-1] in _STRESS_DIGITS:
        return token[:-1]
    return token


def _is_vowel_token(token: str) -> bool:
    """True when ``token`` is a CMU vowel (stress digit stripped first)."""
    return _phoneme_base(token).upper() in CMU_VOWELS


def _vowel_digits(tokens: list[str] | tuple[str, ...]) -> list[int]:
    """Per-vowel lexical stress digits in spoken order."""
    digits: list[int] = []
    for raw in tokens:
        token = str(raw).strip()
        if not token or token[-1] not in _STRESS_DIGITS:
            continue
        if _phoneme_base(token).upper() not in CMU_VOWELS:
            continue
        digits.append(int(token[-1]))
    return digits


def _split_syllables(tokens: list[str]) -> list[list[str]]:
    """Split an ARPAbet sequence at vowel nuclei (maximal onset)."""
    vowel_idx = [i for i, token in enumerate(tokens) if _is_vowel_token(token)]
    if not vowel_idx:
        return [list(tokens)] if tokens else []

    syllables: list[list[str]] = []
    first_vowel = vowel_idx[0]
    syllables.append(list(tokens[: first_vowel + 1]))
    for k in range(1, len(vowel_idx)):
        previous_vowel = vowel_idx[k - 1]
        this_vowel = vowel_idx[k]
        syllables.append(list(tokens[previous_vowel + 1 : this_vowel + 1]))

    last_vowel = vowel_idx[-1]
    if last_vowel + 1 < len(tokens):
        syllables[-1].extend(tokens[last_vowel + 1 :])
    return syllables


def _letter_syllable_count(word: str) -> int:
    """Coarse grapheme syllable count from vowel groups (>= 1)."""
    groups = re.findall(r"[aeiouy]+", word.lower())
    return len(groups) or 1


def _cmu_variants(word: str) -> list[list[str]]:
    """CMU pronunciations for a lowercased word (also parenthetical variants)."""
    lexicon = _load_cmudict()
    if not lexicon:
        return []
    variants = lexicon.get(word)
    if variants:
        return [list(pronunciation) for pronunciation in variants]
    match = re.match(r"^(.+?)\(\d+\)$", word)
    if match:
        return [list(p) for p in lexicon.get(match.group(1), [])]
    return []


def _choose_pronunciation(variants: list[list[str]], target_syllables: int) -> list[str]:
    """Mirror the backend variant-choice rule (vowel-count match first)."""
    if not variants:
        return []
    for pronunciation in variants:
        if len(_vowel_digits(pronunciation)) == target_syllables:
            return list(pronunciation)
    for pronunciation in variants:
        if any(str(p).strip().endswith("1") for p in pronunciation):
            return list(pronunciation)
    return list(variants[0])


def _g2p_tokens(word: str) -> list[str] | None:
    """ARPAbet tokens for ``word`` via g2p_en, or ``None`` on failure."""
    g2p = _get_g2p()
    if g2p is None:
        return None
    try:
        return [str(token).strip() for token in g2p(word) if str(token).strip()]  # type: ignore[operator]
    except Exception:  # noqa: BLE001 - per-word G2P failure => PhonemeError downstream
        return None


# --------------------------------------------------------------------------- #
# Onset-cluster splitting
# --------------------------------------------------------------------------- #
def _split_onset_cluster(tokens: list[str]) -> tuple[list[str], list[str]]:
    """Split off a leading unvoiced/plosive onset cluster, if any.

    Returns ``(onset_tokens, rest_tokens)``.  ``onset_tokens`` is empty when the
    syllable is vowel-initial or begins with a sonorant/non-splittable consonant.
    """
    if not tokens:
        return [], []

    first_vowel = next(
        (i for i, token in enumerate(tokens) if _is_vowel_token(token)),
        len(tokens),
    )
    if first_vowel == 0:
        return [], list(tokens)

    split = 0
    while split < first_vowel and _phoneme_base(tokens[split]).upper() in _ONSET_SPLIT_PHONEMES:
        split += 1
    if split == 0:
        return [], list(tokens)
    return list(tokens[:split]), list(tokens[split:])


# --------------------------------------------------------------------------- #
# Plan alignment
# --------------------------------------------------------------------------- #
def group_plan_syllables(plan: SyllablePlan) -> list[tuple[str, list["SyllableSegment"]]]:
    """Group ``plan.syllables`` by word occurrence, in order.

    One entry per word: ``(word, [segments...])``.  Occurrence is keyed by the
    segment's ``word_index`` (set by ``SyllableStressService.plan``) so that
    repeated identical words stay in separate groups; segments built without an
    explicit index fall back to a shared ``word_index`` of ``0``.
    """
    groups: list[tuple[str, int, list["SyllableSegment"]]] = []
    for segment in plan.syllables:
        word = (segment.word or "").strip()
        word_index = int(getattr(segment, "word_index", 0))
        if groups and groups[-1][0] == word and groups[-1][1] == word_index:
            groups[-1][2].append(segment)
        else:
            groups.append((word, word_index, [segment]))
    return [(word, segments) for word, _index, segments in groups]


def syllable_phoneme_units(
    plan: SyllablePlan, *, split_onset: bool = False
) -> list[list[str]]:
    """One entry per plan syllable; each entry is the unit phoneme string(s).

    Normally one string per syllable (``"en_W-AO1"``).  With ``split_onset``, a
    syllable whose ARPAbet begins with an unvoiced/plosive onset cluster yields
    two strings: the isolated onset pre-unit (``"en_S-T"``) followed by the rest
    (``"en_AA1-P"``).

    Raises :class:`PhonemeError` if any word's phoneme syllable count differs
    from its plan syllable count.
    """
    result: list[list[str]] = []
    for word, segments in group_plan_syllables(plan):
        syllable_tokens = word_phoneme_syllables(word)
        if len(syllable_tokens) != len(segments):
            raise PhonemeError(
                f"word {word!r}: {len(syllable_tokens)} phoneme syllables "
                f"!= {len(segments)} plan syllables"
            )
        for tokens in syllable_tokens:
            if split_onset:
                onset, rest = _split_onset_cluster(tokens)
                units = []
                if onset:
                    units.append("en_" + "-".join(onset))
                units.append("en_" + "-".join(rest))
                result.append(units)
            else:
                result.append(["en_" + "-".join(tokens)])

    if len(result) != plan.syllable_count:  # pragma: no cover - guarded per word above
        raise PhonemeError(
            f"phoneme syllables {len(result)} != plan syllables {plan.syllable_count}"
        )
    return result


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def word_phoneme_syllables(word: str) -> list[list[str]]:
    """ARPAbet sequence for ``word`` split into per-syllable token lists.

    Uses ``cmudict`` (preferred) then ``g2p_en`` (fallback).  Stress digits are
    kept.  Raises :class:`PhonemeError` on an empty word or when both backends
    fail (OOV).
    """
    cleaned = word.strip()
    lowered = cleaned.lower()
    if not lowered:
        raise PhonemeError("empty word has no pronunciation")

    tokens: list[str] = []
    variants = _cmu_variants(lowered)
    if variants:
        tokens = _choose_pronunciation(variants, _letter_syllable_count(lowered))
    if not tokens:
        g2p_tokens = _g2p_tokens(lowered)
        tokens = g2p_tokens or []

    if not tokens:
        raise PhonemeError(
            f"no pronunciation for word {cleaned!r} (cmudict miss + g2p_en unavailable)"
        )

    syllables = _split_syllables(tokens)
    if not syllables or not any(syllables):
        raise PhonemeError(f"no vowel nucleus in pronunciation of word {cleaned!r}")
    return syllables


def build_syllable_phonemes(
    plan: SyllablePlan, *, split_onset: bool = False, onset_ms: float = 80.0
) -> list[str]:
    """One SoulX phoneme string per syllable: ``"en_" + "-".join(tokens)``.

    Stress digits are kept (e.g. ``"en_T-ER0"``).  ``split_onset`` additionally
    isolates unvoiced/plosive onset clusters into a separate short pre-unit
    (``onset_ms`` is the pre-unit duration hint used by the metadata builder;
    it does not change the token text).  The number of *syllable* units always
    equals ``plan.syllable_count``; with ``split_onset`` extra pre-unit strings
    may be interleaved.  Raises :class:`PhonemeError` on any mismatch (never
    emits ``<UNK>``).
    """
    units: list[str] = []
    for per_syllable in syllable_phoneme_units(plan, split_onset=split_onset):
        units.extend(per_syllable)

    if not split_onset and len(units) != plan.syllable_count:
        raise PhonemeError(
            f"phoneme units {len(units)} != plan syllables {plan.syllable_count}"
        )
    return units


__all__ = [
    "PhonemeError",
    "build_syllable_phonemes",
    "group_plan_syllables",
    "syllable_phoneme_units",
    "word_phoneme_syllables",
]
