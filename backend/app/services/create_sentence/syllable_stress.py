"""Syllable segmentation and lexical-stress assignment for MIT phrases.

Implements preparation steps required by FR-PHR-03 before intoned synthesis:

1. Split normalized phrase text into words and then syllables.
2. Assign lexical stress (primary / secondary / unstressed) from a
   pronunciation backend (``cmudict`` preferred, ``g2p_en`` fallback) and map it
   to the relative ``high`` / ``low`` melody values (``F_HIGH_HZ`` / ``F_LOW_HZ``).
3. Apply the MIT function-word rule: unstressed function words map to ``low``.
4. Preserve syllable text, word membership, and onset metadata.

No SLP syllable/stress override is applied here; stress comes only from the
automated lexical pipeline or the deterministic fallback.  Syllable spelling is
never discarded: concatenating the per-word syllable strings reconstructs the
original word, and Unicode letters are preserved.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from ...core.constants import BPM, F_HIGH_HZ, F_LOW_HZ, T_BEAT_MS, beat_ms_for_bpm

SyllableStress = Literal["low", "high"]

# Unicode-aware word tokens.  Intra-word apostrophes/hyphens keep contractions
# and hyphenated words together; leading/trailing punctuation is not a syllable.
_WORD_RE: re.Pattern[str] = re.compile(
    r"[^\W\d_]+(?:[-'’][^\W\d_]+)*",
    re.IGNORECASE | re.UNICODE,
)
_VOWEL_CHARS: frozenset[str] = frozenset("aeiouyAEIOUY")
_STRESS_DIGITS: frozenset[str] = frozenset("012")

# CMU / ARPAbet vowel phoneme bases.  English vowels carry lexical stress
# digits: 0 = unstressed, 1 = primary stress, 2 = secondary stress.
CMU_VOWELS: frozenset[str] = frozenset(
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

PRIMARY_STRESS = 1
SECONDARY_STRESS = 2
UNSTRESSED = 0


@dataclass(frozen=True)
class SyllableSegment:
    """One syllable of a phrase with its automated relative stress."""

    text: str
    stress: SyllableStress
    onset_ms: float = 0.0
    word: str = ""
    is_function_word: bool = False
    word_index: int = 0  # occurrence index within the phrase (0-based)


@dataclass(frozen=True)
class WordSyllables:
    """Syllable breakdown of a single word plus its stress flags."""

    word: str
    syllables: tuple[str, ...]
    stresses: tuple[bool, ...]
    known: bool = True


@dataclass(frozen=True)
class SyllablePlan:
    """Full automated syllable plan for a normalized phrase."""

    text: str
    words: tuple[str, ...]
    syllables: tuple[SyllableSegment, ...]
    bpm: float = float(BPM)

    @property
    def syllable_count(self) -> int:
        return len(self.syllables)


@runtime_checkable
class SyllabificationBackend(Protocol):
    """Minimal backend contract used by the syllable/stress service."""

    def segment_word(self, word: str) -> WordSyllables: ...

    def is_function_word(self, word: str) -> bool: ...


def f0_for_stress(
    stress: SyllableStress,
    *,
    low_hz: float = F_LOW_HZ,
    high_hz: float = F_HIGH_HZ,
) -> float:
    """Map relative stress to a melody F0 value.

    Defaults to the prototype ``F_HIGH_HZ``/``F_LOW_HZ``; calibrated callers
    supply their own ``low_hz``/``high_hz`` targets.
    """

    return high_hz if stress == "high" else low_hz


def syllable_onsets_ms(syllable_count: int, bpm: float = BPM) -> list[float]:
    """One syllable per beat: onset[i] = i * (60000 / bpm) ms, rounded to 0.1."""

    # Preserve the exact reported contract at the default 55 BPM
    # (T_BEAT_MS=1090.9); other tempos use exact 60000/bpm.
    beat_ms = T_BEAT_MS if float(bpm) == float(BPM) else beat_ms_for_bpm(bpm)
    return [round(i * beat_ms, 1) for i in range(syllable_count)]


class HeuristicSyllabificationBackend:
    """Deterministic fallback backend (no external NLP package required)."""

    def is_function_word(self, word: str) -> bool:
        return _is_function_word(word)

    def segment_word(self, word: str) -> WordSyllables:
        cleaned = word.strip()
        lowered = cleaned.lower()
        if not lowered:
            return WordSyllables(word=cleaned, syllables=(), stresses=(), known=False)

        syllables = _split_into_syllables(cleaned)
        if not syllables:
            return WordSyllables(word=cleaned, syllables=(), stresses=(), known=False)
        return WordSyllables(
            word=cleaned,
            syllables=tuple(syllables),
            stresses=_content_stresses(tuple(syllables)),
            known=False,
        )


class CmuDictSyllabificationBackend:
    """CMU Dictionary backend; falls back to ``g2p_en`` per word.

    Known words read per-phoneme lexical stress digits from CMU pronunciations.
    Primary-stressed *and* secondary-stressed syllables map to ``high``;
    unstressed syllables map to ``low``.  Function-word forcing is applied by
    :class:`SyllableStressService`, independently of backend output.
    """

    def __init__(self) -> None:
        self._dict: dict[str, list[list[str]]] | None = None
        self._heuristic = HeuristicSyllabificationBackend()
        self._g2p_fallback: G2pEnSyllabificationBackend | None = None
        try:
            import cmudict  # type: ignore[import-untyped]

            loaded = cmudict.dict()  # type: ignore[attr-defined]
            self._dict = loaded if loaded else None
        except Exception:  # noqa: BLE001 - cmudict is optional; G2P fallback handles it
            self._dict = None

    def is_function_word(self, word: str) -> bool:
        return _is_function_word(word)

    def _g2p(self) -> G2pEnSyllabificationBackend:
        if self._g2p_fallback is None:
            self._g2p_fallback = G2pEnSyllabificationBackend()
        return self._g2p_fallback

    def segment_word(self, word: str) -> WordSyllables:
        cleaned = word.strip()
        lowered = cleaned.lower()
        if not lowered:
            return WordSyllables(word=cleaned, syllables=(), stresses=(), known=False)

        if self._dict is None:
            return self._g2p().segment_word(cleaned)

        variants = _cmu_variants(self._dict, lowered)
        if not variants:
            return self._g2p().segment_word(cleaned)

        letter_syllables = _split_into_syllables(cleaned)
        pronunciation = _choose_pronunciation(variants, len(letter_syllables))
        vowel_stress = _vowel_stress_digits(pronunciation)
        syllable_count = len(vowel_stress) or len(letter_syllables) or 1
        syllables = _split_word_into_n_syllables(cleaned, syllable_count)
        if not syllables:
            return WordSyllables(word=cleaned, syllables=(), stresses=(), known=False)
        stresses = _stresses_from_vowel_digits(vowel_stress, len(syllables))
        return WordSyllables(
            word=cleaned,
            syllables=tuple(syllables),
            stresses=stresses,
            known=True,
        )


class G2pEnSyllabificationBackend:
    """``g2p_en`` backend; falls back to the heuristic backend per word."""

    def __init__(self) -> None:
        self._g2p = None
        self._heuristic = HeuristicSyllabificationBackend()
        try:
            import g2p_en  # type: ignore[import-untyped]

            self._g2p = g2p_en.G2p()  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - G2P is optional; heuristic fallback handles it
            self._g2p = None

    def is_function_word(self, word: str) -> bool:
        return _is_function_word(word)

    def segment_word(self, word: str) -> WordSyllables:
        cleaned = word.strip()
        lowered = cleaned.lower()
        if not lowered:
            return WordSyllables(word=cleaned, syllables=(), stresses=(), known=False)

        if self._g2p is None:
            return self._heuristic.segment_word(cleaned)

        try:
            phoneme_sequence = [str(token) for token in self._g2p(cleaned)]  # type: ignore[operator]
        except Exception:  # noqa: BLE001 - per-word G2P failures use heuristic fallback
            return self._heuristic.segment_word(cleaned)

        vowel_stress = _vowel_stress_digits(phoneme_sequence)
        letter_syllables = _split_into_syllables(cleaned)
        if not vowel_stress:
            return self._heuristic.segment_word(cleaned)
        syllable_count = len(vowel_stress) or len(letter_syllables) or 1
        syllables = _split_word_into_n_syllables(cleaned, syllable_count)
        if not syllables:
            return WordSyllables(word=cleaned, syllables=(), stresses=(), known=False)
        return WordSyllables(
            word=cleaned,
            syllables=tuple(syllables),
            stresses=_stresses_from_vowel_digits(vowel_stress, len(syllables)),
            known=True,
        )


class SyllableStressService:
    """Build a :class:`SyllablePlan` (words, syllables, stress, F0) for text."""

    def __init__(self, backend: SyllabificationBackend | None = None) -> None:
        self._backend = backend if backend is not None else default_syllabification_backend()

    @property
    def backend(self) -> SyllabificationBackend:
        return self._backend

    def plan(self, text: str, bpm: float = BPM) -> SyllablePlan:
        beat_ms_for_bpm(bpm)  # validate early; onsets derive from it below
        words = _tokenize_words(text)
        segments: list[SyllableSegment] = []
        for word_index, word in enumerate(words):
            breakdown = self._backend.segment_word(word)
            is_function = _word_is_function_word(word, self._backend)
            for syllable_text, stressed in zip(breakdown.syllables, breakdown.stresses):
                if not syllable_text:
                    continue
                # Function-word rule wins over any lexical primary/secondary
                # stress reported by CMU/g2p.  No SLP/manual override exists.
                syllable_stress: SyllableStress = "high" if stressed else "low"
                if is_function:
                    syllable_stress = "low"
                segments.append(
                    SyllableSegment(
                        text=syllable_text,
                        stress=syllable_stress,
                        onset_ms=0.0,
                        word=word,
                        is_function_word=is_function,
                        word_index=word_index,
                    )
                )
        onsets = syllable_onsets_ms(len(segments), bpm=bpm)
        segments = [
            SyllableSegment(
                text=segment.text,
                stress=segment.stress,
                onset_ms=onset,
                word=segment.word,
                is_function_word=segment.is_function_word,
                word_index=segment.word_index,
            )
            for segment, onset in zip(segments, onsets)
        ]
        return SyllablePlan(
            text=text, words=tuple(words), syllables=tuple(segments), bpm=float(bpm)
        )


def default_syllabification_backend() -> SyllabificationBackend:
    """Prefer ``cmudict``; per-word G2P/heuristic fallback is inside backend."""

    try:
        return CmuDictSyllabificationBackend()
    except Exception:  # noqa: BLE001 - optional backend; try G2P next
        return G2pEnSyllabificationBackend()


def _word_is_function_word(word: str, backend: SyllabificationBackend) -> bool:
    if _is_function_word(word):
        return True
    try:
        return bool(backend.is_function_word(word.strip().lower()))
    except Exception:  # noqa: BLE001 - function-word checks must not sink synthesis
        return False


def _is_function_word(word: str) -> bool:
    normalized = word.strip().lower().replace("’", "'")
    if normalized in FUNCTION_WORDS:
        return True
    # Contractions whose base/clitic are unstressed function words.
    if "'" in normalized:
        base = normalized.split("'", 1)[0]
        if base in FUNCTION_WORDS:
            return True
        if normalized in CONTRACTION_FUNCTION_WORDS:
            return True
    return False


def _cmu_variants(lexicon: dict[str, list[list[str]]], lowered: str) -> list[list[str]]:
    variants = lexicon.get(lowered)
    if variants:
        return [list(pronunciation) for pronunciation in variants]
    # CMU also indexes some entries with parenthetical variant suffixes.
    match = re.match(r"^(.+?)\(\d+\)$", lowered)
    if match:
        return [list(pronunciation) for pronunciation in lexicon.get(match.group(1), [])]
    return []


def _choose_pronunciation(variants: list[list[str]], preferred_count: int) -> list[str]:
    if not variants:
        return []
    for pronunciation in variants:
        if len(_vowel_stress_digits(pronunciation)) == preferred_count:
            return pronunciation
    for pronunciation in variants:
        if any(_vowel_stress_digits([phoneme]) == [1] for phoneme in pronunciation):
            return pronunciation
    return variants[0]


def _phoneme_base(phoneme: str) -> str:
    token = phoneme.strip()
    if token and token[-1] in _STRESS_DIGITS:
        return token[:-1]
    return token


def _vowel_stress_digits(phonemes: list[str] | tuple[str, ...]) -> list[int]:
    """Return per-vowel lexical stress digits (0/1/2) in spoken order."""

    stress_digits: list[int] = []
    for raw_phoneme in phonemes:
        phoneme = str(raw_phoneme).strip()
        if not phoneme:
            continue
        has_stress_digit = phoneme[-1] in _STRESS_DIGITS
        if not has_stress_digit:
            continue
        if _phoneme_base(phoneme).upper() not in CMU_VOWELS:
            continue
        stress_digits.append(int(phoneme[-1]))
    return stress_digits


def _stresses_from_vowel_digits(vowel_stress: list[int], syllable_count: int) -> tuple[bool, ...]:
    """Map primary/secondary lexical stress -> high; unstressed -> low."""

    if syllable_count <= 0:
        return ()
    if not vowel_stress:
        return _content_stresses(tuple([""] * syllable_count))
    flags = [digit in (PRIMARY_STRESS, SECONDARY_STRESS) for digit in vowel_stress]
    if len(flags) == syllable_count:
        return tuple(flags)
    return _align_stress_flags(flags, syllable_count)


def _align_stress_flags(flags: list[bool], syllable_count: int) -> tuple[bool, ...]:
    """Conservatively align phonetic stress count to letter syllable count.

    Exact alignment requires phonetic-to-spelling syllable boundary recovery.
    When counts differ, preserve syllable count + reconstruction and distribute
    known stress flags in spoken order; unknown extra syllables default low.
    If no source flags are known, use conservative content-word placement.
    """

    if syllable_count <= 0:
        return ()
    if not flags:
        return _content_stresses(tuple([""] * syllable_count))
    if len(flags) == syllable_count:
        return tuple(flags)
    if len(flags) == 1:
        out = [False] * syllable_count
        if flags[0]:
            out[0] = True
        return tuple(out)
    if len(flags) < syllable_count:
        # Keep known flags in order; pad only additional syllables as unstressed.
        return tuple(flags + [False] * (syllable_count - len(flags)))
    # More phonetic stress values than emitted letter syllables: preserve any
    # known high-stress evidence while keeping output count stable.
    if not any(flags):
        return tuple([False] * syllable_count)
    out = [False] * syllable_count
    source_index = 0
    for index in range(syllable_count):
        source_index = round(index * (len(flags) - 1) / max(1, syllable_count - 1))
        out[index] = bool(flags[source_index])
    if any(flags) and not any(out):
        out[0] = True
    return tuple(out)


# Backwards-compatible helper name retained for callers of the scaffold.
def _stresses_from_cmu_pronunciation(
    phonemes: tuple[str, ...] | list[str],
    syllable_count: int | None = None,
) -> tuple[bool, ...]:
    vowel_stress = _vowel_stress_digits(phonemes)
    count = syllable_count if syllable_count is not None else len(vowel_stress)
    return _stresses_from_vowel_digits(vowel_stress, count)


def _stresses_from_g2p_phonemes(phonemes: list[str], syllable_count: int) -> tuple[bool, ...]:
    """Derive per-syllable stress flags from a g2p ARPAbet phoneme sequence."""

    return _stresses_from_vowel_digits(_vowel_stress_digits(phonemes), syllable_count)


def _is_vowel_letter(char: str) -> bool:
    if not char:
        return False
    base = unicodedata.normalize("NFD", char.lower())[0]
    return base in _VOWEL_CHARS or base in "aeiouy"


def _split_into_syllables(word: str) -> list[str]:
    """Split a word into reconstruction-preserving syllable strings.

    Syllables are aligned to orthographic vowel groups.  This deterministic
    prototype splitter never drops letters or invents characters; exact
    phonetic-to-spelling boundary recovery is intentionally not claimed.
    Content stress itself comes from CMU/g2p lexical phonemes when available.
    """

    lowered = word.lower()
    if not lowered:
        return []

    vowel_positions = [index for index, char in enumerate(lowered) if _is_vowel_letter(char)]
    if not vowel_positions:
        return [word] if word else []

    boundaries = [end for _, end in _vowel_groups(lowered)]
    split_points = boundaries[:-1]
    all_boundaries = split_points + [len(word)]
    syllables: list[str] = []
    previous = 0
    for boundary in all_boundaries:
        part = word[previous:boundary]
        if part:
            syllables.append(part)
        previous = boundary
    if previous < len(word):
        syllables.append(word[previous:])
    return [part for part in syllables if part] or ([word] if word else [])


def _vowel_groups(lowered: str) -> list[tuple[int, int]]:
    groups: list[tuple[int, int]] = []
    index = 0
    while index < len(lowered):
        if _is_vowel_letter(lowered[index]):
            start = index
            while index < len(lowered) and _is_vowel_letter(lowered[index]):
                index += 1
            groups.append((start, index))
        else:
            index += 1
    return groups


def _split_word_into_n_syllables(word: str, syllable_count: int) -> list[str]:
    """Return ``syllable_count`` non-empty reconstruction-preserving chunks."""

    if not word:
        return []
    n = max(1, int(syllable_count))
    if n == 1:
        return [word]

    existing = _split_into_syllables(word)
    if len(existing) == n:
        return existing

    # Reconstruction-preserving fallback when orthographic vowel-group counts
    # differ from phonetic syllable counts (silent letters, spellings, etc.).
    # We do not claim perfect letter-to-phoneme alignment for those cases.
    if n >= len(word):
        return list(word)

    boundaries = [0]
    for index in range(1, n):
        proposed = round(index * len(word) / n)
        remaining_chunks = n - index
        minimum = boundaries[-1] + 1
        maximum = len(word) - remaining_chunks
        boundary = max(minimum, min(maximum, proposed))
        boundaries.append(boundary)
    boundaries.append(len(word))
    chunks = [word[boundaries[index] : boundaries[index + 1]] for index in range(n)]
    return [chunk for chunk in chunks if chunk] or [word]


def _content_stresses(syllables: tuple[str, ...]) -> tuple[bool, ...]:
    """Conservative content-word stress placement when lexical data is absent."""

    count = len(syllables)
    if count == 0:
        return ()
    if count == 1:
        return (True,)
    flags = [False] * count
    flags[count - 2] = True  # conservative fallback; no claim of lexical accuracy
    return tuple(bool(flag) for flag in flags)


def _tokenize_words(text: str) -> tuple[str, ...]:
    return tuple(token for token in _WORD_RE.findall(text) if token)


FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        # Pronouns / determiners / demonstratives / possessives
        "i",
        "me",
        "my",
        "mine",
        "myself",
        "we",
        "us",
        "our",
        "ours",
        "ourselves",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
        "he",
        "him",
        "his",
        "himself",
        "she",
        "her",
        "hers",
        "herself",
        "it",
        "its",
        "itself",
        "they",
        "them",
        "their",
        "theirs",
        "themselves",
        "this",
        "that",
        "these",
        "those",
        "who",
        "whom",
        "whose",
        "which",
        "what",
        "whatever",
        "whoever",
        "whomever",
        "someone",
        "somebody",
        "something",
        "anyone",
        "anybody",
        "anything",
        "everyone",
        "everybody",
        "everything",
        "nobody",
        "nothing",
        "none",
        "some",
        "any",
        "all",
        "both",
        "each",
        "either",
        "neither",
        "few",
        "many",
        "much",
        "more",
        "most",
        "other",
        "another",
        "same",
        "such",
        # Articles
        "a",
        "an",
        "the",
        # Conjunctions / coordinators / subordinators
        "and",
        "but",
        "or",
        "nor",
        "for",
        "so",
        "yet",
        "while",
        "whereas",
        "although",
        "though",
        "because",
        "since",
        "if",
        "unless",
        "when",
        "whenever",
        "where",
        "wherever",
        "then",
        "than",
        "whether",
        "as",
        # Prepositions / particles
        "in",
        "on",
        "at",
        "to",
        "from",
        "with",
        "without",
        "by",
        "of",
        "about",
        "above",
        "across",
        "after",
        "against",
        "along",
        "among",
        "around",
        "before",
        "behind",
        "below",
        "beneath",
        "beside",
        "between",
        "beyond",
        "during",
        "except",
        "inside",
        "into",
        "near",
        "off",
        "onto",
        "out",
        "outside",
        "over",
        "past",
        "per",
        "through",
        "throughout",
        "toward",
        "towards",
        "under",
        "underneath",
        "until",
        "up",
        "upon",
        "via",
        "within",
        # Auxiliaries / modals / helping verbs
        "am",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "having",
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "ought",
        "need",
        "dare",
        "used",
        # Negation / discourse particles commonly unstressed in prototype
        "not",
        "no",
        "yes",
        "maybe",
        "perhaps",
        "really",
        "very",
        "just",
        "even",
        "still",
        "only",
        "also",
        "too",
    }
)

CONTRACTION_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "i'm",
        "i've",
        "i'll",
        "i'd",
        "we're",
        "we've",
        "we'll",
        "we'd",
        "you're",
        "you've",
        "you'll",
        "you'd",
        "they're",
        "they've",
        "they'll",
        "they'd",
        "he's",
        "she's",
        "it's",
        "that's",
        "there's",
        "here's",
        "who's",
        "what's",
        "let's",
        "don't",
        "doesn't",
        "didn't",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "won't",
        "wouldn't",
        "can't",
        "couldn't",
        "shouldn't",
        "mustn't",
        "haven't",
        "hasn't",
        "hadn't",
    }
)
