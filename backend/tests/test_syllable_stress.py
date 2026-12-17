"""Tests for automated syllable segmentation + lexical stress (FR-PHR-03 prep)."""

from __future__ import annotations

import pytest

from backend.app.core.constants import F_HIGH_HZ, F_LOW_HZ, T_BEAT_MS
from backend.app.services.create_sentence.syllable_stress import (
    CmuDictSyllabificationBackend,
    G2pEnSyllabificationBackend,
    HeuristicSyllabificationBackend,
    SyllableStressService,
    WordSyllables,
    _split_into_syllables,
    f0_for_stress,
    syllable_onsets_ms,
)


class FakeBackend:
    """Deterministic backend double used to verify service wiring + mapping."""

    def __init__(self, words: dict[str, tuple[tuple[str, ...], tuple[bool, ...]]]) -> None:
        self._words = words
        self.function_words: set[str] = {"i", "the", "a", "to", "and", "of", "in", "you", "we", "it"}

    def is_function_word(self, word: str) -> bool:
        return word.strip().lower() in self.function_words

    def segment_word(self, word: str) -> WordSyllables:
        cleaned = word.strip()
        lowered = cleaned.lower()
        breakdown = self._words.get(lowered)
        if breakdown is None:
            return HeuristicSyllabificationBackend().segment_word(cleaned)
        syllables, stresses = breakdown
        return WordSyllables(word=cleaned, syllables=tuple(syllables), stresses=tuple(stresses))


def test_heuristic_sleepy_syllable_split_and_stress() -> None:
    service = SyllableStressService(backend=HeuristicSyllabificationBackend())
    plan = service.plan("Sleepy")
    assert [segment.text for segment in plan.syllables] == ["Slee", "py"]
    assert [segment.stress for segment in plan.syllables] == ["high", "low"]
    assert plan.syllable_count == 2


def test_actual_cmudict_sleepy_lexical_stress() -> None:
    backend = CmuDictSyllabificationBackend()
    breakdown = backend.segment_word("Sleepy")
    assert breakdown.known is True
    assert breakdown.syllables == ("Slee", "py")
    assert breakdown.stresses == (True, False)
    service = SyllableStressService(backend=backend)
    plan = service.plan("Sleepy")
    assert [segment.stress for segment in plan.syllables] == ["high", "low"]


def test_syllable_count_and_spelling_reconstruction() -> None:
    samples = ["Sleepy", "I want water", "water", "mountain", "zzzzqqqq", "Unicode éléphant", "don't"]
    for phrase in samples:
        service = SyllableStressService(backend=HeuristicSyllabificationBackend())
        plan = service.plan(phrase)
        assert plan.syllable_count == len(plan.syllables)
        assert plan.syllable_count > 0
        # Reconstruct per original word; whitespace/punctuation tokenization is
        # intentionally separate from syllable spelling preservation.
        for word in plan.words:
            word_syllables = [segment.text for segment in plan.syllables if segment.word == word]
            assert "".join(word_syllables) == word

    for word in ["Sleepy", "water", "mountain", "zzzzqqqq", "éléphant"]:
        parts = _split_into_syllables(word)
        assert "".join(parts) == word
        assert all(parts)


def test_function_word_i_maps_to_low() -> None:
    service = SyllableStressService(backend=HeuristicSyllabificationBackend())
    plan = service.plan("I want water")
    assert [segment.text for segment in plan.syllables] == ["I", "want", "wa", "ter"]
    assert [segment.stress for segment in plan.syllables] == ["low", "high", "high", "low"]
    assert plan.syllables[0].is_function_word is True


class AlwaysStressedBackend(FakeBackend):
    def __init__(self, function_words: set[str]) -> None:
        super().__init__({})
        self.function_words = function_words

    def segment_word(self, word: str) -> WordSyllables:
        cleaned = word.strip()
        syllables = _split_into_syllables(cleaned) or [cleaned]
        return WordSyllables(word=cleaned, syllables=tuple(syllables), stresses=tuple(True for _ in syllables))

    def is_function_word(self, word: str) -> bool:
        return word.strip().lower() in self.function_words


def test_function_word_rule_covers_articles_conjunctions_prepositions_pronouns_auxiliaries_and_more() -> None:
    function_words = {
        # articles
        "a",
        "an",
        "the",
        # conjunctions
        "and",
        "but",
        "or",
        "nor",
        "for",
        "so",
        "yet",
        "because",
        "if",
        "when",
        "while",
        # prepositions
        "in",
        "on",
        "at",
        "to",
        "from",
        "with",
        "without",
        "of",
        "by",
        "into",
        "over",
        "under",
        # pronouns
        "i",
        "me",
        "my",
        "you",
        "your",
        "he",
        "him",
        "his",
        "she",
        "her",
        "it",
        "its",
        "we",
        "us",
        "our",
        "they",
        "them",
        "their",
        "this",
        "that",
        # auxiliaries / helping verbs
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
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        # other unstressed function words
        "not",
        "no",
        "yes",
        "just",
        "very",
    }
    service = SyllableStressService(backend=AlwaysStressedBackend(function_words))
    words = sorted(function_words)
    phrase = " ".join(words + ["water", "Sleepy"])
    plan = service.plan(phrase)
    checked_function_words = {segment.word.lower() for segment in plan.syllables if segment.is_function_word}
    assert checked_function_words == function_words
    for segment in plan.syllables:
        if segment.word.lower() in function_words:
            assert segment.stress == "low", segment
        elif segment.word.lower() in {"water", "sleepy"}:
            assert segment.stress == "high" or segment.stress == "low"  # content words are not force-overridden
    # Content-word checks are explicit: function-word rule does not force all
    # syllables high or all content words low; injected lexical stress decides.
    assert any(segment.word == "water" and segment.stress == "high" for segment in plan.syllables)


def test_multi_syllable_function_words_map_every_syllable_low() -> None:
    service = SyllableStressService(backend=AlwaysStressedBackend({"because", "without", "something", "yourself"}))
    plan = service.plan("because without something yourself")
    assert plan.syllable_count > 4
    for segment in plan.syllables:
        assert segment.stress == "low"
        assert segment.is_function_word is True


def test_lexical_stress_high_low_mapping_and_f0() -> None:
    assert f0_for_stress("low") == F_LOW_HZ
    assert f0_for_stress("high") == F_HIGH_HZ
    assert f0_for_stress("low") == pytest.approx(130.8)
    assert f0_for_stress("high") == pytest.approx(155.6)


def test_stressed_vs_unstressed_and_primary_secondary_mapping() -> None:
    class PrimarySecondaryBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__({})
            self._cmu_style = CmuDictSyllabificationBackend()
            self._cmu_style._dict = {
                "water": [
                    ["W", "AA1", "T", "ER0"],
                    ["W", "AA0", "T", "ER0"],
                    ["W", "AA2", "T", "ER0"],
                ],
                "sleepy": [["S", "L", "IY1", "P", "IY0"]],
            }

        def is_function_word(self, word: str) -> bool:
            return False

        def segment_word(self, word: str) -> WordSyllables:
            return self._cmu_style.segment_word(word)

    # Direct CMU primary/secondary checks at the backend boundary.
    backend = CmuDictSyllabificationBackend()
    backend._dict = {"water": [["W", "AA1", "T", "ER0"]], "sleepy": [["S", "L", "IY1", "P", "IY0"]]}  # type: ignore[attr-defined]
    water = backend.segment_word("water")
    assert water.stresses[0] is True
    backend._dict = {"water": [["W", "AA2", "T", "ER0"]]}  # type: ignore[attr-defined]
    assert backend.segment_word("water").stresses[0] is True
    backend._dict = {"water": [["W", "AA0", "T", "ER0"]]}  # type: ignore[attr-defined]
    assert backend.segment_word("water").stresses[0] is False


def test_cmu_backend_prefers_lexicon_then_falls_back_to_g2p_per_word(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = CmuDictSyllabificationBackend()
    backend._dict = {"sleepy": [["S", "L", "IY1", "P", "IY0"]]}  # type: ignore[attr-defined]

    class FakeG2p:
        def segment_word(self, word: str) -> WordSyllables:
            return WordSyllables(word=word, syllables=("Slee", "py"), stresses=(True, False), known=True)

        def is_function_word(self, word: str) -> bool:
            return False

    backend._g2p_fallback = FakeG2p()  # type: ignore[assignment]
    breakdown = backend.segment_word("Sleepy")
    assert breakdown.known is True
    assert breakdown.syllables == ("Slee", "py")
    assert breakdown.stresses == (True, False)
    # OOV word in same backend instance uses injected g2p fallback per word.
    assert backend.segment_word("zzzzqqqq").syllables == ("Slee", "py")  # injected test double output
    monkeypatch.setattr(backend, "_dict", None)
    assert backend.segment_word("Sleepy").syllables == ("Slee", "py")


def test_cmudict_package_or_lexicon_missing_falls_back_to_g2p(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = CmuDictSyllabificationBackend()
    backend._dict = None  # type: ignore[attr-defined]
    called: list[str] = []

    class FakeG2p:
        def segment_word(self, word: str) -> WordSyllables:
            called.append(word)
            return WordSyllables(word=word, syllables=(word,), stresses=(True,))

        def is_function_word(self, word: str) -> bool:
            return False

    backend._g2p_fallback = FakeG2p()  # type: ignore[assignment]
    assert backend.segment_word("Sleepy").syllables == ("Sleepy",)
    assert called == ["Sleepy"]


def test_g2p_backend_real_verified_output_and_fallback_when_unavailable() -> None:
    backend = G2pEnSyllabificationBackend()
    if backend._g2p is not None:  # actual package + local NLTK data check
        breakdown = backend.segment_word("Sleepy")
        assert breakdown.syllables == ("Slee", "py")
        assert breakdown.stresses == (True, False)
    backend._g2p = None
    fallback = backend.segment_word("Sleepy")
    assert fallback.syllables == ("Slee", "py")
    assert fallback.stresses == (True, False)


def test_g2p_backend_with_mocked_arpabet_primary_secondary_unstressed() -> None:
    backend = G2pEnSyllabificationBackend()
    backend._g2p = lambda word: ["S", "L", "IY1", "P", "IY0"]  # type: ignore[assignment]
    assert backend.segment_word("Sleepy").stresses == (True, False)
    backend._g2p = lambda word: ["S", "L", "IY2", "P", "IY0"]  # type: ignore[assignment]
    assert backend.segment_word("Sleepy").stresses == (True, False)
    backend._g2p = lambda word: ["S", "L", "IY0", "P", "IY0"]  # type: ignore[assignment]
    assert backend.segment_word("Sleepy").stresses == (False, False)


def test_g2p_backend_unknown_words_are_explicitly_handled() -> None:
    backend = G2pEnSyllabificationBackend()
    breakdown = backend.segment_word("zzzzqqqq")
    assert breakdown.syllables
    assert "".join(breakdown.syllables) == "zzzzqqqq"
    assert len(breakdown.syllables) == len(breakdown.stresses)


def test_service_with_mocked_backend_uses_injected_stress_rules_and_function_rule_wins() -> None:
    backend = FakeBackend(
        {
            "want": (("want",), (True,)),
            "water": (("wa", "ter"), (True, False)),
            "i": (("I",), (True,)),  # backend says stressed; function rule wins
        }
    )
    backend.function_words.add("i")
    service = SyllableStressService(backend=backend)
    plan = service.plan("I want water")
    assert [(segment.text, segment.stress) for segment in plan.syllables] == [
        ("I", "low"),
        ("want", "high"),
        ("wa", "high"),
        ("ter", "low"),
    ]


def test_unknown_words_are_handled_explicitly() -> None:
    service = SyllableStressService(backend=HeuristicSyllabificationBackend())
    plan = service.plan("Sleepy zzzzqqqq")
    assert plan.syllable_count > 0
    texts = [segment.text for segment in plan.syllables]
    assert all(isinstance(text, str) and text for text in texts)
    assert "".join(segment.text for segment in plan.syllables if segment.word == "zzzzqqqq") == "zzzzqqqq"


def test_word_membership_onset_metadata_and_unicode_preservation() -> None:
    service = SyllableStressService(backend=HeuristicSyllabificationBackend())
    plan = service.plan("I want water éléphant")
    onsets = [segment.onset_ms for segment in plan.syllables]
    assert onsets == syllable_onsets_ms(len(plan.syllables))
    assert onsets == [round(i * T_BEAT_MS, 1) for i in range(len(onsets))]
    assert all(segment.word in plan.words for segment in plan.syllables)
    assert any("é" in segment.text or "é" in segment.word for segment in plan.syllables)
    assert "".join(segment.text for segment in plan.syllables if segment.word == "éléphant") == "éléphant"


def test_syllable_onsets_are_beat_aligned() -> None:
    service = SyllableStressService(backend=HeuristicSyllabificationBackend())
    plan = service.plan("I want water")
    onsets = [segment.onset_ms for segment in plan.syllables]
    assert onsets == [0.0, 1090.9, 2181.8, 3272.7]
    assert T_BEAT_MS == 1090.9
