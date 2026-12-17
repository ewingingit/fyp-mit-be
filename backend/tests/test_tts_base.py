"""Unit tests for the local Kokoro base TTS adapter (FR-PHR-03).

Every test injects a fake pipeline, so the real ``kokoro`` package is never
imported and no model weights are loaded or downloaded.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pytest

from backend.app.services.tts_base.tts_base import (
    KOKORO_SAMPLE_RATE_HZ,
    KokoroTts,
    SynthesizedSpeech,
    TtsSynthesisError,
    TtsUnavailableError,
    get_base_tts,
)

KOKORO_ENV_VARS = (
    "KOKORO_VOICE",
    "KOKORO_VOICE_PATH",
    "KOKORO_REPO_ID",
    "KOKORO_LANG_CODE",
    "KOKORO_DEVICE",
    "KOKORO_SPEED",
)


@pytest.fixture(autouse=True)
def _clear_kokoro_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in KOKORO_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _tone(sample_count: int, *, amplitude: float = 0.2) -> np.ndarray:
    """Deterministic non-silent 24 kHz tone used as fake Kokoro audio."""

    times = np.arange(sample_count, dtype=np.float64) / KOKORO_SAMPLE_RATE_HZ
    return amplitude * np.sin(2.0 * np.pi * 130.8 * times)


class FakeToken:
    """Stand-in for ``kokoro``'s per-token timestamp object."""

    def __init__(
        self,
        phonemes: str,
        *,
        whitespace: bool = False,
        start_ts: float | None = None,
        end_ts: float | None = None,
    ) -> None:
        self.phonemes = phonemes
        self.whitespace = whitespace
        self.start_ts = start_ts
        self.end_ts = end_ts


class FakeKokoroResult:
    """Stand-in for ``KPipeline.Result`` yielded by the pipeline."""

    def __init__(
        self,
        audio: Any,
        *,
        phonemes: str = "",
        tokens: tuple[FakeToken, ...] = (),
        pred_dur: Any = None,
    ) -> None:
        self.audio = audio
        self.phonemes = phonemes
        self.tokens = tokens
        self.pred_dur = pred_dur


class FakePipeline:
    """Records call arguments and returns the configured fake results."""

    def __init__(self, results: list[FakeKokoroResult]) -> None:
        self._results = results
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
        split_pattern: Any = None,
    ) -> Any:
        self.calls.append(
            {
                "text": text,
                "voice": voice,
                "speed": speed,
                "split_pattern": split_pattern,
            }
        )
        return iter(self._results)


def test_default_call_contract_and_synthesized_speech_metadata() -> None:
    pipeline = FakePipeline([FakeKokoroResult(_tone(1_200), phonemes="hˈɛloʊ")])

    speech = KokoroTts(pipeline=pipeline).synthesize("Hello")

    assert pipeline.calls == [
        {"text": "Hello", "voice": "af_heart", "speed": 1.0, "split_pattern": None}
    ]
    assert isinstance(speech, SynthesizedSpeech)
    assert speech.samples.dtype == np.float64
    assert speech.sample_rate == KOKORO_SAMPLE_RATE_HZ == 24_000
    assert speech.source == "kokoro"


def test_multi_chunk_results_concatenate_in_order_with_alignment_offsets() -> None:
    first_count = 12_000
    second_count = 6_000
    first_audio = _tone(first_count, amplitude=0.2)
    second_audio = _tone(second_count, amplitude=0.4)
    pipeline = FakePipeline(
        [
            FakeKokoroResult(
                first_audio,
                phonemes="a",
                tokens=(FakeToken("a", start_ts=0.0, end_ts=0.4),),
                pred_dur=[0.0, 1.0, 0.0],
            ),
            FakeKokoroResult(
                second_audio,
                phonemes="b",
                tokens=(FakeToken("b", start_ts=0.0, end_ts=0.2),),
                pred_dur=[0.0, 1.0, 0.0],
            ),
        ]
    )

    speech = KokoroTts(pipeline=pipeline).synthesize("ab")

    np.testing.assert_allclose(speech.samples, np.concatenate([first_audio, second_audio]))
    assert speech.phonemes == ("a", "b")
    assert speech.phoneme_alignments is not None
    assert len(speech.phoneme_alignments) == 2
    second_alignment = speech.phoneme_alignments[1]
    assert int(second_alignment["start_sample"]) >= first_count
    assert int(second_alignment["end_sample"]) <= speech.samples.size


def test_alignment_shape_is_monotonic_and_inside_the_rendered_chunk() -> None:
    pipeline = FakePipeline(
        [
            FakeKokoroResult(
                _tone(24_000),
                phonemes="abcd",
                tokens=(
                    FakeToken("ab", whitespace=True, start_ts=0.05, end_ts=0.5),
                    FakeToken("cd", whitespace=False, start_ts=0.5, end_ts=0.9),
                ),
                # BOS, "ab" frames, whitespace extra entry, "cd" frames, EOS.
                pred_dur=[10.0, 2.0, 2.0, 5.0, 2.0, 2.0, 10.0],
            )
        ]
    )

    speech = KokoroTts(pipeline=pipeline).synthesize("ab cd")

    alignments = speech.phoneme_alignments
    assert alignments is not None
    assert [str(item["phoneme"]) for item in alignments] == ["a", "b", "c", "d"]
    assert all(int(item["num_samples"]) > 0 for item in alignments)

    previous_end = 0
    for item in alignments:
        start_sample = int(item["start_sample"])
        end_sample = int(item["end_sample"])
        assert start_sample >= previous_end
        assert end_sample > start_sample
        assert end_sample <= speech.samples.size
        assert end_sample - start_sample == int(item["num_samples"])
        previous_end = end_sample


def test_missing_token_timestamps_leave_alignments_unset_for_energy_fallback() -> None:
    pipeline = FakePipeline(
        [
            FakeKokoroResult(
                _tone(6_000),
                phonemes="a",
                tokens=(FakeToken("a", start_ts=None, end_ts=None),),
                pred_dur=[0.0, 1.0, 0.0],
            )
        ]
    )

    speech = KokoroTts(pipeline=pipeline).synthesize("a")

    assert speech.phoneme_alignments is None


@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
def test_empty_text_raises_synthesis_error(text: str) -> None:
    pipeline = FakePipeline([FakeKokoroResult(_tone(1_200))])

    with pytest.raises(TtsSynthesisError):
        KokoroTts(pipeline=pipeline).synthesize(text)

    assert pipeline.calls == []


def test_pipeline_without_results_raises_synthesis_error() -> None:
    pipeline = FakePipeline([])

    with pytest.raises(TtsSynthesisError):
        KokoroTts(pipeline=pipeline).synthesize("Sleepy")


def test_empty_audio_chunk_raises_synthesis_error() -> None:
    pipeline = FakePipeline([FakeKokoroResult(np.zeros(0, dtype=np.float64))])

    with pytest.raises(TtsSynthesisError):
        KokoroTts(pipeline=pipeline).synthesize("Sleepy")


@pytest.mark.parametrize("audio", [np.array([0.1, np.nan, 0.2]), np.array([np.inf, 0.1])])
def test_non_finite_audio_raises_synthesis_error(audio: np.ndarray) -> None:
    pipeline = FakePipeline([FakeKokoroResult(audio)])

    with pytest.raises(TtsSynthesisError):
        KokoroTts(pipeline=pipeline).synthesize("Sleepy")


def test_all_zero_audio_raises_synthesis_error() -> None:
    pipeline = FakePipeline([FakeKokoroResult(np.zeros(4_800, dtype=np.float64))])

    with pytest.raises(TtsSynthesisError):
        KokoroTts(pipeline=pipeline).synthesize("Sleepy")


@pytest.mark.parametrize("speed", [0, 0.0, -1.0, float("nan"), float("inf"), "fast"])
def test_invalid_speed_raises_unavailable_error(speed: object) -> None:
    with pytest.raises(TtsUnavailableError):
        KokoroTts(pipeline=FakePipeline([]), speed=speed)  # type: ignore[arg-type]


def test_missing_voice_path_raises_unavailable_error(tmp_path: Any) -> None:
    missing_voice = tmp_path / "missing_voice.pt"

    with pytest.raises(TtsUnavailableError):
        KokoroTts(pipeline=FakePipeline([]), voice_path=str(missing_voice))


def test_get_base_tts_returns_kokoro_adapter_without_importing_kokoro(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "kokoro", raising=False)

    tts = get_base_tts()

    assert isinstance(tts, KokoroTts)
    assert "kokoro" not in sys.modules


def test_synthesized_speech_defaults_to_kokoro_source() -> None:
    speech = SynthesizedSpeech(samples=np.zeros(8, dtype=np.float64), sample_rate=24_000)

    assert speech.source == "kokoro"
