"""Base TTS interface + local Kokoro TTS adapter for intoned synthesis.

Implements the ``BaseTts`` abstraction required by FR-PHR-03 so tests can inject
synthetic audio.  The production base speech engine is **local Kokoro TTS**
(``kokoro`` 0.9.4, model ``hexgrad/Kokoro-82M``), running fully offline once the
model and voice assets are cached.

Verified against the installed ``kokoro`` package source (``kokoro.KPipeline``;
``KPipeline(lang_code=..., repo_id=..., device=...)``;
``KPipeline.__call__(text, voice=..., speed=..., split_pattern=...)`` yielding
``KPipeline.Result`` objects with ``.audio`` (24 kHz torch float tensor),
``.phonemes``, ``.tokens``, and ``.pred_dur``).

Optional production configuration (all read from the environment)::

    KOKORO_VOICE=af_heart            # voice pack name inside the HF repo
    KOKORO_VOICE_PATH=/abs/voice.pt  # local .pt pack; overrides KOKORO_VOICE
    KOKORO_REPO_ID=hexgrad/Kokoro-82M
    KOKORO_LANG_CODE=a               # "a" American English, "b" British
    KOKORO_DEVICE=cpu                # unset lets Kokoro auto-select
    KOKORO_SPEED=0.7

The ``KPipeline`` is created lazily, once per process, and inference is
serialized with a re-entrant lock.  No cloud TTS substitution is used.  If
Kokoro or its assets are unavailable, :class:`TtsUnavailableError` is raised
truthfully; synthesis problems raise :class:`TtsSynthesisError`.  No fabricated
audio is returned and there is no fallback.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ...core.constants import (
    KOKORO_DEFAULT_SPEED,
    KOKORO_VOICE_FEMALE,
    KOKORO_VOICE_MALE,
    KOKORO_VOICE_SPLIT_HZ,
)

logger = logging.getLogger(__name__)

KOKORO_SAMPLE_RATE_HZ = 24_000
DEFAULT_KOKORO_SPEED: float = KOKORO_DEFAULT_SPEED
"""Slower native rate (0.7) so Praat legato stretching stays modest."""

# Approximate native median speaking F0 per voice; used only to pick the
# voice closest to a calibration and to log the resulting pitch shift.
VOICE_NATIVE_F0_HZ: dict[str, float] = {
    "af_heart": 215.0,
    "af_bella": 205.0,
    "af_sarah": 200.0,
    "am_adam": 122.0,
    "am_michael": 115.0,
    "am_eric": 128.0,
}
VOICE_FEMALE = KOKORO_VOICE_FEMALE
VOICE_MALE = KOKORO_VOICE_MALE
VOICE_SPLIT_HZ: float = KOKORO_VOICE_SPLIT_HZ
PITCH_SHIFT_WARN_SEMITONES: float = 6.0


def select_kokoro_voice(low_hz: float, high_hz: float | None = None) -> str:
    """Pick the Kokoro voice whose native F0 is closest to the calibration.

    ``low_hz < 165`` -> male (``am_adam``); otherwise female (``af_heart``).
    Logs a warning when the implied shift exceeds 6 semitones.
    """

    target = float(low_hz)
    if not math.isfinite(target) or target <= 0:
        raise ValueError("low_hz must be positive and finite.")
    voice = VOICE_MALE if target < VOICE_SPLIT_HZ else VOICE_FEMALE
    if high_hz is not None:
        mid = math.sqrt(target * float(high_hz))
        # Re-evaluate on the geometric mean only near the split so a
        # boundary-straddling calibration still picks the nearer voice.
        if abs(mid - VOICE_SPLIT_HZ) < 1.0:
            voice = VOICE_MALE if mid < VOICE_SPLIT_HZ else VOICE_FEMALE
    native = VOICE_NATIVE_F0_HZ.get(voice, 180.0)
    shift = 12.0 * math.log2(target / native)
    if abs(shift) > PITCH_SHIFT_WARN_SEMITONES:
        logger.warning(
            "Kokoro voice %s native F0 %.1f Hz is %.1f st from calibrated "
            "low %.1f Hz (>6 st shift)",
            voice,
            native,
            shift,
            target,
        )
    return voice


def pitch_shift_semitones(target_hz: float, voice: str) -> float:
    native = VOICE_NATIVE_F0_HZ.get(voice, 180.0)
    return 12.0 * math.log2(float(target_hz) / native)

# Kokoro prediction durations are phoneme frames at 24 kHz (600 samples/frame).
# Timestamps returned by KPipeline are already in seconds.
_SILENCE_PEAK_FLOOR = 1e-4

# Process-wide lazy singleton.  The key records the init arguments used so a
# differently configured adapter cannot silently reuse the wrong model.
_KOKORO_PIPELINE_LOCK = threading.RLock()
_KOKORO_PIPELINE: Any | None = None
_KOKORO_PIPELINE_KEY: tuple[str, str, str | None] | None = None


class TtsSynthesisError(RuntimeError):
    """Raised when base speech synthesis cannot produce audio."""


class TtsUnavailableError(TtsSynthesisError):
    """Raised when the preferred local TTS engine is not installed/configured."""


@dataclass
class SynthesizedSpeech:
    """Base speech output in float samples plus optional alignment metadata."""

    samples: np.ndarray
    sample_rate: int
    phonemes: tuple[str, ...] = ()
    phoneme_alignments: tuple[dict[str, object], ...] | None = None
    source: str = "kokoro"


class BaseTts(Protocol):
    """Interface for base speech synthesis backends."""

    def synthesize(
        self, text: str, *, voice: str | None = None, speed: float | None = None
    ) -> SynthesizedSpeech: ...


def _env_value(name: str) -> str | None:
    """Return a stripped environment value, treating blank strings as unset."""

    raw = os.environ.get(name)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


def _resolve_speed(speed: float | None) -> float:
    """Validate the Kokoro speed multiplier (finite and strictly positive)."""

    source = "KOKORO_SPEED"
    raw_value: Any = speed
    if raw_value is None:
        raw_value = _env_value(source)
        if raw_value is None:
            return DEFAULT_KOKORO_SPEED

    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise TtsUnavailableError(
            "Kokoro speed must be a number greater than zero; "
            "check KOKORO_SPEED."
        ) from exc

    if not math.isfinite(value) or value <= 0.0:
        raise TtsUnavailableError(
            "Kokoro speed must be a finite number greater than zero; "
            "check KOKORO_SPEED."
        )
    return value


def _to_numpy_values(values: Any) -> np.ndarray | None:
    """Best-effort conversion of torch tensors/array-likes to a NumPy array."""

    if values is None:
        return None
    try:
        if hasattr(values, "detach"):
            values = values.detach()
        if hasattr(values, "cpu"):
            values = values.cpu()
        if hasattr(values, "numpy"):
            values = values.numpy()
        return np.asarray(values).reshape(-1)
    except Exception:  # noqa: BLE001 - opaque third-party tensor-like object
        return None


class KokoroTts:
    """Local Kokoro TTS adapter (``kokoro`` python package)."""

    def __init__(
        self,
        voice: str | None = None,
        voice_path: str | None = None,
        repo_id: str | None = None,
        lang_code: str | None = None,
        device: str | None = None,
        speed: float | None = None,
        pipeline: Any | None = None,
    ) -> None:
        self._pipeline = pipeline

        env_voice = _env_value("KOKORO_VOICE")
        self._voice_explicit = bool(voice or env_voice or voice_path or _env_value("KOKORO_VOICE_PATH"))
        resolved_voice = (voice or env_voice or "af_heart").strip()
        if not resolved_voice:
            raise TtsUnavailableError(
                "Kokoro voice name is empty. Set KOKORO_VOICE to a Kokoro voice "
                "pack name such as 'af_heart'."
            )
        self._voice = resolved_voice

        raw_voice_path = voice_path or _env_value("KOKORO_VOICE_PATH")
        self._voice_path: str | None = None
        if raw_voice_path:
            voice_file = Path(raw_voice_path).expanduser()
            if not voice_file.is_file():
                raise TtsUnavailableError(
                    "Kokoro voice pack was not found at KOKORO_VOICE_PATH; point it "
                    "at an existing local .pt voice file or unset it to use "
                    "KOKORO_VOICE."
                )
            self._voice_path = str(voice_file)

        self._repo_id = repo_id or _env_value("KOKORO_REPO_ID") or "hexgrad/Kokoro-82M"
        self._lang_code = (lang_code or _env_value("KOKORO_LANG_CODE") or "a").strip()
        if not self._lang_code:
            raise TtsUnavailableError(
                "Kokoro language code is empty. Set KOKORO_LANG_CODE to 'a' "
                "(American English) or 'b' (British English)."
            )

        # ``None`` (unset) lets Kokoro auto-select CUDA when available.
        device_value = device if device is not None else _env_value("KOKORO_DEVICE")
        self._device: str | None = device_value or None

        self._speed = _resolve_speed(speed)

    @property
    def _voice_argument(self) -> str:
        """Voice name or local .pt path passed to the pipeline call."""

        return self._voice_path or self._voice

    @property
    def voice(self) -> str:
        return self._voice

    @property
    def voice_explicit(self) -> bool:
        """True when voice was pinned via argument/env (auto-select disabled)."""

        return self._voice_explicit

    def voice_for_targets(self, low_hz: float, high_hz: float | None = None) -> str:
        """Auto-selected voice for a calibration unless voice was pinned."""

        if self._voice_path or self._voice_explicit:
            return self._voice_argument
        return select_kokoro_voice(low_hz, high_hz)

    def _resolve_pipeline(self) -> Any:
        """Return the injected pipeline or the lazily initialised singleton."""

        if self._pipeline is not None:
            return self._pipeline

        global _KOKORO_PIPELINE, _KOKORO_PIPELINE_KEY

        key = (self._repo_id, self._lang_code, self._device)
        with _KOKORO_PIPELINE_LOCK:
            if _KOKORO_PIPELINE is not None and _KOKORO_PIPELINE_KEY == key:
                self._pipeline = _KOKORO_PIPELINE
                return _KOKORO_PIPELINE

            try:
                from kokoro import KPipeline  # type: ignore[import-untyped]
            except Exception as exc:
                raise TtsUnavailableError(
                    "Local Kokoro TTS is not installed. Install the `kokoro` "
                    "package in the backend virtualenv (`pip install kokoro`) and "
                    "make sure the Kokoro-82M model/voice assets are cached."
                ) from exc

            try:
                pipeline = KPipeline(
                    lang_code=self._lang_code,
                    repo_id=self._repo_id,
                    device=self._device,
                )
            except Exception as exc:
                raise TtsUnavailableError(
                    "Local Kokoro TTS could not initialise KPipeline; verify "
                    "KOKORO_LANG_CODE, KOKORO_REPO_ID, KOKORO_DEVICE, and that the "
                    "Kokoro-82M model plus voice assets are cached/downloadable."
                ) from exc

            _KOKORO_PIPELINE = pipeline
            _KOKORO_PIPELINE_KEY = key
            self._pipeline = pipeline
            return pipeline

    def synthesize(
        self, text: str, *, voice: str | None = None, speed: float | None = None
    ) -> SynthesizedSpeech:
        if not isinstance(text, str) or not text.strip():
            raise TtsSynthesisError("Kokoro TTS requires non-empty text.")

        pipeline = self._resolve_pipeline()
        voice_argument = self._voice_path or (voice or self._voice)
        effective_speed = self._speed if speed is None else _resolve_speed(speed)

        try:
            with _KOKORO_PIPELINE_LOCK:
                results = list(
                    pipeline(
                        text,
                        voice=voice_argument,
                        speed=effective_speed,
                        split_pattern=None,
                    )
                )
        except TtsSynthesisError:
            raise
        except Exception as exc:
            raise TtsSynthesisError(
                "Local Kokoro TTS synthesis failed; verify the Kokoro voice "
                "name/path and that the model assets are cached."
            ) from exc

        if not results:
            raise TtsSynthesisError("Local Kokoro TTS produced no rendered speech results.")

        sample_arrays: list[np.ndarray] = []
        phonemes: list[str] = []
        alignments: list[dict[str, object]] = []
        alignments_available = True
        sample_offset = 0

        for result in results:
            chunk_samples = _result_to_float_samples(result)
            phonemes.append(str(getattr(result, "phonemes", "") or ""))

            chunk_alignments = _build_phoneme_alignments(
                result,
                chunk_sample_count=chunk_samples.size,
                sample_offset=sample_offset,
            )
            if chunk_alignments is None:
                # Kokoro timestamps are best-effort; without them the caller
                # falls back to measured energy alignment.
                alignments_available = False
            else:
                alignments.extend(chunk_alignments)

            sample_arrays.append(chunk_samples)
            sample_offset += chunk_samples.size

        combined = sample_arrays[0] if len(sample_arrays) == 1 else np.concatenate(sample_arrays)
        peak = float(np.max(np.abs(combined))) if combined.size else 0.0
        if peak <= _SILENCE_PEAK_FLOOR:
            raise TtsSynthesisError("Local Kokoro TTS produced silence, not rendered speech.")

        return SynthesizedSpeech(
            samples=combined,
            sample_rate=KOKORO_SAMPLE_RATE_HZ,
            phonemes=tuple(phonemes),
            phoneme_alignments=(
                tuple(alignments) if alignments_available and alignments else None
            ),
            source="kokoro",
        )


def _result_to_float_samples(result: Any) -> np.ndarray:
    """Convert one Kokoro result's audio chunk to float64 mono samples."""

    raw_audio = getattr(result, "audio", None)
    values = _to_numpy_values(raw_audio)
    if values is None:
        raise TtsSynthesisError("Local Kokoro TTS result did not contain convertible audio.")
    if values.size == 0:
        raise TtsSynthesisError("Local Kokoro TTS produced an empty audio chunk.")

    samples = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(samples)):
        raise TtsSynthesisError("Local Kokoro TTS produced non-finite samples.")
    return samples


def _numeric_seconds(value: Any) -> float | None:
    """Return ``value`` as finite seconds, or ``None`` when it is not numeric."""

    if isinstance(value, bool) or value is None:
        return None
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    seconds = float(value)
    if not math.isfinite(seconds):
        return None
    return seconds


def _distribute_span(weights: list[float], span_samples: int) -> list[int] | None:
    """Split ``span_samples`` across characters in proportion to ``weights``."""

    count = len(weights)
    if count <= 0 or span_samples <= 0:
        return None

    boundaries = [0]
    total = float(sum(weights))
    if total > 0.0 and math.isfinite(total):
        cumulative = 0.0
        for weight in weights[:-1]:
            cumulative += max(0.0, float(weight))
            boundaries.append(round(span_samples * cumulative / total))
    else:
        # All-zero durations (e.g. stress marks) still occupy the token span;
        # share it evenly rather than inventing different timestamps.
        for index in range(1, count):
            boundaries.append(round(span_samples * index / count))

    boundaries.append(span_samples)
    for index in range(1, len(boundaries)):
        boundaries[index] = max(boundaries[index], boundaries[index - 1])
    return boundaries


def _build_phoneme_alignments(
    result: Any,
    *,
    chunk_sample_count: int,
    sample_offset: int,
) -> list[dict[str, object]] | None:
    """Best-effort phoneme alignments from Kokoro token timestamps.

    Kokoro exposes no phoneme alignments of that shape.  ``Result.tokens`` carry per-token
    ``start_ts``/``end_ts`` (seconds) and ``Result.pred_dur`` holds per-phoneme
    frame durations laid out as BOS, token characters, an extra entry after a
    whitespace-carrying token, then EOS.  Alignment metadata is emitted only
    when every token timestamp and index lines up; otherwise ``None`` is
    returned so the caller falls back to energy alignment.
    """

    if chunk_sample_count <= 0:
        return None

    tokens = getattr(result, "tokens", None)
    predictions = _to_numpy_values(getattr(result, "pred_dur", None))
    if not tokens or predictions is None or predictions.size == 0:
        return None

    pred_dur: list[float] = []
    for value in predictions:
        try:
            pred_dur.append(float(value))
        except (TypeError, ValueError):
            return None

    alignments: list[dict[str, object]] = []
    cursor = 1  # index 0 is BOS
    for token in tokens:
        token_phonemes = getattr(token, "phonemes", None)
        has_whitespace = bool(getattr(token, "whitespace", False))

        if not token_phonemes:
            if has_whitespace:
                cursor += 2  # whitespace-only token owns one extra entry
            continue

        end_cursor = cursor + len(token_phonemes)
        if end_cursor >= len(pred_dur):
            return None

        start_seconds = _numeric_seconds(getattr(token, "start_ts", None))
        end_seconds = _numeric_seconds(getattr(token, "end_ts", None))
        if start_seconds is None or end_seconds is None or end_seconds <= start_seconds:
            return None

        start_sample = round(start_seconds * KOKORO_SAMPLE_RATE_HZ)
        end_sample = round(end_seconds * KOKORO_SAMPLE_RATE_HZ)
        if start_sample < 0 or end_sample <= start_sample or end_sample > chunk_sample_count:
            return None

        boundaries = _distribute_span(pred_dur[cursor:end_cursor], end_sample - start_sample)
        if boundaries is None:
            return None

        for index, phoneme in enumerate(str(token_phonemes)):
            phoneme_start = start_sample + boundaries[index]
            phoneme_end = start_sample + boundaries[index + 1]
            alignments.append(
                {
                    "phoneme": phoneme,
                    "num_samples": phoneme_end - phoneme_start,
                    "start_sample": sample_offset + phoneme_start,
                    "end_sample": sample_offset + phoneme_end,
                    "phoneme_ids": [],
                }
            )

        cursor = end_cursor + (1 if has_whitespace else 0)

    return alignments


class SyntheticTts:
    """Synthetic in-memory base speech backend used by tests and offline checks.

    Produces deterministic synthetic syllable-like voiced regions separated by
    silence so syllable-boundary + F0-rendering mechanics can be tested without
    real TTS assets.  This is never used for production phrase synthesis and its
    output is not claimed to validate natural speech quality/alignment.
    """

    def __init__(self, base_f0_hz: float = 130.8, amplitude: float = 0.3) -> None:
        # Historical scaffold default used F_LOW_HZ; accept it unchanged.
        self.base_f0_hz = float(base_f0_hz)
        self.amplitude = float(amplitude)

    def synthesize(
        self, text: str, *, voice: str | None = None, speed: float | None = None
    ) -> SynthesizedSpeech:
        del voice, speed  # synthetic source ignores voice/speed overrides
        from ..create_sentence.syllable_stress import SyllableStressService

        try:
            syllable_count = max(1, SyllableStressService().plan(text).syllable_count)
        except Exception:  # noqa: BLE001 - test-only synthetic source; count safely
            syllable_count = 1

        sample_rate = 16000
        syllable_samples = round(0.32 * sample_rate)
        gap_samples = round(0.12 * sample_rate)
        total_samples = syllable_count * (syllable_samples + gap_samples)
        samples = np.zeros(total_samples, dtype=np.float64)
        syllable_t = np.arange(syllable_samples, dtype=np.float64) / sample_rate
        # Smooth vowel-like envelope + harmonic; no clicks at edges.
        envelope = np.sin(np.pi * np.arange(syllable_samples) / max(1, syllable_samples - 1)) ** 2
        vowel = np.sin(2.0 * np.pi * self.base_f0_hz * syllable_t)
        vowel += 0.15 * np.sin(2.0 * np.pi * 2.0 * self.base_f0_hz * syllable_t)
        vowel *= envelope
        vowel_peak = float(np.max(np.abs(vowel))) if vowel.size else 1.0
        if vowel_peak > 0.0:
            vowel *= self.amplitude / vowel_peak

        for index in range(syllable_count):
            offset = index * (syllable_samples + gap_samples)
            samples[offset : offset + syllable_samples] = vowel

        return SynthesizedSpeech(
            samples=samples,
            sample_rate=sample_rate,
            phonemes=(),
            source="synthetic-test-only",
        )


def get_base_tts() -> BaseTts:
    """Return the configured local base TTS backend (Kokoro)."""

    return KokoroTts()
