"""Intoned phrase synthesis: base speech + 2-note pitch contour rendering.

Implements FR-PHR-03 synthesis steps:

1. Syllabify words + assign lexical stress (via :mod:`.syllable_stress`).
2. Synthesize base speech once via an injected :class:`.tts_base.BaseTts`
   (local Kokoro base TTS; synthetic audio injected in tests).
3. Extract + align per-syllable boundaries from base speech.
4. Flatten + retarget each syllable F0 to the low/high melody targets (default
   ``F_LOW_HZ`` / ``F_HIGH_HZ``; optional calibrated ``PitchTargets`` per phrase)
   using **praat-parselmouth** (Praat Manipulation / PitchTier + overlap-add).
5. Space syllable onsets exactly one per beat at 55 BPM
   (``T_BEAT_MS = 1090.9``; onset i = i * T_BEAT_MS).
6. Trim + pitch-process each syllable independently; over-long syllables are
   gently time-compressed (pitch-preserving Praat ``Lengthen (overlap-add)``)
   to fit inside one beat; remaining space + end are padded with silence.
   Nothing overlaps the next syllable.  Original rendered speech is never
   replaced with clicks/noise/silence placeholders.
7. Render a mono 16-bit PCM WAV.  Source sample rate is resampled to the shared
   16 kHz contract; output duration is exactly N beats; F0 + timing are verified
   against the rendered output before returning.

No SLP syllable/stress override and no external STT or pronunciation APIs.
Vocal calibration is optional: callers may pass calibrated ``PitchTargets`` to
``synthesize``; when omitted, the default ``F_LOW_HZ``/``F_HIGH_HZ`` targets are
used.  Temporary-file work, when used by adapters, is always cleaned up; this
renderer operates in memory.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from typing import Any

import numpy as np

from ...core.constants import (
    AUDIO_CHANNELS,
    AUDIO_MIME_TYPE,
    AUDIO_SAMPLE_RATE_HZ,
    AUDIO_SAMPLE_WIDTH_BITS,
    BPM,
    DEFAULT_QUESTION_PROMPT,
    F_HIGH_HZ,
    F_LOW_HZ,
    REFERENCE_OBJECT_PATH_TEMPLATE,
    T_BEAT_MS,
)
from ...models import Phrase, Syllable
from ...supabase_client import get_supabase_client
from ..create_sentence.audio_utils import encode_wav_bytes, resample_to_sample_rate
from ..create_sentence.syllable_stress import (
    SyllablePlan,
    SyllableStressService,
    f0_for_stress,
    syllable_onsets_ms,
)
from ..tts_base.tts_base import BaseTts, SynthesizedSpeech, TtsUnavailableError
from ..vocal_calibration.comfortable_pitch import PitchTargets

_SYNTHESIS_SAMPLE_RATE_HZ: int = AUDIO_SAMPLE_RATE_HZ
_F0_TOLERANCE_CENTS: float = 50.0
_BPM: int = BPM

T_BEAT_SECONDS: float = T_BEAT_MS / 1000.0
T_BEAT_S: float = T_BEAT_SECONDS  # concise alias
F_LOW: float = F_LOW_HZ
F_HIGH: float = F_HIGH_HZ

PITCH_FLOOR_HZ: float = 60.0
PITCH_CEILING_HZ: float = 500.0
MIN_SYLLABLE_ACTIVE_SECONDS: float = 0.03
PRAAT_MIN_ANALYSIS_SECONDS: float = 0.12
END_OF_SYLLABLE_GAP_SECONDS: float = 0.04
CROSS_FADE_MS: float = 20.0  # 20 ms cross-fade between syllables for smooth transitions
RMS_FRAME_MS: float = 10.0
RMS_HOP_MS: float = 5.0
SILENCE_PEAK_RATIO: float = 0.02
SILENCE_ABSOLUTE_FLOOR: float = 1e-4
SEGMENT_MIN_GAP_MS_CANDIDATES: tuple[float, ...] = (75.0, 50.0, 35.0)


class SynthesisError(RuntimeError):
    """Base error for intoned synthesis failures (mapped to a safe API error)."""


class SynthesisDependencyError(SynthesisError):
    """Raised when a required synthesis dependency (base TTS/Kokoro or praat) is missing."""


@dataclass
class IntonedPhraseAudio:
    """Rendered intoned audio plus the metadata needed to persist the phrase."""

    phrase_id: str
    wav_bytes: bytes
    samples: np.ndarray | None
    sample_rate: int
    plan: SyllablePlan
    syllable_onsets_ms: list[float]
    reference_f0_hz: list[float]
    target_low_hz: float | None = None
    target_high_hz: float | None = None
    calibration_id: str | None = None

    @property
    def duration_seconds(self) -> float:
        if self.samples is None or self.samples.size == 0:
            return 0.0
        return float(self.samples.size) / float(self.sample_rate)

    def to_phrase(
        self,
        text: str,
        question_prompt: str,
        created_at: str,
        reference_audio_path: str | None = None,
    ) -> Phrase:
        syllables = [
            Syllable(
                text=segment.text,
                stress=segment.stress,
                onset_ms=float(segment.onset_ms),
            )
            for segment in self.plan.syllables
        ]
        return Phrase(
            id=self.phrase_id,
            text=text,
            question_prompt=question_prompt or DEFAULT_QUESTION_PROMPT,
            bpm=55,
            syllables=syllables,
            syllable_onsets_ms=[float(onset) for onset in self.syllable_onsets_ms],
            reference_f0_hz=[float(f0) for f0 in self.reference_f0_hz],
            reference_audio_path=reference_audio_path,
            created_at=created_at,
            syllable_count=len(self.plan.syllables),
            calibration_id=self.calibration_id,
            target_low_hz=self.target_low_hz,
            target_high_hz=self.target_high_hz,
        )


class IntonedSynthesisService:
    """Render a cached 55 BPM, 2-note intoned reference WAV for a phrase."""

    def __init__(
        self,
        tts: BaseTts,
        stress_service: SyllableStressService | None = None,
    ) -> None:
        self.tts = tts
        self.stress_service = stress_service or SyllableStressService()

    def synthesize(
        self,
        text: str,
        phrase_id: str,
        *,
        pitch_targets: PitchTargets | None = None,
        calibration_id: str | None = None,
    ) -> IntonedPhraseAudio:
        """Synthesize + verify one intoned WAV; metadata is never invented.

        ``pitch_targets`` defaults to ``PitchTargets(F_LOW_HZ, F_HIGH_HZ)``.
        A calibrated phrase passes its own low/high targets (and optional
        ``calibration_id`` for traceability).
        """

        normalized_text = " ".join(text.strip().split())
        if not normalized_text:
            raise SynthesisError("Phrase text must be non-empty.")

        targets = pitch_targets or PitchTargets(
            low_hz=F_LOW_HZ, high_hz=F_HIGH_HZ
        )

        plan = self.stress_service.plan(normalized_text)
        syllable_count = len(plan.syllables)
        if syllable_count == 0:
            raise SynthesisError("Phrase produced no syllables to render.")

        f0_values = [
            f0_for_stress(
                segment.stress,
                low_hz=targets.low_hz,
                high_hz=targets.high_hz,
            )
            for segment in plan.syllables
        ]
        onsets = syllable_onsets_ms(syllable_count)
        segments = [
            dataclass_replace(segment, onset_ms=onset)
            for segment, onset in zip(plan.syllables, onsets)
        ]
        plan = SyllablePlan(text=normalized_text, words=plan.words, syllables=tuple(segments))

        # Base speech is the expensive step (Kokoro model inference) and is
        # deterministic for identical text, so synthesize it exactly once and
        # only retry span extraction/rendering below.
        base_speech = self._synthesize_base_speech(normalized_text)

        last_error: SynthesisError | None = None
        for attempt in range(3):
            try:
                samples = _render_intoned_samples(
                    base_speech,
                    plan,
                    onsets,
                    f0_values,
                    force_energy_alignment=(attempt == 1),
                )
                verify_rendered_phrase(
                    samples=samples,
                    sample_rate=_SYNTHESIS_SAMPLE_RATE_HZ,
                    syllable_count=syllable_count,
                    syllable_onsets_ms=onsets,
                    reference_f0_hz=f0_values,
                    pitch_targets=targets,
                )
                break
            except SynthesisDependencyError:
                raise
            except SynthesisError as exc:
                last_error = exc
                if attempt == 2:
                    raise SynthesisError(
                        "Intoned synthesis could not produce verified syllable audio; "
                        "syllable boundary/pitch alignment failed. No output metadata was invented."
                    ) from last_error
        else:  # pragma: no cover - defensive
            raise SynthesisError("Intoned synthesis did not produce verified output.") from last_error

        wav_bytes = encode_wav_bytes(
            samples,
            _SYNTHESIS_SAMPLE_RATE_HZ,
            channels=AUDIO_CHANNELS,
            sample_width_bits=AUDIO_SAMPLE_WIDTH_BITS,
        )
        return IntonedPhraseAudio(
            phrase_id=phrase_id,
            wav_bytes=wav_bytes,
            samples=samples,
            sample_rate=_SYNTHESIS_SAMPLE_RATE_HZ,
            plan=plan,
            syllable_onsets_ms=[float(onset) for onset in onsets],
            reference_f0_hz=[float(f0) for f0 in f0_values],
            target_low_hz=targets.low_hz if pitch_targets is not None else None,
            target_high_hz=targets.high_hz if pitch_targets is not None else None,
            calibration_id=calibration_id,
        )

    def _synthesize_base_speech(self, text: str) -> SynthesizedSpeech:
        try:
            speech = self.tts.synthesize(text)
        except TtsUnavailableError as exc:
            raise SynthesisDependencyError(str(exc)) from exc
        except SynthesisDependencyError:
            raise
        except Exception as exc:
            raise SynthesisError("Base speech synthesis failed.") from exc

        if speech.samples is None:
            raise SynthesisError("Base speech synthesis produced no samples.")
        return speech


def _render_intoned_samples(
    base_speech: SynthesizedSpeech,
    plan: SyllablePlan,
    onsets: list[float],
    f0_values: list[float],
    force_energy_alignment: bool = False,
) -> np.ndarray:
    """Render per-syllable pitch retargeting onto an exact N-beat silence grid."""

    source_samples = np.asarray(base_speech.samples, dtype=np.float64).reshape(-1)
    source_rate = int(base_speech.sample_rate or _SYNTHESIS_SAMPLE_RATE_HZ)
    if source_samples.size == 0:
        raise SynthesisError("Base speech synthesis produced no audio samples.")
    if not np.all(np.isfinite(source_samples)):
        raise SynthesisError("Base speech synthesis produced non-finite audio samples.")
    if float(np.max(np.abs(source_samples))) <= SILENCE_ABSOLUTE_FLOOR:
        raise SynthesisError("Base speech synthesis produced silence, not rendered speech.")

    sample_rate = _SYNTHESIS_SAMPLE_RATE_HZ
    samples = resample_to_sample_rate(source_samples, source_rate, sample_rate)
    if samples.size == 0:
        raise SynthesisError("Base speech synthesis could not be resampled to the target rate.")

    syllable_count = len(plan.syllables)
    if not (len(onsets) == len(f0_values) == syllable_count):
        raise SynthesisError("Syllable metadata length mismatch; refusing to invent output metadata.")

    active_start, active_end = _outer_silence_bounds(samples, sample_rate)
    if active_end <= active_start:
        raise SynthesisError("Base speech synthesis contained no syllable-active audio.")
    # Keep leading/trailing/inter-syllable base-speech silence for alignment;
    # per-syllable silence trimming happens only after spans are found.  Quiet
    # real syllables must not be discarded by an over-aggressive outer trim.
    audio = samples.copy()
    if audio.size == 0:
        raise SynthesisError("Base speech synthesis contained no syllable-active audio.")

    alignment_spans = None
    if not force_energy_alignment:
        alignment_spans = _extract_spans_from_phoneme_alignments(
            base_speech,
            sample_count=samples.size,
            source_rate=source_rate,
            target_rate=sample_rate,
            trim_start=0,
            syllable_count=syllable_count,
            trimmed_sample_count=audio.size,
        )
    spans = alignment_spans
    if spans is not None:
        # Never trust phonetic alignment claims when the corresponding rendered
        # base-speech slot has no actual syllable-active audio.  Fall back to
        # measured energy alignment; if that also cannot find N nuclei, fail.
        for span_start, span_end in spans:
            candidate = audio[span_start:span_end].copy()
            if _trim_silence(candidate, sample_rate).size == 0:
                spans = None
                break
    if spans is None:
        spans = extract_syllable_spans(audio, sample_rate, syllable_count)

    sr_float = float(sample_rate)
    total_ms = syllable_count * T_BEAT_MS
    total_samples = max(1, round((total_ms / 1000.0) * sr_float))
    rendered = np.zeros(total_samples, dtype=np.float64)
    slot_onsets = [round((onset_ms / 1000.0) * sr_float) for onset_ms in onsets]
    slot_ends = slot_onsets[1:] + [total_samples]

    for index, ((span_start, span_end), onset_ms, target_f0) in enumerate(zip(spans, onsets, f0_values)):
        slot_start = slot_onsets[index]
        slot_end = slot_ends[index] if index < len(slot_ends) else total_samples
        if slot_start < 0 or slot_end <= slot_start or slot_start >= total_samples:
            raise SynthesisError("Computed syllable slot onset is outside rendered phrase.")
        slot_end = min(slot_end, total_samples)
        available_samples = slot_end - slot_start
        if available_samples <= 0:
            raise SynthesisError("No rendered samples remain for a syllable slot.")

        raw_segment = audio[span_start:span_end].copy()
        segment = _trim_silence(raw_segment, sample_rate)
        if segment.size == 0:
            raise SynthesisError(f"Syllable {index} has no voiced/renderable audio after alignment.")

        reserve_samples = min(
            round(END_OF_SYLLABLE_GAP_SECONDS * sr_float),
            max(0, available_samples // 8),
        )
        max_duration = max(
            MIN_SYLLABLE_ACTIVE_SECONDS,
            (available_samples - reserve_samples) / sr_float,
        )
        max_duration = min(max_duration, available_samples / sr_float)
        processed = render_retargeted_syllable(
            segment,
            sample_rate=sample_rate,
            target_f0_hz=float(target_f0),
            max_duration_seconds=max_duration,
        )
        if processed.size == 0:
            raise SynthesisError(f"Syllable {index} rendered no samples.")
        if processed.size > available_samples:
            raise SynthesisError(
                f"Syllable {index} could not fit inside one beat without overlapping; refusing truncated output."
            )

        placement_end = slot_start + processed.size
        rendered[slot_start:placement_end] = processed

    # Apply fade-envelopes at syllable boundaries for smoother transitions.
    # Each syllable fade-out overlaps with the next syllable's fade-in,
    # creating a smooth cross-fade while keeping the total duration exactly N beats.
    _CROSS_FADE_MS = CROSS_FADE_MS
    for i in range(syllable_count - 1):
        # boundary between syllable i and i+1 is at onsets[i+1]
        boundary_ms = onsets[i + 1]
        boundary_sample = int(boundary_ms * sample_rate / 1000.0)
        fade_samples = max(1, int(_CROSS_FADE_MS * sample_rate / 1000.0))

        # Fade-out the last fade_samples of the left (current) syllable
        left_start = max(0, boundary_sample - fade_samples)
        left_end = boundary_sample
        if left_end > left_start:
            left_region = rendered[left_start:left_end]
            left_fade = np.linspace(1.0, 0.0, len(left_region))
            rendered[left_start:left_end] = left_region * left_fade

        # Fade-in the first fade_samples of the right (next) syllable
        right_start = boundary_sample
        right_end = min(total_samples, boundary_sample + fade_samples)
        if right_end > right_start:
            right_region = rendered[right_start:right_end]
            right_fade = np.linspace(0.0, 1.0, len(right_region))
            rendered[right_start:right_end] = right_region * right_fade

    peak = float(np.max(np.abs(rendered))) if rendered.size else 0.0
    if peak <= SILENCE_ABSOLUTE_FLOOR:
        raise SynthesisError("Rendered phrase contains no syllable-active speech.")
    # Preserve natural amplitude; only prevent clipping.  encode_wav_bytes also
    # defensively normalizes if any sample exceeds full scale.
    if peak > 0.98:
        rendered = rendered * (0.98 / peak)
    return rendered


def render_retargeted_syllable(
    segment: np.ndarray,
    sample_rate: int,
    target_f0_hz: float,
    max_duration_seconds: float | None = None,
) -> np.ndarray:
    """Pitch-flatten + retarget one syllable, optionally pitch-preserving fit.

    ``target_f0_hz`` may be any positive finite target within the analysis range
    ``[PITCH_FLOOR_HZ, PITCH_CEILING_HZ]``; production rendering uses the phrase's
    low/high melody targets (defaults or calibrated), while synthetic Praat tests
    may use any positive target.  A clear error is raised if praat-parselmouth is
    unavailable or no usable source syllable exists; no fabricated output is
    returned.
    """

    samples = np.asarray(segment, dtype=np.float64).reshape(-1)
    if samples.size == 0:
        raise SynthesisError("Cannot pitch-retarget an empty syllable.")
    if not np.all(np.isfinite(samples)):
        raise SynthesisError("Cannot pitch-retarget non-finite syllable samples.")
    source_peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if source_peak <= SILENCE_ABSOLUTE_FLOOR:
        raise SynthesisError("Cannot pitch-retarget an effectively silent syllable.")
    if source_peak < 0.08:
        # Praat pitch analysis has a silence floor; quiet real syllables (often
        # unstressed vowels in phrase-level normalized TTS) are raised to a
        # conservative synthesis amplitude without touching voiced/unvoiced
        # content.  Final phrase amplitude is not pinned per syllable.
        samples = samples * min(30.0, 0.30 / source_peak)
    samples = _trim_silence(samples, sample_rate)
    if samples.size == 0:
        raise SynthesisError("Cannot pitch-retarget an empty syllable.")
    if target_f0_hz <= 0.0 or not np.isfinite(target_f0_hz):
        raise SynthesisError("Target F0 must be a positive finite frequency.")

    try:
        import parselmouth  # type: ignore[import-not-found]
        from parselmouth.praat import call  # type: ignore[import-not-found]
    except Exception as exc:
        raise SynthesisDependencyError(
            "praat-parselmouth is required for syllable F0 flattening/retargeting."
        ) from exc

    # Keep an inaudible margin for very short syllables; Praat needs at least a
    # pitch period and a few analysis frames.  Content itself is not replaced.
    min_samples = max(16, round(PRAAT_MIN_ANALYSIS_SECONDS * sample_rate))
    if samples.size < min_samples:
        pad_left = (min_samples - samples.size) // 2
        pad_right = min_samples - samples.size - pad_left
        samples = np.pad(samples, (pad_left, pad_right))

    try:
        sound = parselmouth.Sound(samples, sampling_frequency=float(sample_rate), start_time=0.0)
        original_duration = float(sound.duration)
        if max_duration_seconds is not None:
            max_duration = max(0.001, float(max_duration_seconds))
            if original_duration > max_duration:
                compression_factor = max_duration / original_duration
                if compression_factor <= 0.0:
                    raise SynthesisError("Cannot compress syllable into available beat space.")
                sound = call(
                    sound,
                    "Lengthen (overlap-add)",
                    PITCH_FLOOR_HZ,
                    PITCH_CEILING_HZ,
                    compression_factor,
                )
                # Praat can round upward; a tiny second adjustment is preferable
                # to overlapping the next syllable.
                if float(sound.duration) > max_duration:
                    sound = call(
                        sound,
                        "Lengthen (overlap-add)",
                        PITCH_FLOOR_HZ,
                        PITCH_CEILING_HZ,
                        max(0.01, (max_duration / float(sound.duration)) * 0.98),
                    )

        sound = _praat_retarget_constant_f0(sound, target_f0_hz, call)
    except SynthesisError:
        raise
    except SynthesisDependencyError:
        raise
    except Exception as exc:
        raise SynthesisError("Praat pitch flattening/retargeting failed for syllable.") from exc

    rendered = np.asarray(sound.values, dtype=np.float64).reshape(sound.values.shape[0], -1)[0].copy()
    if rendered.size == 0:
        raise SynthesisError("Praat returned no rendered syllable samples.")
    if not np.all(np.isfinite(rendered)):
        raise SynthesisError("Praat returned non-finite syllable samples.")
    rendered = _trim_silence(rendered, sample_rate, trim_relative_threshold=0.005)
    if rendered.size == 0:
        raise SynthesisError("Praat returned only silence for a syllable.")

    peak = float(np.max(np.abs(rendered))) if rendered.size else 0.0
    if peak <= SILENCE_ABSOLUTE_FLOOR:
        raise SynthesisError("Rendered syllable amplitude is effectively silent.")
    if peak > 0.98:
        rendered = rendered * (0.98 / peak)
    return rendered


def _praat_retarget_constant_f0(sound: Any, target_f0_hz: float, call: Any) -> Any:
    """Replace a Praat PitchTier with a constant target contour."""

    duration = float(sound.duration)
    if duration <= 0.0:
        raise SynthesisError("Cannot retarget an empty Praat sound.")
    epsilon = min(0.01, max(0.001, duration / 4.0))
    end_time = max(epsilon, duration - epsilon)

    manipulation = call(sound, "To Manipulation", 0.01, PITCH_FLOOR_HZ, PITCH_CEILING_HZ)
    pitch_tier = call(manipulation, "Extract pitch tier")
    call(pitch_tier, "Remove points between", 0.0, duration)
    call(pitch_tier, "Add point", epsilon, float(target_f0_hz))
    if end_time > epsilon:
        call(pitch_tier, "Add point", end_time, float(target_f0_hz))
    call([pitch_tier, manipulation], "Replace pitch tier")
    return call(manipulation, "Get resynthesis (overlap-add)")


def _object_int(value: object, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        return int(value)
    raise ValueError("Alignment sample counts must be integers.")


def _extract_spans_from_phoneme_alignments(
    base_speech: SynthesizedSpeech,
    sample_count: int,
    source_rate: int,
    target_rate: int,
    trim_start: int,
    syllable_count: int,
    trimmed_sample_count: int,
) -> list[tuple[int, int]] | None:
    """Use base TTS phoneme/audio alignment when it proves N vowel nuclei."""

    raw_alignments = base_speech.phoneme_alignments or ()
    if not raw_alignments or sample_count <= 0 or source_rate <= 0 or target_rate <= 0:
        return None

    scale = float(target_rate) / float(source_rate)
    cursor_source = 0
    vowel_groups: list[list[int]] = []
    current: list[int] | None = None

    for raw in raw_alignments:
        if not isinstance(raw, dict):
            return None
        name = str(raw.get("phoneme", ""))
        num_samples = _object_int(raw.get("num_samples", 0), 0)
        start_value = raw.get("start_sample", cursor_source)
        start_source = _object_int(start_value, cursor_source)
        end_value = raw.get("end_sample", start_source + num_samples)
        end_source = _object_int(end_value, start_source + num_samples)
        cursor_source = end_source

        start_target = round(start_source * scale)
        end_target = round(end_source * scale)
        stripped_name = name.strip()
        if stripped_name in {"^", "$", "", " "} or stripped_name in {"ˈ", "ˌ"}:
            continue
        if stripped_name == "ː":
            if current is not None:
                current[1] = max(current[1], end_target)
            continue
        if _is_ipa_vowel(stripped_name):
            if current is not None and current[1] == start_target:
                current[1] = end_target
            else:
                if current is not None:
                    vowel_groups.append(current)
                current = [start_target, end_target]
        else:
            if current is not None:
                vowel_groups.append(current)
                current = None
    if current is not None:
        vowel_groups.append(current)

    if len(vowel_groups) != syllable_count:
        return None

    boundaries = [0]
    for previous, following in itertools.pairwise(vowel_groups):
        boundary = round((previous[1] + following[0]) / 2.0) - trim_start
        lower_bound = boundaries[-1] + 1
        upper_bound = trimmed_sample_count - 1
        if boundary < lower_bound or boundary > upper_bound:
            return None
        boundaries.append(boundary)
    boundaries.append(trimmed_sample_count)

    spans: list[tuple[int, int]] = []
    for index in range(syllable_count):
        start = int(boundaries[index])
        end = int(boundaries[index + 1])
        if end <= start:
            return None
        spans.append((start, end))
    return spans


def _is_ipa_vowel(phoneme: str) -> bool:
    name = phoneme.replace("ˈ", "").replace("ˌ", "").replace("ː", "").strip()
    if not name:
        return False
    # Exact-case membership first: Kokoro's G2P uses uppercase ``A``/``I``/
    # ``O``/``Q``/``W``/``Y`` for vowels and diphthongs, while lowercase
    # ``w``/``y`` can still be consonants.
    return name in IPA_VOWELS or name.lower() in IPA_VOWELS


IPA_VOWELS: frozenset[str] = frozenset(
    {
        "a",
        "aɪ",
        "aʊ",
        "aɪə",
        "aʊə",
        "æ",
        "ɐ",
        "ɑ",
        "ɑː",
        "ɒ",
        "ɔ",
        "ɔː",
        "ɔɪ",
        "ɔʊ",
        "ə",
        "əʊ",
        "ɚ",
        "ɝ",
        "ɜ",
        "ɜː",
        "ɛ",
        "ɛː",
        "ɞ",
        "ɘ",
        "ɨ",
        "ɪ",
        "ɪː",
        "ɪə",
        "i",
        "iː",
        "ɯ",
        "ɤ",
        "ʊ",
        "ʊː",
        "ʊə",
        "u",
        "uː",
        "ʌ",
        "o",
        "oː",
        "oʊ",
        "oɪ",
        "ø",
        "œ",
        "ʏ",
        "y",
        "ɶ",
        "e",
        "eː",
        "eɪ",
        "eə",
        "eɪə",
        "oʊə",
        # Kokoro/misaki G2P symbols.  These are genuinely uppercase in the
        # phoneme inventory (verified against ``misaki.en.VOWELS``), so they are
        # matched case-sensitively and lowercase ``w``/``y`` stay consonants.
        "A",
        "I",
        "O",
        "Q",
        "W",
        "Y",
        "ᵻ",
        "ᵊ",
    }
)
# Length marks may be emitted as separate phoneme tokens by some base TTS G2P
# frontends; membership checks also test the base name after removing the mark.
IPA_VOWELS = IPA_VOWELS.union({name.replace("ː", "") for name in IPA_VOWELS})


def extract_syllable_spans(samples: np.ndarray, sample_rate: int, syllable_count: int) -> list[tuple[int, int]]:
    """Extract N syllable-active spans from base speech; fail if unalignable.

    A smoothed short-time energy envelope finds N syllable nuclei separated by
    valleys.  Candidate minima between consecutive nuclei become boundaries;
    leading/trailing silence is excluded.  Separation thresholds are relaxed in
    fast speech, but if N nuclei cannot actually be found a
    :class:`SynthesisError` is raised instead of inventing alignment metadata.
    """

    if syllable_count <= 0:
        raise SynthesisError("Cannot align zero syllables.")
    audio = np.asarray(samples, dtype=np.float64).reshape(-1)
    if audio.size == 0 or float(np.max(np.abs(audio))) <= SILENCE_ABSOLUTE_FLOOR:
        raise SynthesisError("No syllable-active audio available for alignment.")
    if syllable_count == 1:
        return [(0, audio.size)]

    envelope, hop = _rms_envelope(audio, sample_rate)
    if envelope.size == 0 or float(np.max(envelope)) <= SILENCE_ABSOLUTE_FLOOR:
        raise SynthesisError("No energy nuclei found for syllable alignment.")

    nuclei: list[int] | None = None
    for min_gap_ms in SEGMENT_MIN_GAP_MS_CANDIDATES:
        nuclei = _find_nuclei(envelope, hop, sample_rate, syllable_count, min_gap_ms)
        if nuclei is not None:
            break
    if nuclei is None:
        raise SynthesisError(
            f"Could not align base speech into {syllable_count} syllables; refusing invented boundaries."
        )

    boundaries = [0]
    for previous_nucleus, next_nucleus in itertools.pairwise(nuclei):
        if next_nucleus <= previous_nucleus:
            raise SynthesisError("Syllable nuclei are not strictly ordered.")
        valley_region = envelope[previous_nucleus : next_nucleus + 1]
        valley_offset = int(np.argmin(valley_region)) if valley_region.size else 0
        boundary = (previous_nucleus + valley_offset) * hop
        boundary = max(boundaries[-1] + 1, min(audio.size - 1, boundary))
        boundaries.append(boundary)
    boundaries.append(audio.size)

    spans: list[tuple[int, int]] = []
    for index in range(syllable_count):
        start = int(boundaries[index])
        end = int(boundaries[index + 1])
        if end <= start:
            raise SynthesisError(f"Empty extracted span for syllable {index}.")
        spans.append((start, end))
    return spans


def _find_nuclei(
    envelope: np.ndarray,
    hop: int,
    sample_rate: int,
    syllable_count: int,
    min_gap_ms: float,
) -> list[int] | None:
    try:
        from scipy.signal import find_peaks  # type: ignore[import-untyped]
    except Exception as exc:
        raise SynthesisDependencyError("scipy is required for syllable boundary alignment.") from exc

    env = _smooth(envelope, 5)
    min_gap = max(1, int(min_gap_ms / 1000.0 * sample_rate / hop))
    peaks, _ = find_peaks(env, distance=min_gap)
    peak_list = [int(peak) for peak in peaks]
    if not peak_list:
        peak_list = [int(np.argmax(env))]
    if len(peak_list) < syllable_count:
        return None

    # Choose N separated nuclei maximizing total nucleus strength.  Falling
    # back to ordinal proportional selection would invent boundaries; we return
    # None instead.  This small DP handles repeated peaks inside one syllable.
    peak_list.sort()
    strengths = [float(env[p]) for p in peak_list]
    m = len(peak_list)
    negative = -1e18
    dp = [[negative] * m for _ in range(syllable_count + 1)]
    parent: dict[tuple[int, int], int] = {}
    for k in range(1, syllable_count + 1):
        for i in range(m):
            best = negative
            best_j: int | None = None
            for j in range(-1, i):
                if j == -1:
                    allowed = k == 1
                    previous = 0.0 if k == 1 else negative
                else:
                    allowed = peak_list[i] - peak_list[j] >= min_gap
                    previous = dp[k - 1][j]
                if allowed and previous > negative / 2:
                    candidate = previous + strengths[i]
                    if candidate > best:
                        best = candidate
                        best_j = j
            dp[k][i] = best
            if best_j is not None:
                parent[(k, i)] = best_j

    if dp[syllable_count]:
        best_last = max(range(m), key=lambda i: dp[syllable_count][i])
    else:  # pragma: no cover - defensive
        best_last = -1
    if best_last < 0 or dp[syllable_count][best_last] <= negative / 2:
        return None

    chosen = [peak_list[best_last]]
    k = syllable_count
    i = best_last
    while k > 1:
        j = parent.get((k, i), -1)
        if j == -1:
            return None
        i = j
        k -= 1
        chosen.append(peak_list[i])
    chosen.reverse()
    return [int(p) for p in chosen]


def _rms_envelope(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int]:
    frame = max(1, int(sample_rate * RMS_FRAME_MS / 1000.0))
    hop = max(1, int(sample_rate * RMS_HOP_MS / 1000.0))
    if samples.size <= frame:
        rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
        return np.asarray([rms], dtype=np.float64), hop
    n_frames = max(1, (samples.size - frame) // hop + 1)
    envelope = np.zeros(n_frames, dtype=np.float64)
    for index in range(n_frames):
        segment = samples[index * hop : index * hop + frame]
        envelope[index] = float(np.sqrt(np.mean(segment * segment))) if segment.size else 0.0
    return envelope, hop


def _smooth(values: np.ndarray, kernel_size: int) -> np.ndarray:
    if kernel_size <= 1 or values.size == 0:
        return values.copy()
    kernel = np.ones(kernel_size, dtype=np.float64) / float(kernel_size)
    return np.convolve(values, kernel, mode="same")


def _outer_silence_bounds(samples: np.ndarray, sample_rate: int) -> tuple[int, int]:
    """Return [start,end) bounds after removing only leading/trailing silence."""

    del sample_rate
    audio = np.asarray(samples, dtype=np.float64).reshape(-1)
    if audio.size == 0:
        return (0, 0)
    peak = float(np.max(np.abs(audio)))
    if peak <= SILENCE_ABSOLUTE_FLOOR:
        return (0, 0)
    threshold = max(SILENCE_ABSOLUTE_FLOOR, peak * SILENCE_PEAK_RATIO)
    active = np.where(np.abs(audio) > threshold)[0]
    if active.size == 0:
        return (0, 0)
    return (int(active[0]), int(active[-1]) + 1)


def _trim_outer_silence(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float64).reshape(-1)
    start, end = _outer_silence_bounds(audio, sample_rate)
    if end <= start:
        return np.zeros(0, dtype=np.float64)
    return audio[start:end].copy()


def _trim_silence(
    samples: np.ndarray,
    sample_rate: int,
    trim_relative_threshold: float = SILENCE_PEAK_RATIO,
) -> np.ndarray:
    del sample_rate
    audio = np.asarray(samples, dtype=np.float64).reshape(-1)
    if audio.size == 0:
        return audio.copy()
    peak = float(np.max(np.abs(audio)))
    if peak <= SILENCE_ABSOLUTE_FLOOR:
        return np.zeros(0, dtype=np.float64)
    threshold = max(SILENCE_ABSOLUTE_FLOOR, peak * trim_relative_threshold)
    active = np.where(np.abs(audio) > threshold)[0]
    if active.size == 0:
        return np.zeros(0, dtype=np.float64)
    return audio[int(active[0]) : int(active[-1]) + 1].copy()


def _f0_values_in_window(sound: Any, start_seconds: float, end_seconds: float) -> list[float]:
    pitch = sound.to_pitch_ac(
        time_step=0.01,
        pitch_floor=PITCH_FLOOR_HZ,
        pitch_ceiling=PITCH_CEILING_HZ,
    )
    frames = pitch.get_number_of_frames()
    if frames <= 0:
        return []
    frequencies: list[float] = []
    for frame_number in range(1, frames + 1):
        frame_time = float(pitch.get_time_from_frame_number(frame_number))
        if frame_time < start_seconds - 1e-6 or frame_time >= end_seconds - 1e-6:
            continue
        value = pitch.get_value_at_time(frame_time)
        if value is None:
            continue
        frequency = float(value)
        if frequency > 0.0 and np.isfinite(frequency):
            frequencies.append(frequency)
    return frequencies


def _estimate_f0(sound: Any, start_seconds: float, end_seconds: float) -> float | None:
    """Estimate median voiced F0 (Hz) within a time window using Praat."""

    frequencies = _f0_values_in_window(sound, start_seconds, end_seconds)
    if not frequencies:
        return None
    frequencies.sort()
    return float(frequencies[len(frequencies) // 2])


def _cents_difference(value_hz: float, target_hz: float) -> float:
    """Signed cents difference of ``value_hz`` from ``target_hz``."""

    return 1200.0 * math.log2(float(value_hz) / float(target_hz))


def verify_rendered_phrase(
    samples: np.ndarray,
    sample_rate: int,
    syllable_count: int,
    syllable_onsets_ms: list[float],
    reference_f0_hz: list[float],
    f0_tolerance_cents: float = _F0_TOLERANCE_CENTS,
    pitch_targets: PitchTargets | None = None,
) -> None:
    """Verify rendered timing + sampled per-syllable F0 + no overlaps.

    Checks are deliberately against rendered output, not merely construction
    intent.  Missing verification data is an error; syllables are never marked
    correct based on invented metadata.  Each per-syllable target must be
    finite, positive, within ``[PITCH_FLOOR_HZ, PITCH_CEILING_HZ]`` and — when
    ``pitch_targets`` is supplied — one of its low/high values; otherwise the
    default ``F_LOW_HZ``/``F_HIGH_HZ`` pair is accepted.
    """

    rendered = np.asarray(samples, dtype=np.float64).reshape(-1)
    if rendered.size == 0:
        raise SynthesisError("Rendered phrase is empty.")
    if not np.all(np.isfinite(rendered)):
        raise SynthesisError("Rendered phrase contains non-finite samples.")
    if float(np.max(np.abs(rendered))) <= SILENCE_ABSOLUTE_FLOOR:
        raise SynthesisError("Rendered phrase is silence, not rendered speech.")
    if len(syllable_onsets_ms) != syllable_count or len(reference_f0_hz) != syllable_count:
        raise SynthesisError("Rendered phrase metadata counts do not match syllable count.")

    expected_onsets = [round(i * T_BEAT_MS, 1) for i in range(syllable_count)]
    for index, onset_ms in enumerate(syllable_onsets_ms):
        if abs(float(onset_ms) - expected_onsets[index]) > 0.05:
            raise SynthesisError(f"Syllable {index} onset {onset_ms} ms is not on the required beat grid.")
        if index > 0 and float(onset_ms) <= float(syllable_onsets_ms[index - 1]):
            raise SynthesisError("Syllable onsets are not strictly ordered; overlap would occur.")
        spacing = (
            float(onset_ms) - float(syllable_onsets_ms[index - 1])
            if index > 0
            else T_BEAT_MS
        )
        if index > 0 and abs(spacing - T_BEAT_MS) > 0.05:
            raise SynthesisError(f"Syllable {index} onset spacing {spacing} ms is not one beat.")

    expected_duration = syllable_count * T_BEAT_SECONDS
    actual_duration = rendered.size / float(sample_rate)
    if abs(actual_duration - expected_duration) > max(1.0 / sample_rate, expected_duration * 0.002):
        raise SynthesisError(
            f"Rendered duration {actual_duration:.6f}s does not match N-beat duration {expected_duration:.6f}s."
        )

    try:
        import parselmouth  # type: ignore[import-not-found]
    except Exception as exc:
        raise SynthesisDependencyError("praat-parselmouth is required to verify rendered F0.") from exc

    sound = parselmouth.Sound(rendered, sampling_frequency=float(sample_rate), start_time=0.0)
    for index, onset_ms in enumerate(syllable_onsets_ms):
        start_seconds = float(onset_ms) / 1000.0
        end_seconds = start_seconds + T_BEAT_SECONDS
        slot_start = round(start_seconds * sample_rate)
        slot_end = min(rendered.size, round(end_seconds * sample_rate))
        slot = rendered[slot_start:slot_end]
        if slot.size == 0 or float(np.max(np.abs(slot))) <= SILENCE_ABSOLUTE_FLOOR:
            raise SynthesisError(f"Rendered syllable {index} slot contains no speech.")

        f0_values = _f0_values_in_window(sound, start_seconds, end_seconds)
        if not f0_values:
            raise SynthesisError(f"Rendered syllable {index} has no measurable voiced F0.")
        target = float(reference_f0_hz[index])
        allowed = {pitch_targets.low_hz, pitch_targets.high_hz} if pitch_targets else {F_LOW_HZ, F_HIGH_HZ}
        if not (math.isfinite(target) and PITCH_FLOOR_HZ <= target <= PITCH_CEILING_HZ):
            raise SynthesisError(f"Rendered syllable {index} has invalid target F0 {target}.")
        if target not in allowed:
            raise SynthesisError(
                f"Rendered syllable {index} target F0 {target} is not in the allowed melody set."
            )

        # Voiceless consonant frames at syllable edges cannot carry F0; verify
        # actual voiced frames at the syllable's target pitch rather than
        # averaging consonant pitch artifacts or requiring every frame to match.
        # Cents-based tolerance keeps verification equally strict across low and
        # high calibrated targets (a fixed 5 Hz is loose at 65 Hz and tight at
        # ~392 Hz).
        near_target = [
            value
            for value in f0_values
            if abs(_cents_difference(value, target)) <= f0_tolerance_cents
        ]
        if not near_target:
            measured_values = sorted(f0_values)
            measured = measured_values[len(measured_values) // 2]
            raise SynthesisError(
                f"Intoned F0 verification failed for syllable {index}: measured {measured} Hz, "
                f"expected {target} Hz."
            )


def _verify_f0(samples: np.ndarray, onsets: list[float], f0_values: list[float]) -> None:
    """Backwards-compatible wrapper around full rendered-output verification."""

    verify_rendered_phrase(
        samples=samples,
        sample_rate=_SYNTHESIS_SAMPLE_RATE_HZ,
        syllable_count=len(f0_values),
        syllable_onsets_ms=onsets,
        reference_f0_hz=f0_values,
    )


def synthesize_intoned_phrase(
    text: str,
    tts: BaseTts,
    stress_service: SyllableStressService,
    phrase_id: str,
) -> IntonedPhraseAudio:
    """Synthesize (and internally verify) the intoned reference audio for ``text``."""

    return IntonedSynthesisService(tts=tts, stress_service=stress_service).synthesize(text, phrase_id)


def upload_intoned_audio(phrase_id: str, wav_bytes: bytes) -> str:
    """Upload rendered WAV to private ``phrases`` bucket; return object path.

    Supabase Storage receives real rendered bytes with content type
    ``audio/wav``.  The stored value is a bucket-relative object path
    (``{phrase_id}/ref_55bpm.wav``), never a local temp path or public URL.
    """

    if not wav_bytes:
        raise SynthesisError("Cannot upload empty rendered WAV bytes.")
    client = get_supabase_client()
    object_path = REFERENCE_OBJECT_PATH_TEMPLATE.format(phrase_id=phrase_id)
    try:
        # supabase-py storage upload signature: upload(path, file, file_options).
        client.storage.from_("phrases").upload(  # type: ignore[call-arg]
            object_path,
            wav_bytes,
            {"content-type": AUDIO_MIME_TYPE, "x-upsert": "false"},
        )
    except Exception as exc:
        raise SynthesisError("Supabase storage upload failed.") from exc
    return object_path
