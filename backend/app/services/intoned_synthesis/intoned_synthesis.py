"""Intoned phrase synthesis: base speech + 2-note pitch contour rendering.

Implements FR-PHR-03 synthesis steps:

1. Syllabify words + assign lexical stress (via :mod:`.syllable_stress`).
2. Synthesize base speech once via an injected :class:`.tts_base.BaseTts`
   (local Kokoro base TTS; synthetic audio injected in tests).
3. Extract + align per-syllable boundaries from base speech.
4. Flatten + retarget each syllable F0 to the low/high melody targets (default
   ``F_LOW_HZ`` / ``F_HIGH_HZ``; optional calibrated ``PitchTargets`` per phrase)
   using **praat-parselmouth** (Praat Manipulation / PitchTier + overlap-add).
5. Space syllable onsets exactly one per beat (``bpm`` parameterized,
   default 55 BPM; onset i = i * 60000/bpm ms).
6. Trim + pitch-process each syllable independently with legato fill: the
   vowel nucleus (from phoneme alignments when available, else uniform
   fallback) is time-stretched via Praat ``Lengthen (overlap-add)`` so the
   syllable fills ~92% of its beat, consonants stay near natural speed, and
   only a small gap remains.  Pitch uses a shaped contour (onset glide +
   subtle micro-variation centred on the target), not a flat tier.
   Original rendered speech is never replaced with placeholders.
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

import inspect
import itertools
import logging
import math
import os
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
    LEGATO_FILL_RATIO,
    MAX_CONSONANT_STRETCH_RATIO,
    MAX_VOWEL_STRETCH_RATIO,
    REFERENCE_OBJECT_PATH_TEMPLATE,
    T_BEAT_MS,
    beat_ms_for_bpm,
)

logger = logging.getLogger(__name__)
from ...models import Phrase, Syllable
from ...supabase_client import get_supabase_client
from ..create_sentence.audio_utils import encode_wav_bytes, resample_to_sample_rate
from ..create_sentence.syllable_stress import (
    SyllablePlan,
    SyllableStressService,
    f0_for_stress,
    syllable_onsets_ms,
)
from ..soulx_singer.renderer import (
    SOULX_SAMPLE_RATE_HZ,
    IntonedRenderer,
    SoulXDependencyError,
    SoulXRenderError,
    derive_deterministic_seed,
    get_intoned_renderer,
    select_soulx_prompt,
)
from ..soulx_singer.score import build_soulx_metadata
from ..tts_base.tts_base import BaseTts, SynthesizedSpeech, TtsUnavailableError
from ..vocal_calibration.comfortable_pitch import PitchTargets

_SYNTHESIS_SAMPLE_RATE_HZ: int = AUDIO_SAMPLE_RATE_HZ
_F0_TOLERANCE_CENTS: float = 50.0
_F0_MEDIAN_TOLERANCE_CENTS: float = 35.0
_MIN_CORE_F0_COVERAGE: float = 0.70
_MIN_VOICED_COVERAGE: float = 0.20
_VERIFY_CORE_TRIM_SECONDS: float = 0.08
_BPM: int = BPM
LEGATO_FILL_RATIO_VALUE: float = LEGATO_FILL_RATIO

T_BEAT_SECONDS: float = T_BEAT_MS / 1000.0
T_BEAT_S: float = T_BEAT_SECONDS  # concise alias
F_LOW: float = F_LOW_HZ
F_HIGH: float = F_HIGH_HZ

PITCH_FLOOR_HZ: float = 60.0
PITCH_CEILING_HZ: float = 500.0
MIN_SYLLABLE_ACTIVE_SECONDS: float = 0.03
PRAAT_MIN_ANALYSIS_SECONDS: float = 0.12
END_OF_SYLLABLE_GAP_SECONDS: float = 0.04
CROSS_FADE_MS: float = 20.0  # raised-cosine tail fade at active syllable boundary
CROSS_FADE_IN_MS: float = 12.0  # shorter head fade so plosive attacks stay crisp
ONSET_GLIDE_MS: float = 60.0
MICRO_VARIATION_CENTS: float = 8.0
RMS_FRAME_MS: float = 10.0
RMS_HOP_MS: float = 5.0
SILENCE_PEAK_RATIO: float = 0.02
SILENCE_ABSOLUTE_FLOOR: float = 1e-4
SEGMENT_MIN_GAP_MS_CANDIDATES: tuple[float, ...] = (75.0, 50.0, 35.0)

_RMS_REFERENCE: float = 0.18
"""Target RMS that SoulX output is scaled toward, matching Kokoro loudness."""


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
    bpm: float = float(BPM)
    kokoro_voice: str | None = None
    soulx_prompt_id: str | None = None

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
            bpm=int(round(self.bpm)),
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
        *,
        engine: str = "kokoro",
        renderer: IntonedRenderer | None = None,
    ) -> None:
        self.tts = tts
        self.stress_service = stress_service or SyllableStressService()
        self.engine = engine
        self.renderer = renderer

    def synthesize(
        self,
        text: str,
        phrase_id: str,
        *,
        pitch_targets: PitchTargets | None = None,
        calibration_id: str | None = None,
        bpm: float = BPM,
    ) -> IntonedPhraseAudio:
        """Synthesize + verify one intoned WAV; metadata is never invented.

        ``pitch_targets`` defaults to ``PitchTargets(F_LOW_HZ, F_HIGH_HZ)``.
        A calibrated phrase passes its own low/high targets (and optional
        ``calibration_id`` for traceability). ``bpm`` parameterizes the beat
        grid (default 55).
        """

        normalized_text = " ".join(text.strip().split())
        if not normalized_text:
            raise SynthesisError("Phrase text must be non-empty.")
        try:
            beat_ms_for_bpm(bpm)
        except ValueError as exc:
            raise SynthesisError(str(exc)) from exc

        targets = pitch_targets or PitchTargets(
            low_hz=F_LOW_HZ, high_hz=F_HIGH_HZ
        )

        try:
            plan = self.stress_service.plan(normalized_text, bpm=float(bpm))
        except TypeError:
            plan = self.stress_service.plan(normalized_text)  # custom service without bpm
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
        onsets = syllable_onsets_ms(syllable_count, bpm=float(bpm))
        segments = [
            dataclass_replace(segment, onset_ms=onset)
            for segment, onset in zip(plan.syllables, onsets)
        ]
        plan = SyllablePlan(
            text=normalized_text, words=plan.words, syllables=tuple(segments), bpm=float(bpm)
        )

        kokoro_voice: str | None = None
        soulx_prompt_id: str | None = None
        samples: np.ndarray | None = None
        if self.engine == "soulx":
            soulx_result = _render_soulx_samples(
                normalized_text,
                plan,
                targets,
                syllable_count,
                onsets,
                f0_values,
                bpm=float(bpm),
                renderer=self.renderer,
            )
            if soulx_result is not None:
                samples, soulx_prompt_id = soulx_result
        if samples is None:
            # Base speech is the expensive step (Kokoro model inference) and is
            # deterministic for identical text, so synthesize it exactly once and
            # only retry span extraction/rendering below.
            base_speech, kokoro_voice = self._synthesize_base_speech(normalized_text, targets)

            # attempt 0: phoneme vowel-aware stretch; attempt 1: energy alignment
            # + uniform stretch; attempt 2: phoneme alignment + uniform stretch
            # at a gentler fill (less extreme stretching).
            attempts = [
                {"force_energy_alignment": False, "vowel_aware": True, "fill_ratio": LEGATO_FILL_RATIO},
                {"force_energy_alignment": True, "vowel_aware": False, "fill_ratio": LEGATO_FILL_RATIO},
                {"force_energy_alignment": False, "vowel_aware": False, "fill_ratio": 0.85},
            ]
            last_error: SynthesisError | None = None
            for attempt, cfg in enumerate(attempts):
                try:
                    samples = _render_intoned_samples(
                        base_speech,
                        plan,
                        onsets,
                        f0_values,
                        bpm=float(bpm),
                        **cfg,
                    )
                    verify_rendered_phrase(
                        samples=samples,
                        sample_rate=_SYNTHESIS_SAMPLE_RATE_HZ,
                        syllable_count=syllable_count,
                        syllable_onsets_ms=onsets,
                        reference_f0_hz=f0_values,
                        pitch_targets=targets,
                        bpm=float(bpm),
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
            bpm=float(bpm),
            kokoro_voice=kokoro_voice,
            soulx_prompt_id=soulx_prompt_id,
        )

    def _synthesize_base_speech(
        self, text: str, targets: PitchTargets | None = None
    ) -> tuple[SynthesizedSpeech, str | None]:
        voice: str | None = None
        if targets is not None:
            voice_for = getattr(self.tts, "voice_for_targets", None)
            if callable(voice_for):
                try:
                    voice = str(voice_for(targets.low_hz, targets.high_hz))
                except Exception:  # noqa: BLE001 - selection must not sink synthesis
                    voice = None
            if voice is None:
                try:
                    from ..tts_base.tts_base import select_kokoro_voice

                    voice = select_kokoro_voice(targets.low_hz, targets.high_hz)
                except Exception:  # noqa: BLE001
                    voice = None
            if voice is not None:
                try:
                    from ..tts_base.tts_base import pitch_shift_semitones

                    logger.info(
                        "intoned synthesis voice=%s low_hz=%.1f shift_st=%.2f",
                        voice,
                        targets.low_hz,
                        pitch_shift_semitones(targets.low_hz, voice),
                    )
                except Exception:  # noqa: BLE001
                    pass
        try:
            params = inspect.signature(self.tts.synthesize).parameters
            if voice is not None and "voice" in params:
                speech = self.tts.synthesize(text, voice=voice)
            else:
                speech = self.tts.synthesize(text)
                voice = voice if voice is not None else getattr(self.tts, "voice", None)
        except TtsUnavailableError as exc:
            raise SynthesisDependencyError(str(exc)) from exc
        except SynthesisDependencyError:
            raise
        except Exception as exc:
            raise SynthesisError("Base speech synthesis failed.") from exc

        if speech.samples is None:
            raise SynthesisError("Base speech synthesis produced no samples.")
        return speech, (str(voice) if voice else None)


def _resolve_soulx_prompt_id(targets: PitchTargets) -> str:
    """Resolve the SoulX clinician prompt id for ``targets``.

    ``SOULX_PROMPT_ID`` (when set to a non-``auto`` value) wins verbatim;
    otherwise the pitch-tiered auto-selection from ``select_soulx_prompt``
    picks the closest clinician prompt tier.  A failure to resolve the
    prompt id must never sink a render, so it degrades to ``auto`` (which the
    renderer-side selection treats as pitch-tiered).
    """

    prompt_id = os.environ.get("SOULX_PROMPT_ID", "auto")
    try:
        resolved = select_soulx_prompt(targets, prompt_id or None)
    except Exception:  # noqa: BLE001 - prompt selection must not sink synthesis
        resolved = "auto"
    return str(resolved) if resolved else "auto"


def _render_soulx_samples(
    normalized_text: str,
    plan: SyllablePlan,
    targets: PitchTargets,
    syllable_count: int,
    onsets: list[float],
    f0_values: list[float],
    *,
    bpm: float,
    renderer: IntonedRenderer | None,
) -> tuple[np.ndarray, str] | None:
    """Render one phrase via the SoulX engine and pass it through the shared gate.

    The SoulX branch swaps in *before* any Kokoro/Praat work: the score
    metadata is built from the plan, the sidecar renders a 24 kHz WAV, and the
    result is resampled to the 16 kHz contract, trimmed/padded to exactly N
    beats, and loudness-normalized before ``verify_rendered_phrase``.  On any
    SoulX failure, ``SOULX_FALLBACK_TO_KOKORO`` (default ``false``) controls
    whether the caller falls through to the Kokoro path.
    """

    active_renderer = renderer or get_intoned_renderer()
    prompt_id = _resolve_soulx_prompt_id(targets)
    seed = derive_deterministic_seed(normalized_text, bpm, targets)
    metadata = build_soulx_metadata(plan, targets, bpm)
    control = os.environ.get("SOULX_CONTROL", "melody") or "melody"
    try:
        cfg = float(os.environ.get("SOULX_CFG", "2.5") or "2.5")
    except ValueError:
        cfg = 2.5

    try:
        samples24k = active_renderer.render(
            metadata,
            prompt_id=prompt_id,
            control=control,
            seed=seed,
            cfg=cfg,
        )
    except SoulXDependencyError as exc:
        if os.environ.get("SOULX_FALLBACK_TO_KOKORO", "").strip().lower() == "true":
            logger.warning(
                "soulx dependency failure; falling back to kokoro: %s", exc
            )
            return None
        raise SynthesisDependencyError(str(exc)) from exc
    except SoulXRenderError as exc:
        if os.environ.get("SOULX_FALLBACK_TO_KOKORO", "").strip().lower() == "true":
            logger.warning("soulx render failure; falling back to kokoro: %s", exc)
            return None
        raise SynthesisError(str(exc)) from exc

    samples = resample_to_sample_rate(samples24k, SOULX_SAMPLE_RATE_HZ, AUDIO_SAMPLE_RATE_HZ)
    samples = fit_exact_beats(samples, syllable_count, bpm, fade_ms=10)
    samples = normalize_loudness(samples)
    verify_rendered_phrase(
        samples=samples,
        sample_rate=AUDIO_SAMPLE_RATE_HZ,
        syllable_count=syllable_count,
        syllable_onsets_ms=onsets,
        reference_f0_hz=f0_values,
        pitch_targets=targets,
        bpm=bpm,
    )
    return samples, prompt_id


def fit_exact_beats(
    samples: np.ndarray,
    syllable_count: int,
    bpm: float,
    fade_ms: float = 10,
) -> np.ndarray:
    """Trim/pad ``samples`` to exactly ``N * beat_s`` at 16 kHz.

    ``beat_ms`` uses ``T_BEAT_MS`` when ``bpm == 55`` and
    ``beat_ms_for_bpm(bpm)`` otherwise (matching the verifier's duration math),
    so the output duration is exactly ``N`` beats.  A raised-cosine micro-fade
    (``fade_ms``, clamped to 5-15 ms) is applied to any *trimmed* boundary to
    avoid clicks when a trailing syllable is still decaying.
    """

    array = np.asarray(samples, dtype=np.float64).reshape(-1)
    if syllable_count <= 0:
        raise SynthesisError("Cannot fit beats for zero syllables.")
    try:
        beat_ms = float(T_BEAT_MS) if float(bpm) == float(BPM) else beat_ms_for_bpm(bpm)
    except ValueError as exc:
        raise SynthesisError(str(exc)) from exc
    beat_s = beat_ms / 1000.0
    target_count = max(1, round(syllable_count * beat_s * _SYNTHESIS_SAMPLE_RATE_HZ))

    trimmed = False
    if array.size > target_count:
        array = array[:target_count].copy()
        trimmed = True
    elif array.size < target_count:
        array = np.pad(array, (0, target_count - array.size))

    if trimmed:
        fade = max(1, round(float(np.clip(fade_ms, 5.0, 15.0)) / 1000.0 * _SYNTHESIS_SAMPLE_RATE_HZ))
        fade = min(fade, array.size)
        if fade > 1:
            window = 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fade))
            array[-fade:] *= window
    return array


def normalize_loudness(samples: np.ndarray) -> np.ndarray:
    """Scale toward a fixed RMS reference so SoulX and Kokoro volumes match.

    A single linear gain drives the whole buffer toward ``_RMS_REFERENCE``
    (0.18), capped so the peak never exceeds full scale.  Silence is never
    amplified (a silent/effectively silent buffer is returned unchanged).
    """

    array = np.asarray(samples, dtype=np.float64).reshape(-1)
    if array.size == 0:
        return array.copy()
    peak = float(np.max(np.abs(array)))
    if peak <= SILENCE_ABSOLUTE_FLOOR:
        return array.copy()
    rms = float(np.sqrt(np.mean(array * array)))
    if rms <= SILENCE_ABSOLUTE_FLOOR:
        return array.copy()
    gain = _RMS_REFERENCE / rms
    peak_after = peak * gain
    if peak_after > 0.98:
        gain *= 0.98 / peak_after
    return array * gain


def _render_intoned_samples(
    base_speech: SynthesizedSpeech,
    plan: SyllablePlan,
    onsets: list[float],
    f0_values: list[float],
    force_energy_alignment: bool = False,
    bpm: float = BPM,
    vowel_aware: bool = True,
    fill_ratio: float = LEGATO_FILL_RATIO,
) -> np.ndarray:
    """Render legato syllables onto an exact N-beat grid at ``bpm``."""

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
    vowel_spans: list[tuple[int, int]] | None = None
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
        if alignment_spans is not None and vowel_aware:
            vowel_spans = _extract_vowel_spans_from_phoneme_alignments(
                base_speech,
                source_rate=source_rate,
                target_rate=sample_rate,
                syllable_count=syllable_count,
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
    try:
        beat_ms = float(T_BEAT_MS) if float(bpm) == float(BPM) else beat_ms_for_bpm(bpm)
    except ValueError as exc:
        raise SynthesisError(str(exc)) from exc
    beat_seconds = beat_ms / 1000.0
    total_ms = syllable_count * beat_ms
    total_samples = max(1, round((total_ms / 1000.0) * sr_float))
    rendered = np.zeros(total_samples, dtype=np.float64)
    slot_onsets = [round((onset_ms / 1000.0) * sr_float) for onset_ms in onsets]
    slot_ends = slot_onsets[1:] + [total_samples]

    processed_list: list[np.ndarray] = []
    placements: list[tuple[int, int]] = []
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
        trim_start_rel, trim_end_rel = _active_bounds(raw_segment)
        segment = _trim_silence(raw_segment, sample_rate)
        if segment.size == 0:
            raise SynthesisError(f"Syllable {index} has no voiced/renderable audio after alignment.")

        available_seconds = available_samples / sr_float
        target_duration = max(
            MIN_SYLLABLE_ACTIVE_SECONDS, min(available_seconds, beat_seconds * float(fill_ratio))
        )
        # Vowel nucleus span relative to the trimmed segment, when known.
        vowel_span_seconds: tuple[float, float] | None = None
        if vowel_spans is not None and index < len(vowel_spans):
            v_start, v_end = vowel_spans[index]
            rel_start = (v_start - span_start - trim_start_rel) / sr_float
            rel_end = (v_end - span_start - trim_start_rel) / sr_float
            seg_dur = segment.size / sr_float
            rel_start = max(0.0, min(rel_start, seg_dur))
            rel_end = max(rel_start, min(rel_end, seg_dur))
            if rel_end > rel_start:
                vowel_span_seconds = (rel_start, rel_end)
            _ = trim_end_rel
        processed = render_retargeted_syllable(
            segment,
            sample_rate=sample_rate,
            target_f0_hz=float(target_f0),
            max_duration_seconds=target_duration,
            target_duration_seconds=target_duration,
            previous_f0_hz=(float(f0_values[index - 1]) if index > 0 else None),
            vowel_span_seconds=vowel_span_seconds,
        )
        if processed.size == 0:
            raise SynthesisError(f"Syllable {index} rendered no samples.")
        if processed.size > available_samples:
            raise SynthesisError(
                f"Syllable {index} could not fit inside one beat without overlapping; refusing truncated output."
            )
        processed_list.append(processed)
        placements.append((slot_start, slot_start + processed.size))

    # Smooth RMS matching toward the median syllable RMS (capped gains), so
    # soft unstressed syllables do not jump relative to stressed ones.
    if len(processed_list) > 1:
        rms_values = [
            float(np.sqrt(np.mean(p * p))) if p.size else 0.0 for p in processed_list
        ]
        positive = sorted(r for r in rms_values if r > 1e-9)
        if positive:
            median_rms = positive[len(positive) // 2]
            adjusted: list[np.ndarray] = []
            for proc, rms in zip(processed_list, rms_values):
                if rms > 1e-9 and median_rms > 1e-9:
                    gain = float(np.clip(median_rms / rms, 0.5, 2.0))
                    pk = float(np.max(np.abs(proc))) * gain
                    if pk > 0.98:
                        gain *= 0.98 / pk
                    adjusted.append(proc * gain)
                else:
                    adjusted.append(proc)
            processed_list = adjusted
            placements = [(s, s + p.size) for (s, _), p in zip(placements, processed_list)]

    for (slot_start, placement_end), processed in zip(placements, processed_list):
        rendered[slot_start:placement_end] = processed

    # Raised-cosine (Hann) fades at the *actual active* syllable boundaries:
    # tail of syllable i and (shorter) head of syllable i+1, preserving the
    # beat onsets themselves.
    for i in range(syllable_count - 1):
        prev_end = placements[i][1]
        next_start = placements[i + 1][0]
        fade_out = min(prev_end - placements[i][0], max(1, int(CROSS_FADE_MS * sample_rate / 1000.0)))
        if fade_out > 1:
            window = 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fade_out))
            rendered[prev_end - fade_out : prev_end] *= window
        fade_in = min(
            placements[i + 1][1] - next_start,
            max(1, int(CROSS_FADE_IN_MS * sample_rate / 1000.0)),
        )
        if fade_in > 1:
            window = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_in))
            rendered[next_start : next_start + fade_in] *= window
    _ = END_OF_SYLLABLE_GAP_SECONDS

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
    *,
    target_duration_seconds: float | None = None,
    previous_f0_hz: float | None = None,
    vowel_span_seconds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Pitch-retarget one syllable with legato time-stretching.

    Desired duration is ``target_duration_seconds`` when given, else
    ``max_duration_seconds`` (fill the available slot), else unchanged.
    With ``vowel_span_seconds`` only the vowel nucleus is stretched
    (consonants capped at ``MAX_CONSONANT_STRETCH_RATIO``, vowel capped at
    ``MAX_VOWEL_STRETCH_RATIO``); otherwise the whole syllable is stretched
    uniformly. Over-long syllables are compressed to fit.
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

    # Desired active duration: explicit target wins, else fill max slot.
    desired_duration: float | None = None
    if target_duration_seconds is not None:
        desired_duration = max(0.001, float(target_duration_seconds))
        if max_duration_seconds is not None:
            desired_duration = min(desired_duration, max(0.001, float(max_duration_seconds)))
    elif max_duration_seconds is not None:
        desired_duration = max(0.001, float(max_duration_seconds))

    try:
        sound = parselmouth.Sound(samples, sampling_frequency=float(sample_rate), start_time=0.0)
        original_duration = float(sound.duration)
        if desired_duration is not None and original_duration > 0.0:
            if original_duration > desired_duration:
                # Compress (uniform) to fit the slot.
                sound = call(
                    sound,
                    "Lengthen (overlap-add)",
                    PITCH_FLOOR_HZ,
                    PITCH_CEILING_HZ,
                    desired_duration / original_duration,
                )
                if float(sound.duration) > desired_duration:
                    sound = call(
                        sound,
                        "Lengthen (overlap-add)",
                        PITCH_FLOOR_HZ,
                        PITCH_CEILING_HZ,
                        max(0.01, (desired_duration / float(sound.duration)) * 0.98),
                    )
            elif original_duration < desired_duration:
                sound = _praat_stretch_to_duration(
                    sound,
                    samples,
                    sample_rate,
                    desired_duration,
                    vowel_span_seconds,
                    parselmouth,
                    call,
                )

        sound = _praat_retarget_shaped_f0(sound, target_f0_hz, call, previous_f0_hz=previous_f0_hz)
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


def _praat_lengthen(sound: Any, factor: float, call: Any) -> Any:
    if factor == 1.0 or float(sound.duration) <= 0.0:
        return sound
    return call(
        sound,
        "Lengthen (overlap-add)",
        PITCH_FLOOR_HZ,
        PITCH_CEILING_HZ,
        float(factor),
    )


def _praat_stretch_to_duration(
    sound: Any,
    samples: np.ndarray,
    sample_rate: int,
    desired_duration: float,
    vowel_span_seconds: tuple[float, float] | None,
    parselmouth: Any,
    call: Any,
) -> Any:
    """Stretch a Praat Sound to ``desired_duration`` (vowel-aware if given)."""

    original_duration = float(sound.duration)
    if original_duration <= 0.0 or desired_duration <= original_duration:
        return sound
    # Vowel-aware path: stretch only the nucleus, consonants near-natural.
    if vowel_span_seconds is not None:
        vs, ve = float(vowel_span_seconds[0]), float(vowel_span_seconds[1])
        if 0.0 <= vs < ve <= original_duration + 0.05 and (ve - vs) >= 0.02:
            s_idx = max(0, min(samples.size, round(vs * sample_rate)))
            e_idx = max(s_idx, min(samples.size, round(ve * sample_rate)))
            onset = samples[:s_idx]
            vowel = samples[s_idx:e_idx]
            coda = samples[e_idx:]
            consonant_dur = (onset.size + coda.size) / float(sample_rate)
            vowel_dur = vowel.size / float(sample_rate)
            if vowel_dur > 0.0:
                cons_factor = 1.15 if consonant_dur > 0.0 else 1.0
                cons_factor = min(cons_factor, MAX_CONSONANT_STRETCH_RATIO)
                vowel_needed = desired_duration - consonant_dur * cons_factor
                vowel_factor = vowel_needed / vowel_dur if vowel_needed > 0 else 1.0
                vowel_factor = float(np.clip(vowel_factor, 1.0, MAX_VOWEL_STRETCH_RATIO))
                parts: list[np.ndarray] = []
                for part, factor in (
                    (onset, cons_factor),
                    (vowel, vowel_factor),
                    (coda, cons_factor),
                ):
                    if part.size == 0:
                        continue
                    ps = parselmouth.Sound(
                        part, sampling_frequency=float(sample_rate), start_time=0.0
                    )
                    ps = _praat_lengthen(ps, factor, call)
                    parts.append(
                        np.asarray(ps.values, dtype=np.float64).reshape(ps.values.shape[0], -1)[0].copy()
                    )
                joined = _join_with_crossfade(parts, sample_rate)
                if joined.size > 0:
                    return parselmouth.Sound(
                        joined, sampling_frequency=float(sample_rate), start_time=0.0
                    )
    # Uniform fallback, capped to limit metallic artifacts.
    factor = float(np.clip(desired_duration / original_duration, 1.0, MAX_VOWEL_STRETCH_RATIO))
    return _praat_lengthen(sound, factor, call)


def _join_with_crossfade(parts: list[np.ndarray], sample_rate: int) -> np.ndarray:
    """Concatenate stretched parts with a short Hann cross-fade at joins."""

    if not parts:
        return np.zeros(0, dtype=np.float64)
    if len(parts) == 1:
        return parts[0].copy()
    fade = max(1, min(120, int(0.005 * sample_rate)))
    joined = parts[0].copy()
    window_out = 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fade))
    window_in = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade))
    for part in parts[1:]:
        if joined.size >= fade and part.size >= fade:
            overlap = joined[-fade:] * window_out + part[:fade] * window_in
            joined = np.concatenate([joined[:-fade], overlap, part[fade:]])
        else:
            joined = np.concatenate([joined, part])
    return joined


def _praat_retarget_shaped_f0(
    sound: Any,
    target_f0_hz: float,
    call: Any,
    previous_f0_hz: float | None = None,
) -> Any:
    """Shaped PitchTier: glide onto target, steady state centred on target.

    First ~60 ms ramps from the previous syllable pitch (or -50 cents for
    phrase-initial) onto ``target_f0_hz``; steady state adds only +-8 cents
    slow micro-variation, well inside the 50-cent verification tolerance.
    """

    duration = float(sound.duration)
    if duration <= 0.0:
        raise SynthesisError("Cannot retarget an empty Praat sound.")
    target = float(target_f0_hz)
    epsilon = min(0.01, max(0.001, duration / 4.0))
    end_time = max(epsilon, duration - epsilon)
    glide = min(ONSET_GLIDE_MS / 1000.0, max(0.0, (duration - 2 * epsilon) / 3.0))
    if previous_f0_hz is not None and np.isfinite(previous_f0_hz) and previous_f0_hz > 0:
        start_hz = float(previous_f0_hz)
    else:
        start_hz = target * (2.0 ** (-50.0 / 1200.0))
    def _clamp_hz(hz: float) -> float:
        return float(np.clip(hz, PITCH_FLOOR_HZ * 0.9, PITCH_CEILING_HZ))

    points: list[tuple[float, float]] = [(epsilon, _clamp_hz(start_hz))]
    glide_end = epsilon + glide
    if glide_end < end_time:
        points.append((glide_end, target))
        if duration > 0.5:
            points.append((duration * 0.4, _clamp_hz(target * (2.0 ** (MICRO_VARIATION_CENTS / 1200.0)))))
            points.append((duration * 0.7, _clamp_hz(target * (2.0 ** (-MICRO_VARIATION_CENTS / 1200.0)))))
    points.append((end_time, target))
    # Ensure strictly increasing times.
    deduped: list[tuple[float, float]] = []
    for t, hz in points:
        if deduped and t <= deduped[-1][0]:
            continue
        deduped.append((t, hz))
    if not deduped:
        deduped = [(epsilon, target)]

    manipulation = call(sound, "To Manipulation", 0.01, PITCH_FLOOR_HZ, PITCH_CEILING_HZ)
    pitch_tier = call(manipulation, "Extract pitch tier")
    call(pitch_tier, "Remove points between", 0.0, duration)
    for t, hz in deduped:
        call(pitch_tier, "Add point", float(t), float(hz))
    call([pitch_tier, manipulation], "Replace pitch tier")
    return call(manipulation, "Get resynthesis (overlap-add)")


def _praat_retarget_constant_f0(sound: Any, target_f0_hz: float, call: Any) -> Any:
    """Backwards-compatible alias: constant target via the shaped contour."""

    return _praat_retarget_shaped_f0(sound, target_f0_hz, call, previous_f0_hz=None)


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


def _vowel_groups_from_alignments(
    base_speech: SynthesizedSpeech, source_rate: int, target_rate: int
) -> list[list[int]] | None:
    """Parse phoneme alignments into vowel-nucleus groups at target rate."""

    raw_alignments = base_speech.phoneme_alignments or ()
    if not raw_alignments or source_rate <= 0 or target_rate <= 0:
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
        start_source = _object_int(raw.get("start_sample", cursor_source), cursor_source)
        end_source = _object_int(
            raw.get("end_sample", start_source + num_samples), start_source + num_samples
        )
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
    return vowel_groups


def _extract_vowel_spans_from_phoneme_alignments(
    base_speech: SynthesizedSpeech,
    *,
    source_rate: int,
    target_rate: int,
    syllable_count: int,
) -> list[tuple[int, int]] | None:
    """Vowel-nucleus spans (target-rate samples) proving N syllables."""

    groups = _vowel_groups_from_alignments(base_speech, source_rate, target_rate)
    if groups is None or len(groups) != syllable_count:
        return None
    spans = [(int(s), int(e)) for s, e in groups if e > s]
    return spans if len(spans) == syllable_count else None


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

    if sample_count <= 0:
        return None
    vowel_groups = _vowel_groups_from_alignments(base_speech, source_rate, target_rate)
    if vowel_groups is None or len(vowel_groups) != syllable_count:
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


def _active_bounds(samples: np.ndarray) -> tuple[int, int]:
    """Active [start,end) bounds using the same rule as ``_trim_silence``."""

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


def _f0_frames_in_window(
    sound: Any, start_seconds: float, end_seconds: float
) -> list[tuple[float, float]]:
    """Voiced (time, Hz) frames in a window via Praat pitch analysis."""

    pitch = sound.to_pitch_ac(
        time_step=0.01,
        pitch_floor=PITCH_FLOOR_HZ,
        pitch_ceiling=PITCH_CEILING_HZ,
    )
    frames = pitch.get_number_of_frames()
    result: list[tuple[float, float]] = []
    for frame_number in range(1, frames + 1):
        frame_time = float(pitch.get_time_from_frame_number(frame_number))
        if frame_time < start_seconds - 1e-6 or frame_time >= end_seconds - 1e-6:
            continue
        value = pitch.get_value_at_time(frame_time)
        if value is None:
            continue
        frequency = float(value)
        if frequency > 0.0 and np.isfinite(frequency):
            result.append((frame_time, frequency))
    return result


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
    bpm: float = BPM,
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

    try:
        beat_ms = float(T_BEAT_MS) if float(bpm) == float(BPM) else beat_ms_for_bpm(bpm)
    except ValueError as exc:
        raise SynthesisError(str(exc)) from exc
    beat_seconds = beat_ms / 1000.0
    expected_onsets = [round(i * beat_ms, 1) for i in range(syllable_count)]
    for index, onset_ms in enumerate(syllable_onsets_ms):
        if abs(float(onset_ms) - expected_onsets[index]) > 0.05:
            raise SynthesisError(f"Syllable {index} onset {onset_ms} ms is not on the required beat grid.")
        if index > 0 and float(onset_ms) <= float(syllable_onsets_ms[index - 1]):
            raise SynthesisError("Syllable onsets are not strictly ordered; overlap would occur.")
        spacing = (
            float(onset_ms) - float(syllable_onsets_ms[index - 1])
            if index > 0
            else beat_ms
        )
        # Onsets are rounded to 0.1 ms, so consecutive spacing can deviate
        # by up to ~0.1 ms from the exact beat at non-55 tempos.
        if index > 0 and abs(spacing - beat_ms) > 0.15:
            raise SynthesisError(f"Syllable {index} onset spacing {spacing} ms is not one beat.")

    expected_duration = syllable_count * beat_seconds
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
        end_seconds = start_seconds + beat_seconds
        slot_start = round(start_seconds * sample_rate)
        slot_end = min(rendered.size, round(end_seconds * sample_rate))
        slot = rendered[slot_start:slot_end]
        if slot.size == 0 or float(np.max(np.abs(slot))) <= SILENCE_ABSOLUTE_FLOOR:
            raise SynthesisError(f"Rendered syllable {index} slot contains no speech.")

        frames = _f0_frames_in_window(sound, start_seconds, end_seconds)
        f0_values = [value for _, value in frames]
        if not f0_values:
            raise SynthesisError(f"Rendered syllable {index} has no measurable voiced F0.")
        # Voiced coverage: frames are ~10 ms apart; require a legato-like
        # minimum so choppy/short renders are flagged.
        expected_frames = max(1.0, beat_seconds / 0.01)
        voiced_coverage = len(f0_values) / expected_frames
        if voiced_coverage < _MIN_VOICED_COVERAGE:
            raise SynthesisError(
                f"Rendered syllable {index} voiced coverage {voiced_coverage:.2f} "
                f"below legato minimum {_MIN_VOICED_COVERAGE:.2f}."
            )
        target = float(reference_f0_hz[index])
        allowed = {pitch_targets.low_hz, pitch_targets.high_hz} if pitch_targets else {F_LOW_HZ, F_HIGH_HZ}
        if not (math.isfinite(target) and PITCH_FLOOR_HZ <= target <= PITCH_CEILING_HZ):
            raise SynthesisError(f"Rendered syllable {index} has invalid target F0 {target}.")
        if target not in allowed:
            raise SynthesisError(
                f"Rendered syllable {index} target F0 {target} is not in the allowed melody set."
            )

        # Strengthened verification: steady-state core (excluding the onset
        # glide / offset edges) must have median within +-35 cents and at
        # least 70% of core voiced frames within the cents tolerance.
        trim = min(_VERIFY_CORE_TRIM_SECONDS, beat_seconds * 0.2)
        core = [v for t, v in frames if start_seconds + trim <= t < end_seconds - trim]
        core_values = core if core else f0_values
        sorted_core = sorted(core_values)
        median_hz = sorted_core[len(sorted_core) // 2]
        if abs(_cents_difference(median_hz, target)) > _F0_MEDIAN_TOLERANCE_CENTS:
            raise SynthesisError(
                f"Intoned F0 verification failed for syllable {index}: median {median_hz} Hz, "
                f"expected {target} Hz (>{_F0_MEDIAN_TOLERANCE_CENTS} cents off)."
            )
        near = sum(
            1 for v in core_values if abs(_cents_difference(v, target)) <= f0_tolerance_cents
        )
        if near / len(core_values) < _MIN_CORE_F0_COVERAGE:
            raise SynthesisError(
                f"Intoned F0 verification failed for syllable {index}: only "
                f"{near}/{len(core_values)} core frames within {f0_tolerance_cents} cents of {target} Hz."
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
    *,
    bpm: float = BPM,
) -> IntonedPhraseAudio:
    """Synthesize (and internally verify) the intoned reference audio for ``text``."""

    return IntonedSynthesisService(tts=tts, stress_service=stress_service).synthesize(
        text, phrase_id, bpm=bpm
    )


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
