"""Intoned phrase synthesis: SoulX-Singer 2-note pitch contour rendering.

Implements FR-PHR-03 synthesis steps:

1. Syllabify words + assign lexical stress (via :mod:`.syllable_stress`).
2. Build a syllable/stress plan and derive per-syllable low/high melody targets
   (default ``F_LOW_HZ`` / ``F_HIGH_HZ``; optional calibrated ``PitchTargets``
   per phrase).
3. Space syllable onsets exactly one per beat (``bpm`` parameterized, default
   55 BPM; onset i = i * 60000/bpm ms).
4. Build SoulX score metadata from the plan and render the phrase with the
   SoulX-Singer sidecar (24 kHz), then resample to the shared 16 kHz contract.
5. Fit the rendered audio to exactly N beats (raised-cosine fade on any trim),
   then loudness-normalize to a consistent target RMS.
6. Verify F0 + timing against the rendered output, then encode a mono 16-bit
   PCM WAV and upload it to storage.

No SLP syllable/stress override and no external STT or pronunciation APIs.
Vocal calibration is optional: callers may pass calibrated ``PitchTargets`` to
``synthesize``; when omitted, the default ``F_LOW_HZ``/``F_HIGH_HZ`` targets are
used.  This renderer operates in memory.
"""

from __future__ import annotations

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
from ..vocal_calibration.comfortable_pitch import PitchTargets

_SYNTHESIS_SAMPLE_RATE_HZ: int = AUDIO_SAMPLE_RATE_HZ
_F0_TOLERANCE_CENTS: float = 50.0
_F0_MEDIAN_TOLERANCE_CENTS: float = 35.0
_MIN_CORE_F0_COVERAGE: float = 0.70
_MIN_VOICED_COVERAGE: float = 0.20
_VERIFY_CORE_TRIM_SECONDS: float = 0.08

_RENDER_RETRY_SEED_OFFSETS: tuple[int, ...] = (0, 4, 8)
"""Deterministic seed offsets tried in order on F0 verification failure.

The canonical seed (offset 0) is always attempted first.  SoulX-Singer can
occasionally produce an octave-low/subharmonic syllable for a particular
seed/prompt combination (e.g. "I want water" at 55 BPM with clinician_mid), so
two alternate deterministic seeds are retried before the render is rejected.
"""
_SEED_MODULUS: int = 2**31

PITCH_FLOOR_HZ: float = 60.0
PITCH_CEILING_HZ: float = 500.0
SILENCE_ABSOLUTE_FLOOR: float = 1e-4

_RMS_REFERENCE: float = 0.18
"""Target RMS that SoulX output is scaled toward for consistent loudness."""


class SynthesisError(RuntimeError):
    """Base error for intoned synthesis failures (mapped to a safe API error)."""


class SynthesisDependencyError(SynthesisError):
    """Raised when a required synthesis dependency (SoulX engine, score, or verifier) is missing."""


class SynthesisF0VerificationError(SynthesisError):
    """Rendered output failed the F0 pitch-accuracy gate (may be stochastic)."""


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
        stress_service: SyllableStressService | None = None,
        *,
        renderer: IntonedRenderer | None = None,
    ) -> None:
        self.stress_service = stress_service or SyllableStressService()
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

        samples, soulx_prompt_id = _render_soulx_samples(
            normalized_text,
            plan,
            targets,
            syllable_count,
            onsets,
            f0_values,
            bpm=float(bpm),
            renderer=self.renderer,
        )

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
            soulx_prompt_id=soulx_prompt_id,
        )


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


def _render_and_verify_attempt(
    *,
    active_renderer: IntonedRenderer,
    metadata: dict,
    prompt_id: str,
    control: str,
    seed: int,
    cfg: float,
    syllable_count: int,
    onsets: list[float],
    f0_values: list[float],
    targets: PitchTargets,
    bpm: float,
) -> np.ndarray:
    """Render one attempt with ``seed`` and run the full post-process + gate."""

    try:
        samples24k = active_renderer.render(
            metadata,
            prompt_id=prompt_id,
            control=control,
            seed=seed,
            cfg=cfg,
        )
    except SoulXDependencyError as exc:
        raise SynthesisDependencyError(str(exc)) from exc
    except SoulXRenderError as exc:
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
    return samples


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
) -> tuple[np.ndarray, str]:
    """Render one phrase via the SoulX engine and pass it through the shared gate.

    The score metadata is built from the plan, the sidecar renders a 24 kHz WAV,
    and the result is resampled to the 16 kHz contract, trimmed/padded to exactly
    N beats, and loudness-normalized before ``verify_rendered_phrase``.

    A stochastic F0 verification failure (e.g. one octave-low syllable) retries
    once per alternate deterministic seed before failing; the first successful
    render is returned and the prompt id stays unchanged.
    """

    active_renderer = renderer or get_intoned_renderer()
    prompt_id = _resolve_soulx_prompt_id(targets)
    base_seed = derive_deterministic_seed(normalized_text, bpm, targets)
    metadata = build_soulx_metadata(plan, targets, bpm)
    control = os.environ.get("SOULX_CONTROL", "melody") or "melody"
    try:
        cfg = float(os.environ.get("SOULX_CFG", "2.5") or "2.5")
    except ValueError:
        cfg = 2.5

    last_attempt = len(_RENDER_RETRY_SEED_OFFSETS) - 1
    for attempt, offset in enumerate(_RENDER_RETRY_SEED_OFFSETS):
        seed = (base_seed + offset) % _SEED_MODULUS
        try:
            samples = _render_and_verify_attempt(
                active_renderer=active_renderer,
                metadata=metadata,
                prompt_id=prompt_id,
                control=control,
                seed=seed,
                cfg=cfg,
                syllable_count=syllable_count,
                onsets=onsets,
                f0_values=f0_values,
                targets=targets,
                bpm=bpm,
            )
        except SynthesisF0VerificationError as exc:
            if attempt == last_attempt:
                raise
            logger.warning(
                "soulx render attempt %d/%d failed F0 verification "
                "(prompt=%s seed=%d): %s; retrying with next deterministic seed",
                attempt + 1,
                last_attempt + 1,
                prompt_id,
                seed,
                exc,
            )
            continue
        if attempt > 0:
            logger.info(
                "soulx render passed on retry attempt %d/%d (prompt=%s seed=%d)",
                attempt + 1,
                last_attempt + 1,
                prompt_id,
                seed,
            )
        return samples, prompt_id

    raise SynthesisError("Intoned synthesis failed after all render attempts.")  # pragma: no cover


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
    """Scale toward a fixed RMS reference to normalize SoulX output to a consistent target RMS.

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


def _f0_frames_in_window(
    sound: Any, start_seconds: float, end_seconds: float
) -> list[tuple[float, float]]:
    """Voiced (time, Hz) frames in a window via pitch analysis."""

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
    """Estimate median voiced F0 (Hz) within a time window."""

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
        raise SynthesisDependencyError("parselmouth is required to verify rendered F0.") from exc

    sound = parselmouth.Sound(rendered, sampling_frequency=float(sample_rate), start_time=0.0)
    for index, onset_ms in enumerate(syllable_onsets_ms):
        start_seconds = float(onset_ms) / 1000.0
        end_seconds = start_seconds + beat_seconds
        slot_start = round(start_seconds * sample_rate)
        slot_end = min(rendered.size, round(end_seconds * sample_rate))
        slot = rendered[slot_start:slot_end]
        if slot.size == 0 or float(np.max(np.abs(slot))) <= SILENCE_ABSOLUTE_FLOOR:
            raise SynthesisF0VerificationError(f"Rendered syllable {index} slot contains no speech.")

        frames = _f0_frames_in_window(sound, start_seconds, end_seconds)
        f0_values = [value for _, value in frames]
        if not f0_values:
            raise SynthesisF0VerificationError(f"Rendered syllable {index} has no measurable voiced F0.")
        # Voiced coverage: frames are ~10 ms apart; require a legato-like
        # minimum so choppy/short renders are flagged.
        expected_frames = max(1.0, beat_seconds / 0.01)
        voiced_coverage = len(f0_values) / expected_frames
        if voiced_coverage < _MIN_VOICED_COVERAGE:
            raise SynthesisF0VerificationError(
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
            raise SynthesisF0VerificationError(
                f"Intoned F0 verification failed for syllable {index}: median {median_hz} Hz, "
                f"expected {target} Hz (>{_F0_MEDIAN_TOLERANCE_CENTS} cents off)."
            )
        near = sum(
            1 for v in core_values if abs(_cents_difference(v, target)) <= f0_tolerance_cents
        )
        if near / len(core_values) < _MIN_CORE_F0_COVERAGE:
            raise SynthesisF0VerificationError(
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
