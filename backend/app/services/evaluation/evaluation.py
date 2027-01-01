"""Asynchronous-ready local DSP evaluation for Phase 3/4/5 attempts.

Pipeline per attempt:

1. normalize/trim actual uploaded recording to 16 kHz mono 16-bit PCM WAV;
2. load Agent 3's original intoned reference WAV (never regenerate it);
3. normalize reference to 16 kHz mono temporary WAV if needed;
4. attach *server-read* original phrase reference path + syllable onsets + F0;
5. run full gap-compensated MFCC-DTW; score aligned reference-active syllable
   windows; calculate prosody from DTW warping path and syllable onset timing;
6. Phases 3/4 only: per-syllable voiced F0 + DTW pitch accuracy;
   Phase 5 pitch remains ``None``/not gated;
7. return pure clamped 0-100 scores.  Failure raises safe
   :class:`EvaluationError`; no failure is converted to score=0/passed=true.

Phase 3/4 trim fields are the verified schedule offsets supplied by Agent 2:
remove pre-playback lead-in + 2-beat post-buffer, preserve all within-phrase
inter-syllable gaps + both repetitions + 2-beat repetition gap.  Phase 5 trims
actual response start/end only because shared contract supplies those fields;
no Phase 3/4 schedule is assumed.  If an upload is already trimmed with
active_start=0 and active_end=duration, conversion does not trim twice.
"""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from ...core.constants import T_BEAT_MS
from ..audio_normalization.audio_normalization import (
    MIN_ACTIVE_DURATION_MS,
    AudioNormalizationError,
    new_attempt_temp_directory,
    normalize_audio,
    read_normalized_wav,
    resolve_trim_window,
)
from ..f0_calibration.pitch import evaluate_pitch_phases_3_4
from ..pronunciation.pronunciation import (
    FRAME_LENGTH_SAMPLES,
    HOP_LENGTH_MS,
    SAMPLE_RATE_HZ,
    SyllableWindow,
    build_repeated_reference,
    estimate_reference_syllable_windows,
    evaluate_pronunciation_mfcc_dtw,
    should_use_repeated_reference,
)
from ..prosody.prosody import evaluate_prosody
from ..scoring.scoring import clamp_score, evaluate_phase

ATTEMPT_PHASES: Final[tuple[int, int, int]] = (3, 4, 5)
PITCH_PHASES: Final[tuple[int, int]] = (3, 4)

MIN_TOTAL_DURATION_MS: Final[float] = 200.0
MIN_SPEECH_PEAK_RMS: Final[float] = 0.0005
MIN_SPEECH_ACTIVE_FRAMES: Final[int] = 3
MIN_REFERENCE_DURATION_MS: Final[float] = 100.0
MIN_REFERENCE_SYLLABLE_PEAK: Final[float] = 1e-4


class EvaluationError(RuntimeError):
    """Safe evaluation failure; ``code`` is stable + message contains no PHI."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.safe_message = message


@dataclass(frozen=True)
class EvaluationScores:
    pronunciation_score: float
    prosody_score: float
    pitch_score: float | None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "pronunciation_score", clamp_score(self.pronunciation_score)
        )
        object.__setattr__(self, "prosody_score", clamp_score(self.prosody_score))
        if self.pitch_score is not None:
            object.__setattr__(self, "pitch_score", clamp_score(self.pitch_score))

    def as_scoring_mapping(self) -> dict[str, float | None]:
        return {
            "pronunciation": self.pronunciation_score,
            "prosody": self.prosody_score,
            "pitch": self.pitch_score,
        }


@dataclass(frozen=True)
class PhraseReferenceMetadata:
    """Server-read phrase metadata; no frontend-sent reference paths accepted."""

    reference_audio_path: str
    syllable_onsets_ms: list[float]
    reference_f0_hz: list[float]
    syllable_count: int


@dataclass(frozen=True)
class EvaluationRunResult:
    scores: EvaluationScores
    passed: bool
    diagnostics: dict[str, int | float | bool | str]


def validate_phrase_reference_metadata(metadata: PhraseReferenceMetadata) -> None:
    """Reject missing/invalid reference audio path + per-syllable metadata."""

    if not metadata.reference_audio_path or not metadata.reference_audio_path.strip():
        raise EvaluationError(
            "MISSING_REFERENCE_AUDIO", "Phrase reference audio is not ready."
        )
    n = metadata.syllable_count
    if n <= 0:
        raise EvaluationError(
            "MISSING_REFERENCE_METADATA", "Phrase has no rendered syllables."
        )
    if len(metadata.syllable_onsets_ms) != n or len(metadata.reference_f0_hz) != n:
        raise EvaluationError(
            "MISSING_REFERENCE_METADATA",
            "Phrase syllable onset/F0 metadata does not match syllable count.",
        )

    onsets = metadata.syllable_onsets_ms
    if not all(math.isfinite(value) and value >= 0 for value in onsets):
        raise EvaluationError(
            "MISSING_REFERENCE_METADATA", "Reference syllable onsets are invalid."
        )
    if onsets[0] > 1e-6 or any(
        onsets[i + 1] <= onsets[i] for i in range(len(onsets) - 1)
    ):
        raise EvaluationError(
            "MISSING_REFERENCE_METADATA", "Reference syllable onsets are not ordered."
        )
    if not all(
        math.isfinite(value) and value > 0 for value in metadata.reference_f0_hz
    ):
        raise EvaluationError(
            "MISSING_REFERENCE_METADATA", "Reference F0 metadata is invalid."
        )


def _reference_beat_ms(
    onsets: list[float] | np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
) -> float:
    """Derive reference beat spacing from onsets or a single-syllable duration."""

    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise EvaluationError(
            "MISSING_REFERENCE_METADATA", "Reference timing metadata is invalid."
        )
    reference_array = np.asarray(reference)
    values = [float(value) for value in onsets]
    if not values or not all(math.isfinite(value) for value in values):
        raise EvaluationError(
            "MISSING_REFERENCE_METADATA", "Reference timing metadata is invalid."
        )
    if len(values) >= 2:
        spacings = [
            values[index + 1] - values[index] for index in range(len(values) - 1)
        ]
        if not all(math.isfinite(value) and value > 0.0 for value in spacings):
            raise EvaluationError(
                "MISSING_REFERENCE_METADATA", "Reference timing metadata is invalid."
            )
        beat_ms = float(np.median(spacings))
    else:
        duration_ms = reference_array.size / sample_rate * 1000.0
        beat_ms = (
            duration_ms
            if math.isfinite(duration_ms) and duration_ms > 0
            else T_BEAT_MS
        )
    if not math.isfinite(beat_ms) or beat_ms <= 0.0:
        raise EvaluationError(
            "MISSING_REFERENCE_METADATA", "Reference timing metadata is invalid."
        )
    return float(beat_ms)


def evaluate_phase_scores(
    phase_number: int, scores: EvaluationScores, overridden: bool = False
) -> bool:
    if phase_number not in ATTEMPT_PHASES:
        raise EvaluationError(
            "UNSUPPORTED_PHASE", "Only Phases 3, 4, and 5 accept attempts."
        )
    return evaluate_phase(
        phase_number, scores.as_scoring_mapping(), overridden=overridden
    )


def evaluate_recorded_attempt(
    *,
    phase_number: int,
    user_samples: np.ndarray,
    reference_samples: np.ndarray,
    reference_metadata: PhraseReferenceMetadata,
    sample_rate: int = SAMPLE_RATE_HZ,
) -> EvaluationScores:
    """Evaluate already-trimmed in-memory audio (pure DSP + no persistence)."""

    if phase_number not in ATTEMPT_PHASES:
        raise EvaluationError(
            "UNSUPPORTED_PHASE", "Only Phases 3, 4, and 5 accept attempts."
        )
    if sample_rate != SAMPLE_RATE_HZ:
        raise EvaluationError("INVALID_AUDIO", "Evaluation audio must be 16 kHz mono.")
    validate_phrase_reference_metadata(reference_metadata)

    user = np.asarray(user_samples, dtype=float).reshape(-1)
    reference = np.asarray(reference_samples, dtype=float).reshape(-1)
    _reject_short_or_empty(user, sample_rate, name="user")
    _reject_short_or_empty(
        reference,
        sample_rate,
        name="reference",
        min_duration_ms=MIN_REFERENCE_DURATION_MS,
    )
    _reject_silence_or_noise(user)
    if not has_speech_activity(reference, sample_rate):
        raise EvaluationError(
            "MISSING_REFERENCE_AUDIO",
            "Reference intoned WAV contains no syllable-active speech.",
        )

    n = reference_metadata.syllable_count
    evaluation_reference = reference
    evaluation_onsets = list(reference_metadata.syllable_onsets_ms)
    evaluation_f0 = list(reference_metadata.reference_f0_hz)

    user_duration_ms = user.size / sample_rate * 1000.0
    beat_ms = _reference_beat_ms(evaluation_onsets, reference, sample_rate)
    use_repeated = should_use_repeated_reference(
        phase_number, user_duration_ms, n, beat_ms=beat_ms
    )
    if use_repeated:
        evaluation_reference, evaluation_onsets, evaluation_f0 = (
            build_repeated_reference(
                reference,
                sample_rate,
                evaluation_onsets,
                evaluation_f0,
                gap_ms=2.0 * beat_ms,
                beat_ms=beat_ms,
            )
        )

    reference_duration_ms = evaluation_reference.size / sample_rate * 1000.0
    try:
        reference_windows = estimate_reference_syllable_windows(
            evaluation_reference,
            sample_rate,
            evaluation_onsets,
            total_duration_ms=reference_duration_ms,
        )
        _ensure_reference_windows_active(
            evaluation_reference, sample_rate, reference_windows
        )
        pronunciation_eval = evaluate_pronunciation_mfcc_dtw(
            evaluation_reference,
            user,
            evaluation_onsets,
            sample_rate=sample_rate,
            reference_syllable_windows=reference_windows,
        )
        prosody_score = clamp_score(
            evaluate_prosody(
                pronunciation_eval.warping_path,
                reference_start_ms=[window.start_ms for window in reference_windows],
                hop_length_ms=HOP_LENGTH_MS,
            )
        )
        pronunciation_score = clamp_score(pronunciation_eval.score)

        pitch_score: float | None = None
        if phase_number in PITCH_PHASES:
            pitch_eval = evaluate_pitch_phases_3_4(
                phase_number,
                evaluation_reference,
                user,
                reference_windows,
                pronunciation_eval.syllable_mappings,
                evaluation_f0,
                sample_rate=sample_rate,
                octave_folding=False,
            )
            pitch_score = clamp_score(pitch_eval.score)
    except ValueError as exc:
        code = _safe_code_from_value_error(exc)
        raise EvaluationError(code, _safe_message_for_code(code)) from exc

    scores = EvaluationScores(
        pronunciation_score=pronunciation_score,
        prosody_score=prosody_score,
        pitch_score=pitch_score if phase_number in PITCH_PHASES else None,
    )
    return scores


def run_attempt_evaluation(
    *,
    phase_number: int,
    original_recording_path: Path,
    reference_wav_path: Path,
    reference_metadata: PhraseReferenceMetadata,
    active_start_ms: float,
    active_end_ms: float,
    work_directory: Path | None = None,
    original_is_already_trimmed: bool = False,
) -> EvaluationScores:
    """File-level normalization + trim + evaluation for one attempt."""

    if phase_number not in ATTEMPT_PHASES:
        raise EvaluationError(
            "UNSUPPORTED_PHASE", "Only Phases 3, 4, and 5 accept attempts."
        )
    validate_phrase_reference_metadata(reference_metadata)
    original_recording_path = Path(original_recording_path)
    reference_wav_path = Path(reference_wav_path)
    if (
        not original_recording_path.is_file()
        or original_recording_path.stat().st_size <= 0
    ):
        raise EvaluationError("EMPTY_AUDIO", "Recording is empty.")
    if not reference_wav_path.is_file() or reference_wav_path.stat().st_size <= 0:
        raise EvaluationError(
            "MISSING_REFERENCE_AUDIO", "Reference intoned WAV is missing."
        )

    own_temp = work_directory is None
    temp_root = work_directory or new_attempt_temp_directory(prefix="mit-dsp-")
    temp_root.mkdir(parents=True, exist_ok=True)
    try:
        # First validate original input + duration without evaluating anything.
        raw_probe_path = temp_root / "raw_probe.wav"
        raw_probe = _normalize(original_recording_path, raw_probe_path)
        raw_duration_ms = raw_probe.duration_ms
        if raw_duration_ms + 1e-6 < MIN_TOTAL_DURATION_MS:
            raise EvaluationError("AUDIO_TOO_SHORT", "Recording is too short.")

        if original_is_already_trimmed:
            trim_start_ms = 0.0
            trim_end_ms = raw_duration_ms
        else:
            try:
                trim = resolve_trim_window(
                    float(active_start_ms),
                    float(active_end_ms),
                    raw_duration_ms,
                    min_active_duration_ms=MIN_ACTIVE_DURATION_MS,
                )
            except AudioNormalizationError as exc:
                raise EvaluationError(exc.code, exc.safe_message) from exc
            trim_start_ms = trim.active_start_ms
            trim_end_ms = trim.active_end_ms

        if trim_end_ms - trim_start_ms + 1e-6 < MIN_ACTIVE_DURATION_MS:
            raise EvaluationError(
                "AUDIO_TOO_SHORT", "Active recording window is too short."
            )

        trimmed_path = temp_root / "trimmed_16k_mono.wav"
        trimmed = _normalize(
            original_recording_path,
            trimmed_path,
            trim_start_ms=trim_start_ms,
            trim_end_ms=trim_end_ms,
        )
        if trimmed.duration_ms + 1e-6 < MIN_ACTIVE_DURATION_MS:
            raise EvaluationError("AUDIO_TOO_SHORT", "Trimmed recording is too short.")

        reference_normalized_path = temp_root / "reference_16k_mono.wav"
        _normalize(reference_wav_path, reference_normalized_path)

        user_samples, _sample_rate = read_normalized_wav(trimmed_path)
        reference_samples, _reference_rate = read_normalized_wav(
            reference_normalized_path
        )
        scores = evaluate_recorded_attempt(
            phase_number=phase_number,
            user_samples=user_samples,
            reference_samples=reference_samples,
            reference_metadata=reference_metadata,
            sample_rate=SAMPLE_RATE_HZ,
        )
        return scores
    finally:
        if own_temp:
            shutil.rmtree(temp_root, ignore_errors=True)


def normalized_recording_bytes(
    original_recording_path: Path,
    output_path: Path,
    *,
    trim_start_ms: float | None = None,
    trim_end_ms: float | None = None,
) -> bytes:
    """Utility returning normalized WAV bytes; temp files remain caller-owned."""

    _normalize(
        original_recording_path,
        output_path,
        trim_start_ms=trim_start_ms,
        trim_end_ms=trim_end_ms,
    )
    return output_path.read_bytes()


def _normalize(
    input_path: Path,
    output_path: Path,
    *,
    trim_start_ms: float | None = None,
    trim_end_ms: float | None = None,
):
    try:
        return normalize_audio(
            input_path,
            output_path,
            trim_start_ms=trim_start_ms,
            trim_end_ms=trim_end_ms,
        )
    except AudioNormalizationError as exc:
        raise EvaluationError(exc.code, exc.safe_message) from exc
    except Exception as exc:
        raise EvaluationError("DSP_FAILED", "Audio normalization failed.") from exc


def _reject_short_or_empty(
    samples: np.ndarray,
    sample_rate: int,
    *,
    name: str,
    min_duration_ms: float = MIN_ACTIVE_DURATION_MS,
) -> None:
    if samples.size == 0:
        raise EvaluationError("EMPTY_AUDIO", f"{name.capitalize()} recording is empty.")
    if not np.all(np.isfinite(samples)):
        raise EvaluationError(
            "INVALID_AUDIO", f"{name.capitalize()} audio contains non-finite samples."
        )
    duration_ms = samples.size / sample_rate * 1000.0
    if duration_ms + 1e-6 < min_duration_ms:
        raise EvaluationError(
            "AUDIO_TOO_SHORT", f"{name.capitalize()} audio is too short."
        )
    if samples.size < FRAME_LENGTH_SAMPLES:
        raise EvaluationError(
            "INSUFFICIENT_FRAMES", "Not enough audio frames for MFCC evaluation."
        )


def _ensure_reference_windows_active(
    reference: np.ndarray,
    sample_rate: int,
    windows: list[SyllableWindow],
) -> None:
    for window in windows:
        start_sample = max(
            0, int(math.floor(window.start_ms * sample_rate / 1000.0))
        )
        end_sample = min(
            reference.size, int(math.ceil(window.end_ms * sample_rate / 1000.0))
        )
        if end_sample <= start_sample:
            raise EvaluationError(
                "MISSING_REFERENCE_AUDIO",
                "Reference intoned WAV contains a silent syllable.",
            )
        peak = float(np.max(np.abs(reference[start_sample:end_sample])))
        if not peak > MIN_REFERENCE_SYLLABLE_PEAK:
            raise EvaluationError(
                "MISSING_REFERENCE_AUDIO",
                "Reference intoned WAV contains a silent syllable.",
            )


def _reject_silence_or_noise(samples: np.ndarray) -> None:
    if not has_speech_activity(samples):
        raise EvaluationError(
            "NO_SPEECH",
            "No syllable-active speech was detected in the active recording.",
        )


def has_speech_activity(samples: np.ndarray, sample_rate: int = SAMPLE_RATE_HZ) -> bool:
    """Conservative local VAD-style guard for silence + stationary noise.

    This is not a clinical speech recognizer.  It requires non-silent frames
    whose energy rises above the estimated noise floor, rejecting empty,
    silence, silence+noise, and flat/stationary noise before DSP scoring.
    """

    array = np.ascontiguousarray(np.asarray(samples, dtype=float).reshape(-1))
    if array.size == 0 or not np.all(np.isfinite(array)):
        return False
    frame_len = max(1, int(0.025 * sample_rate))
    hop = max(1, int(0.010 * sample_rate))
    if array.size < frame_len:
        return float(np.sqrt(np.mean(np.square(array)))) >= MIN_SPEECH_PEAK_RMS

    count = 1 + (array.size - frame_len) // hop
    if count <= 0:
        return False
    framed = np.lib.stride_tricks.sliding_window_view(array, frame_len)[::hop][
        :count
    ]
    rms = np.sqrt(np.mean(np.square(framed), axis=1))
    if rms.size == 0:
        return False
    top_count = min(MIN_SPEECH_ACTIVE_FRAMES, rms.size)
    peak = float(np.mean(np.sort(rms)[-top_count:]))
    if peak < MIN_SPEECH_PEAK_RMS:
        return False
    noise_floor = float(np.percentile(rms, 20))
    peak_to_floor = peak - noise_floor
    if peak_to_floor < max(0.0001, peak * 0.15):
        return False
    threshold = max(MIN_SPEECH_PEAK_RMS * 0.5, noise_floor + peak_to_floor * 0.2)
    active_count = int(np.sum(rms > threshold))
    return active_count >= MIN_SPEECH_ACTIVE_FRAMES


def _safe_code_from_value_error(exc: ValueError) -> str:
    raw = str(exc)
    lower = raw.lower()
    if raw in {
        "NO_VOICED_F0",
        "INSUFFICIENT_FRAMES",
        "INSUFFICIENT_SYLLABLES",
        "UNALIGNABLE_SYLLABLES",
    }:
        return raw
    if "no voiced f0" in lower:
        return "NO_VOICED_F0"
    if (
        "no dtw-aligned frames" in lower
        or "exceeds dtw warping path" in lower
        or "unalignable" in lower
    ):
        return "UNALIGNABLE_SYLLABLES"
    if "no mfcc frames" in lower or "shorter than one mfcc frame" in lower:
        return "INSUFFICIENT_FRAMES"
    if "no syllables" in lower or ("syllable" in lower and "no " in lower):
        return "INSUFFICIENT_SYLLABLES"
    if "empty" in lower or "short" in lower:
        return "AUDIO_TOO_SHORT"
    if "non-finite" in lower:
        return "INVALID_AUDIO"
    return "DSP_FAILED"


def _safe_message_for_code(code: str) -> str:
    messages = {
        "NO_VOICED_F0": "No voiced F0 frames were available for pitch evaluation.",
        "INSUFFICIENT_FRAMES": "Not enough audio frames for evaluation.",
        "INSUFFICIENT_SYLLABLES": "Not enough aligned syllables for evaluation.",
        "UNALIGNABLE_SYLLABLES": "One or more reference syllables could not be aligned.",
        "AUDIO_TOO_SHORT": "Audio is too short for evaluation.",
        "INVALID_AUDIO": "Audio could not be evaluated.",
        "DSP_FAILED": "Local DSP evaluation failed.",
    }
    return messages.get(code, "Local DSP evaluation failed.")
