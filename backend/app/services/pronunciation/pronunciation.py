"""Gap-compensated MFCC-DTW pronunciation clarity.

Pure local DSP; no STT, speaker transcription, cloud pronunciation service, or
clinical claim.  The output is a *prototype provisional* monotonic calibration
of normalized mean syllable-window Euclidean MFCC/delta frame cost plus a
near-collapsed syllable coverage penalty.  It has not been calibrated on real
multi-speaker test recordings in this task.

Audio features: 13 MFCC coefficients + 13 first-order deltas; 16 kHz mono;
25 ms windows; 10 ms hop; chronological frames.  Full reference/user silence
and inter-syllable frames remain in DTW for gap compensation, but scoring uses
only reference-active syllable frames; user frames are not required to be
silent/non-silent for pronunciation because a missed or collapsed syllable
must retain its reference and coverage penalty.  Frames outside reference
syllable windows are excluded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import librosa
import numpy as np

from ...core.constants import T_BEAT_MS
from ..dtw_alignment.dtw_alignment import DtwResult, WarpingPath, run_dtw

SAMPLE_RATE_HZ: Final[int] = 16_000
N_MFCC: Final[int] = 13
N_MFCC_WITH_DELTA: Final[int] = N_MFCC * 2
FRAME_LENGTH_SAMPLES: Final[int] = 400  # 25 ms
HOP_LENGTH_SAMPLES: Final[int] = 160  # 10 ms
FRAME_LENGTH_MS: Final[float] = FRAME_LENGTH_SAMPLES / SAMPLE_RATE_HZ * 1000.0
HOP_LENGTH_MS: Final[float] = HOP_LENGTH_SAMPLES / SAMPLE_RATE_HZ * 1000.0
CENTER_FRAMES: Final[bool] = True
DTW_METRIC: Final[str] = "euclidean"

# Provisional calibration, NOT clinical validation.  Score is 100 at mean
# normalized per-syllable DTW frame cost plus coverage penalty of 0 and
# linearly reaches 0 at this ceiling; outputs are clamped.  Calibration against
# real multi-speaker test recordings is explicitly still required before
# production thresholds.
PRONUNCIATION_DISTANCE_CEILING: Final[float] = 100.0
PRONUNCIATION_COVERAGE_PENALTY: Final[float] = 50.0
PRONUNCIATION_COLLAPSED_COVERAGE_THRESHOLD: Final[float] = 0.5
PRONUNCIATION_CALIBRATION_VERSION: Final[str] = "provisional-linear-v2-cmn"

# Reference active-window scan.  Conservative shrink removes padded edge frames.
ACTIVE_WINDOW_SCAN_FRAME_MS: Final[float] = 10.0
ACTIVE_WINDOW_SCAN_HOP_MS: Final[float] = 5.0
ACTIVE_WINDOW_RELATIVE_THRESHOLD: Final[float] = 0.03
ACTIVE_WINDOW_ABSOLUTE_THRESHOLD: Final[float] = 1e-4
ACTIVE_WINDOW_SHRINK_MS: Final[float] = 10.0
ACTIVE_WINDOW_MIN_DURATION_MS: Final[float] = 60.0
ACTIVE_WINDOW_FALLBACK_DURATION_MS: Final[float] = 450.0
ACTIVE_WINDOW_SLOT_END_RESERVE_MS: Final[float] = 40.0

# Repeated Phase 3/4 support.  Agent 2 schedules 2 repetitions + a 2-beat gap;
# rendered reference itself remains Agent 3's original N-beat phrase.  This
# evaluation-side temporary reference is never written back to synthesis.
REPEATED_REPETITIONS: Final[int] = 2


@dataclass(frozen=True)
class SyllableWindow:
    """Reference syllable active window; all times are ms in phrase WAV."""

    index: int
    onset_ms: float
    start_ms: float
    end_ms: float
    slot_end_ms: float

    @property
    def duration_ms(self) -> float:
        return max(0.0, self.end_ms - self.start_ms)


@dataclass(frozen=True)
class SyllableMapping:
    """Reference syllable window mapped through chronological DTW ``W``."""

    reference_index: int
    reference_start_ms: float
    reference_end_ms: float
    user_start_ms: float
    user_end_ms: float
    reference_frames: tuple[int, ...]
    user_frames: tuple[int, ...]
    frame_pairs: tuple[tuple[int, int], ...]
    aligned_frame_costs: tuple[float, ...]

    @property
    def normalized_mean_frame_cost(self) -> float:
        if not self.aligned_frame_costs:
            raise ValueError("syllable has no aligned frames")
        return float(sum(self.aligned_frame_costs) / len(self.aligned_frame_costs))


@dataclass(frozen=True)
class PronunciationEvaluation:
    score: float
    normalized_mean_distance: float
    syllable_mappings: list[SyllableMapping]
    warping_path: WarpingPath
    reference_window_count: int
    user_frame_count: int
    reference_frame_count: int
    dtw_result: DtwResult | None = None


def extract_mfcc_with_deltas(
    samples: np.ndarray, sample_rate: int = SAMPLE_RATE_HZ
) -> np.ndarray:
    """Extract chronological MFCC + delta features; reject short/empty frames.

    Cepstral mean normalization is applied per coefficient before deltas so
    features are invariant to constant recording gain.
    """

    array = np.asarray(samples, dtype=float).reshape(-1)
    if array.size == 0:
        raise ValueError("empty audio")
    if not np.all(np.isfinite(array)):
        raise ValueError("non-finite audio")
    if array.size < FRAME_LENGTH_SAMPLES:
        raise ValueError("audio shorter than one MFCC frame")
    if sample_rate != SAMPLE_RATE_HZ:
        raise ValueError("MFCC evaluation requires 16 kHz audio")

    mfcc = librosa.feature.mfcc(
        y=array,
        sr=sample_rate,
        n_mfcc=N_MFCC,
        n_fft=FRAME_LENGTH_SAMPLES,
        win_length=FRAME_LENGTH_SAMPLES,
        hop_length=HOP_LENGTH_SAMPLES,
        center=CENTER_FRAMES,
    )
    if mfcc.ndim != 2 or mfcc.shape[1] == 0:
        raise ValueError("no MFCC frames")
    if not np.all(np.isfinite(mfcc)):
        raise ValueError("non-finite MFCC frames")
    mfcc = mfcc - np.mean(mfcc, axis=1, keepdims=True)
    delta = librosa.feature.delta(mfcc)
    if delta.shape != mfcc.shape or not np.all(np.isfinite(delta)):
        raise ValueError("non-finite/delta-mismatched MFCC frames")
    return np.vstack([mfcc, delta]).astype(float)


def frame_times_ms(frame_count: int) -> np.ndarray:
    return np.arange(frame_count, dtype=float) * HOP_LENGTH_MS


def estimate_reference_syllable_windows(
    reference_samples: np.ndarray,
    sample_rate: int,
    syllable_onsets_ms: list[float] | np.ndarray,
    *,
    total_duration_ms: float | None = None,
    min_duration_ms: float = ACTIVE_WINDOW_MIN_DURATION_MS,
) -> list[SyllableWindow]:
    """Estimate conservative active windows inside each reference syllable slot.

    One-beat slot spacing is *not* treated as phonetic syllable duration.  An
    RMS scan finds syllable-active frames before trailing/leading silence;
    inward shrink + a minimum safe window keep only conservative frames.  If a
    rendered syllable cannot be scanned, a conservative short window at slot
    onset is used, but truly missing/silent reference syllables are rejected by
    evaluation.  No inter-syllable silence is included merely to fill a slot.
    """

    samples = np.asarray(reference_samples, dtype=float).reshape(-1)
    if samples.size == 0 or sample_rate <= 0:
        raise ValueError("empty reference audio")
    onsets = [float(value) for value in syllable_onsets_ms]
    if not onsets or not all(math.isfinite(value) and value >= 0 for value in onsets):
        raise ValueError("invalid syllable onsets")
    if any(onsets[i + 1] <= onsets[i] for i in range(len(onsets) - 1)):
        raise ValueError("syllable onsets must be strictly increasing")

    duration_ms = (
        total_duration_ms
        if total_duration_ms is not None
        else samples.size / sample_rate * 1000.0
    )
    windows: list[SyllableWindow] = []
    slot_duration = onsets[1] - onsets[0] if len(onsets) > 1 else 1090.9
    for index, onset in enumerate(onsets):
        next_onset = (
            onsets[index + 1] if index + 1 < len(onsets) else onset + slot_duration
        )
        slot_end = min(
            duration_ms,
            next_onset - ACTIVE_WINDOW_SLOT_END_RESERVE_MS,
            onset + slot_duration,
        )
        if slot_end <= onset:
            slot_end = min(duration_ms, next_onset)
        scan_end = min(next_onset, duration_ms)
        if slot_end > onset:
            scan_end = min(scan_end, slot_end)
        found = _scan_active_bounds_ms(samples, sample_rate, onset, scan_end)
        if found is None:
            active_start = onset
            active_end = min(
                slot_end,
                onset
                + min(ACTIVE_WINDOW_FALLBACK_DURATION_MS, max(0.0, scan_end - onset)),
            )
        else:
            raw_start, raw_end = found
            active_start = max(onset, raw_start + ACTIVE_WINDOW_SHRINK_MS)
            active_end = min(scan_end, raw_end - ACTIVE_WINDOW_SHRINK_MS)
            if active_end - active_start < min_duration_ms:
                active_start = max(onset, raw_start)
                active_end = min(scan_end, raw_end)
            if active_end - active_start < min_duration_ms:
                active_start = onset
                active_end = min(scan_end, onset + min_duration_ms)
        if active_end - active_start < min_duration_ms:
            # Conservative short window; evaluation rejects truly inactive refs.
            active_start = onset
            active_end = min(scan_end, onset + min_duration_ms)
        if active_end <= active_start:
            active_end = min(duration_ms, active_start + min_duration_ms)
            if slot_end > onset:
                active_end = min(active_end, slot_end)
        if slot_end > onset:
            active_start = min(max(0.0, active_start), slot_end)
            active_end = min(active_end, slot_end)
        windows.append(
            SyllableWindow(
                index=index,
                onset_ms=onset,
                start_ms=float(max(0.0, active_start)),
                end_ms=float(max(active_start, active_end)),
                slot_end_ms=float(max(onset, slot_end)),
            )
        )
    return windows


def _scan_active_bounds_ms(
    samples: np.ndarray, sample_rate: int, start_ms: float, end_ms: float
) -> tuple[float, float] | None:
    if end_ms <= start_ms:
        return None
    frame_len = max(1, int(ACTIVE_WINDOW_SCAN_FRAME_MS * sample_rate / 1000.0))
    hop = max(1, int(ACTIVE_WINDOW_SCAN_HOP_MS * sample_rate / 1000.0))
    start_sample = max(0, int(start_ms * sample_rate / 1000.0))
    end_sample = min(samples.size, int(end_ms * sample_rate / 1000.0))
    if end_sample - start_sample < max(1, frame_len // 2):
        return None

    local = np.ascontiguousarray(samples[start_sample:end_sample], dtype=float)
    if (
        local.size == 0
        or float(np.max(np.abs(local))) <= ACTIVE_WINDOW_ABSOLUTE_THRESHOLD
    ):
        return None
    if local.size >= frame_len:
        count = 1 + (local.size - frame_len) // hop
        framed = np.lib.stride_tricks.sliding_window_view(local, frame_len)[
            ::hop
        ][:count]
        rms_values = np.sqrt(np.mean(np.square(framed), axis=1))
        offsets_ms = np.arange(count, dtype=float) * ACTIVE_WINDOW_SCAN_HOP_MS
    else:
        rms_values = np.asarray([float(np.sqrt(np.mean(np.square(local))))])
        offsets_ms = np.asarray([0.0])
    if rms_values.size == 0:
        return None

    peak = float(np.max(rms_values)) if rms_values.size else 0.0
    if peak <= ACTIVE_WINDOW_ABSOLUTE_THRESHOLD:
        return None
    noise_floor = float(np.percentile(rms_values, 20))
    threshold = max(
        ACTIVE_WINDOW_ABSOLUTE_THRESHOLD,
        noise_floor + (peak - noise_floor) * 0.15,
        peak * ACTIVE_WINDOW_RELATIVE_THRESHOLD,
    )
    active_indices = np.where(rms_values > threshold)[0]
    if active_indices.size == 0:
        active_indices = np.where(rms_values > ACTIVE_WINDOW_ABSOLUTE_THRESHOLD)[0]
    if active_indices.size == 0:
        return None
    active_start = start_ms + float(offsets_ms[int(active_indices[0])])
    active_end = (
        start_ms
        + float(offsets_ms[int(active_indices[-1])])
        + ACTIVE_WINDOW_SCAN_FRAME_MS
    )
    return active_start, min(end_ms, active_end)


def pronunciation_calibration(normalized_mean_distance: float) -> float:
    """Named provisional monotonic DTW-distance -> percentage calibration."""

    distance = float(normalized_mean_distance)
    if not math.isfinite(distance):
        raise ValueError("non-finite DTW distance")
    if distance <= 0.0:
        return 100.0
    if distance >= PRONUNCIATION_DISTANCE_CEILING:
        return 0.0
    score = 100.0 * (1.0 - distance / PRONUNCIATION_DISTANCE_CEILING)
    return clamp_score(score)


def clamp_score(value: float) -> float:
    """Clamp numeric score to [0,100], rejecting non-finite values."""

    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("score must be finite")
    return max(0.0, min(100.0, numeric))


def map_reference_syllables_through_warping_path(
    warping_path: WarpingPath,
    local_costs: np.ndarray,
    reference_windows: list[SyllableWindow],
    *,
    hop_length_ms: float = HOP_LENGTH_MS,
    frame_length_ms: float = FRAME_LENGTH_MS,
    user_frame_count: int | None = None,
    reference_frame_count: int | None = None,
) -> list[SyllableMapping]:
    """Map reference syllable windows to user windows through chronological W."""

    ordered = sorted(warping_path, key=lambda pair: (pair[0], pair[1]))
    costs = np.asarray(local_costs, dtype=float)
    ref_total = (
        reference_frame_count
        if reference_frame_count is not None
        else (ordered[-1][0] + 1 if ordered else 0)
    )
    user_total = (
        user_frame_count
        if user_frame_count is not None
        else (ordered[-1][1] + 1 if ordered else 0)
    )
    del ref_total, user_total  # bounds are checked by DTW; kept for API clarity

    mappings: list[SyllableMapping] = []
    for window in reference_windows:
        start_frame = max(0, math.floor(window.start_ms / hop_length_ms))
        end_frame = max(start_frame + 1, math.ceil(window.end_ms / hop_length_ms))
        frame_numbers = set(range(start_frame, end_frame))
        frame_pairs = [pair for pair in ordered if pair[0] in frame_numbers]
        if not frame_pairs:
            # Conservative nearest-reference fallback would invent alignment;
            # truly unalignable syllables are rejected by evaluation.
            raise ValueError(
                f"reference syllable {window.index} has no DTW-aligned frames"
            )
        user_frames = sorted({j for _, j in frame_pairs})
        reference_frames = sorted({i for i, _ in frame_pairs})
        user_start_ms = max(
            0.0, min(user_frames) * hop_length_ms - frame_length_ms / 2.0
        )
        user_end_ms = max(
            user_start_ms, max(user_frames) * hop_length_ms + frame_length_ms / 2.0
        )
        aligned_costs = [float(costs[i, j]) for i, j in frame_pairs]
        mappings.append(
            SyllableMapping(
                reference_index=window.index,
                reference_start_ms=window.start_ms,
                reference_end_ms=window.end_ms,
                user_start_ms=float(user_start_ms),
                user_end_ms=float(user_end_ms),
                reference_frames=tuple(reference_frames),
                user_frames=tuple(user_frames),
                frame_pairs=tuple(frame_pairs),
                aligned_frame_costs=tuple(aligned_costs),
            )
        )
    return mappings


def pronunciation_distance(mappings: list[SyllableMapping]) -> float:
    """Mean per-syllable DTW frame cost plus near-collapsed coverage penalty.

    Moderate user/reference frame-count ratios are normal DTW warp
    redistribution and add no penalty.  Only coverage below
    ``PRONUNCIATION_COLLAPSED_COVERAGE_THRESHOLD`` adds
    ``PRONUNCIATION_COVERAGE_PENALTY * (threshold - coverage) / threshold``.
    """

    if not mappings:
        raise ValueError("no syllables")
    threshold = PRONUNCIATION_COLLAPSED_COVERAGE_THRESHOLD
    per_syllable: list[float] = []
    for mapping in mappings:
        coverage = min(
            1.0,
            len(mapping.user_frames) / max(1, len(mapping.reference_frames)),
        )
        if coverage < threshold:
            coverage_penalty = (
                PRONUNCIATION_COVERAGE_PENALTY
                * (threshold - coverage)
                / threshold
            )
        else:
            coverage_penalty = 0.0
        per_syllable.append(mapping.normalized_mean_frame_cost + coverage_penalty)
    return float(sum(per_syllable) / len(per_syllable))


def evaluate_pronunciation_mfcc_dtw(
    reference_samples: np.ndarray,
    user_samples: np.ndarray,
    syllable_onsets_ms: list[float],
    *,
    sample_rate: int = SAMPLE_RATE_HZ,
    reference_syllable_windows: list[SyllableWindow] | None = None,
    min_frames: int = 3,
) -> PronunciationEvaluation:
    """Evaluate MFCC-DTW pronunciation + return syllable/prosody mapping."""

    reference = np.asarray(reference_samples, dtype=float).reshape(-1)
    user = np.asarray(user_samples, dtype=float).reshape(-1)
    if reference.size < FRAME_LENGTH_SAMPLES or user.size < FRAME_LENGTH_SAMPLES:
        raise ValueError("INSUFFICIENT_FRAMES")
    reference_features = extract_mfcc_with_deltas(reference, sample_rate)
    user_features = extract_mfcc_with_deltas(user, sample_rate)
    if reference_features.shape[1] < min_frames or user_features.shape[1] < min_frames:
        raise ValueError("INSUFFICIENT_FRAMES")

    duration_ms = reference.size / sample_rate * 1000.0
    windows = reference_syllable_windows or estimate_reference_syllable_windows(
        reference,
        sample_rate,
        syllable_onsets_ms,
        total_duration_ms=duration_ms,
    )
    if len(windows) != len(syllable_onsets_ms):
        raise ValueError("syllable window count mismatch")
    if not windows:
        raise ValueError("INSUFFICIENT_SYLLABLES")

    dtw_result = run_dtw(reference_features, user_features)
    mappings = map_reference_syllables_through_warping_path(
        dtw_result.warping_path,
        dtw_result.local_costs,
        windows,
        hop_length_ms=HOP_LENGTH_MS,
        frame_length_ms=FRAME_LENGTH_MS,
        reference_frame_count=reference_features.shape[1],
        user_frame_count=user_features.shape[1],
    )
    distance = pronunciation_distance(mappings)
    return PronunciationEvaluation(
        score=pronunciation_calibration(distance),
        normalized_mean_distance=distance,
        syllable_mappings=mappings,
        warping_path=dtw_result.warping_path,
        reference_window_count=len(windows),
        user_frame_count=int(user_features.shape[1]),
        reference_frame_count=int(reference_features.shape[1]),
        dtw_result=dtw_result,
    )


def build_repeated_reference(
    reference_samples: np.ndarray,
    sample_rate: int,
    syllable_onsets_ms: list[float],
    reference_f0_hz: list[float],
    *,
    gap_ms: float | None = None,
    beat_ms: float | None = None,
) -> tuple[np.ndarray, list[float], list[float]]:
    """Construct in-memory repeated reference; gap defaults to two derived beats."""

    reference = np.asarray(reference_samples, dtype=float).reshape(-1)
    if reference.size == 0:
        raise ValueError("empty reference audio")
    if not np.all(np.isfinite(reference)):
        raise ValueError("non-finite reference audio")
    n = len(syllable_onsets_ms)
    if (
        n == 0
        or len(reference_f0_hz) != n
        or not math.isfinite(sample_rate)
        or sample_rate <= 0
    ):
        raise ValueError("invalid repeated reference metadata")
    try:
        onsets = [float(value) for value in syllable_onsets_ms]
        f0 = [float(value) for value in reference_f0_hz]
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid repeated reference metadata") from exc
    if not all(math.isfinite(value) and value >= 0.0 for value in onsets):
        raise ValueError("invalid syllable onsets")
    if any(onsets[index + 1] <= onsets[index] for index in range(n - 1)):
        raise ValueError("syllable onsets must be strictly increasing")
    if not all(math.isfinite(value) and value > 0.0 for value in f0):
        raise ValueError("invalid reference F0 metadata")

    if beat_ms is not None:
        beat = float(beat_ms)
        if not math.isfinite(beat) or beat <= 0.0:
            raise ValueError("invalid repeated reference beat")
    elif n > 1:
        spacings = [onsets[index + 1] - onsets[index] for index in range(n - 1)]
        beat = float(np.median(spacings))
        if not math.isfinite(beat) or beat <= 0.0:
            raise ValueError("invalid repeated reference beat")
    else:
        beat = reference.size / sample_rate * 1000.0
        if not math.isfinite(beat) or beat <= 0.0:
            beat = T_BEAT_MS
    gap = 2.0 * beat if gap_ms is None else float(gap_ms)
    if not math.isfinite(gap) or gap < 0.0:
        raise ValueError("invalid repeated reference gap")

    phrase_duration_ms = onsets[-1] + beat
    if not math.isfinite(phrase_duration_ms) or phrase_duration_ms <= 0.0:
        raise ValueError("invalid repeated reference metadata")
    source_len = min(
        reference.size, max(1, round(phrase_duration_ms * sample_rate / 1000.0))
    )
    repeated_onsets = onsets + [
        value + phrase_duration_ms + gap for value in onsets
    ]
    repeated_f0 = f0 + f0
    second_offset = round((phrase_duration_ms + gap) * sample_rate / 1000.0)
    total_samples = max(
        round((2.0 * phrase_duration_ms + gap) * sample_rate / 1000.0),
        second_offset + source_len,
    )
    output = np.zeros(total_samples, dtype=float)
    output[:source_len] = reference[:source_len]
    output[second_offset : second_offset + source_len] = reference[:source_len]
    return output, repeated_onsets, repeated_f0


def should_use_repeated_reference(
    phase_number: int,
    user_duration_ms: float,
    syllable_count: int,
    *,
    beat_ms: float = 1090.9,
) -> bool:
    """Choose repeated reference only when actual trimmed span supports it."""

    if phase_number not in (3, 4) or syllable_count <= 0 or user_duration_ms <= 0:
        return False
    single_ms = syllable_count * beat_ms
    repeated_ms = (2 * syllable_count + 2) * beat_ms
    midpoint = single_ms + (repeated_ms - single_ms) * 0.5
    return user_duration_ms >= midpoint


__all__ = [
    "FRAME_LENGTH_MS",
    "FRAME_LENGTH_SAMPLES",
    "HOP_LENGTH_MS",
    "HOP_LENGTH_SAMPLES",
    "N_MFCC",
    "N_MFCC_WITH_DELTA",
    "PRONUNCIATION_COLLAPSED_COVERAGE_THRESHOLD",
    "PRONUNCIATION_COVERAGE_PENALTY",
    "PRONUNCIATION_DISTANCE_CEILING",
    "SyllableMapping",
    "SyllableWindow",
    "build_repeated_reference",
    "clamp_score",
    "estimate_reference_syllable_windows",
    "evaluate_pronunciation_mfcc_dtw",
    "extract_mfcc_with_deltas",
    "map_reference_syllables_through_warping_path",
    "pronunciation_calibration",
    "pronunciation_distance",
    "should_use_repeated_reference",
]
