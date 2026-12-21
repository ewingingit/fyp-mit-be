"""Comfortable-pitch estimation from a sustained vowel.

Pipeline:

1. Validate 16 kHz mono, finite, non-silent input.
2. Trim outer silence with a 25 ms / 10 ms RMS envelope.
3. Drop the first/last ~150 ms of the active region (onset/offset glide).
4. Run ``librosa.pyin`` (fmin=60, fmax=500, frame_length=1024,
   hop_length=160, center=False); keep frames where voiced
   and ``voiced_probability >= 0.5``.
5. Robust log-Hz median; discard octave outliers (> 12 st) and recompute.
6. Metrics: voiced ratio, IQR of semitone deviation (stability), voiced count.
7. Reject with distinct ``CalibrationError`` codes.

The high melody target is ``low_hz * 2 ** (interval / 12)`` (default +3 st),
matching the prototype's existing two-note interval.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np

from ...core.constants import (
    AUDIO_SAMPLE_RATE_HZ,
    CALIBRATION_F0_MAX_HZ,
    CALIBRATION_F0_MIN_HZ,
    MELODY_INTERVAL_SEMITONES,
)

EXTRACTOR_VERSION: Final[str] = "pyin-median-iqr-v1"

PYIN_FMIN_HZ: Final[float] = 60.0
PYIN_FMAX_HZ: Final[float] = 500.0
PYIN_FRAME_LENGTH: Final[int] = 1024
PYIN_HOP_LENGTH: Final[int] = 160
VOICED_PROBABILITY_THRESHOLD: Final[float] = 0.5

RMS_FRAME_MS: Final[float] = 25.0
RMS_HOP_MS: Final[float] = 10.0
SILENCE_ABSOLUTE_FLOOR: Final[float] = 1e-4
EDGE_TRIM_MS: Final[float] = 150.0
OCTAVE_OUTLIER_SEMITONES: Final[float] = 12.0
STABILITY_IQR_SEMITONES_MAX: Final[float] = 1.0
MIN_VOICED_FRAMES: Final[int] = 30
"""~300 ms at 10 ms hop; brief clicks/noise cannot fake a calibration."""

OCTAVE_CLUSTER_MIN_FRACTION: Final[float] = 0.25
"""Share of voiced frames in a +12 st cluster that marks a bimodal track."""


class CalibrationError(RuntimeError):
    """Safe calibration failure with a stable machine code + safe message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.safe_message = message


@dataclass(frozen=True)
class PitchTargets:
    """Validated low/high melody targets (Hz)."""

    low_hz: float
    high_hz: float
    interval_semitones: float = MELODY_INTERVAL_SEMITONES

    def __post_init__(self) -> None:
        low = float(self.low_hz)
        high = float(self.high_hz)
        interval = float(self.interval_semitones)
        if not (math.isfinite(low) and math.isfinite(high) and math.isfinite(interval)):
            raise ValueError("Pitch targets must be finite.")
        if low <= 0 or high <= low:
            raise ValueError("Pitch targets require 0 < low_hz < high_hz.")
        if interval <= 0:
            raise ValueError("interval_semitones must be positive.")
        if low < PYIN_FMIN_HZ or high > PYIN_FMAX_HZ:
            raise ValueError(
                f"Pitch targets must fall within [{PYIN_FMIN_HZ}, {PYIN_FMAX_HZ}] Hz."
            )


@dataclass(frozen=True)
class ComfortablePitchResult:
    """Measured comfortable pitch + derived targets + quality metrics."""

    f0_hz: float
    low_hz: float
    high_hz: float
    interval_semitones: float
    voiced_ratio: float
    stability_semitones: float
    voiced_frame_count: int
    extractor_version: str = EXTRACTOR_VERSION
    kokoro_voice: str | None = None

    @property
    def targets(self) -> PitchTargets:
        return PitchTargets(
            low_hz=self.low_hz,
            high_hz=self.high_hz,
            interval_semitones=self.interval_semitones,
        )


def pitch_targets_from_f0(
    f0_hz: float, interval_semitones: float = MELODY_INTERVAL_SEMITONES
) -> PitchTargets:
    """Derive low/high targets from a comfortable F0 (low = f0, high = +interval)."""

    f0 = float(f0_hz)
    interval = float(interval_semitones)
    if not math.isfinite(f0) or f0 <= 0:
        raise ValueError("f0_hz must be positive and finite.")
    high = f0 * (2.0 ** (interval / 12.0))
    return PitchTargets(low_hz=f0, high_hz=high, interval_semitones=interval)


def estimate_comfortable_pitch(
    samples: np.ndarray, sample_rate: int = AUDIO_SAMPLE_RATE_HZ
) -> ComfortablePitchResult:
    """Estimate comfortable F0 from a sustained-vowel recording.

    Raises:
        CalibrationError: with codes ``CALIBRATION_NOT_VOICED``,
            ``CALIBRATION_UNSTABLE``, or ``CALIBRATION_OUT_OF_RANGE``.
        ValueError: for non-16 kHz, non-finite, or empty input.
    """

    array = np.asarray(samples, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError("empty audio")
    if sample_rate != AUDIO_SAMPLE_RATE_HZ:
        raise ValueError("calibration requires 16 kHz mono audio")
    if not np.all(np.isfinite(array)):
        raise ValueError("non-finite audio")
    if float(np.max(np.abs(array))) <= SILENCE_ABSOLUTE_FLOOR:
        raise CalibrationError("CALIBRATION_NOT_VOICED", "Recording contains no voiced audio.")

    active = _active_region(array, sample_rate)
    if active.size == 0:
        raise CalibrationError("CALIBRATION_NOT_VOICED", "Recording contains no voiced audio.")

    f0_hz, voiced_probability = _run_pyin(active, sample_rate)
    voiced_mask = (
        np.isfinite(f0_hz)
        & (f0_hz > 0)
        & np.isfinite(voiced_probability)
        & (voiced_probability >= VOICED_PROBABILITY_THRESHOLD)
    )
    voiced = f0_hz[voiced_mask]
    active_frame_count = int(f0_hz.size)
    voiced_frame_count = int(np.sum(voiced_mask))

    if voiced.size == 0 or voiced_frame_count < MIN_VOICED_FRAMES:
        raise CalibrationError(
            "CALIBRATION_NOT_VOICED",
            "Recording does not contain enough stable voiced pitch for calibration.",
        )

    median = _robust_log_median(voiced)
    if not (CALIBRATION_F0_MIN_HZ <= median <= CALIBRATION_F0_MAX_HZ):
        raise CalibrationError(
            "CALIBRATION_OUT_OF_RANGE",
            "Comfortable pitch is outside the supported 65-330 Hz range.",
        )

    semitone_deviation = 12.0 * np.log2(voiced / median)
    # Creaky voice / subharmonics: a strong secondary cluster an octave
    # above the median means the median may be locked an octave too low.
    octave_cluster = float(np.mean((semitone_deviation >= 10.0) & (semitone_deviation <= 14.0)))
    if octave_cluster >= OCTAVE_CLUSTER_MIN_FRACTION:
        raise CalibrationError(
            "CALIBRATION_UNSTABLE",
            "Comfortable pitch is inconsistent (possible creaky voice or octave error); "
            "please sustain a steadier vowel.",
        )
    stability = _iqr(semitone_deviation)
    if stability > STABILITY_IQR_SEMITONES_MAX:
        raise CalibrationError(
            "CALIBRATION_UNSTABLE",
            "Comfortable pitch is too unstable for calibration; please sustain a steadier vowel.",
        )

    voiced_ratio = float(voiced_frame_count) / float(active_frame_count) if active_frame_count else 0.0
    targets = pitch_targets_from_f0(median)
    kokoro_voice: str | None = None
    try:
        from ..tts_base.tts_base import select_kokoro_voice

        kokoro_voice = select_kokoro_voice(targets.low_hz, targets.high_hz)
    except Exception:  # noqa: BLE001 - voice selection must not sink calibration
        kokoro_voice = None
    return ComfortablePitchResult(
        f0_hz=float(median),
        low_hz=targets.low_hz,
        high_hz=targets.high_hz,
        interval_semitones=targets.interval_semitones,
        voiced_ratio=voiced_ratio,
        stability_semitones=stability,
        voiced_frame_count=voiced_frame_count,
        extractor_version=EXTRACTOR_VERSION,
        kokoro_voice=kokoro_voice,
    )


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


def _active_region(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    envelope, hop = _rms_envelope(samples, sample_rate)
    if envelope.size == 0:
        return np.zeros(0, dtype=np.float64)
    peak = float(np.max(envelope))
    if peak <= SILENCE_ABSOLUTE_FLOOR:
        return np.zeros(0, dtype=np.float64)
    threshold = max(SILENCE_ABSOLUTE_FLOOR, peak * 0.05)
    active_frames = np.where(envelope > threshold)[0]
    if active_frames.size == 0:
        return np.zeros(0, dtype=np.float64)
    start = int(active_frames[0]) * hop
    end = min(samples.size, (int(active_frames[-1]) + 1) * hop)
    if end <= start:
        return np.zeros(0, dtype=np.float64)
    edge = int(EDGE_TRIM_MS / 1000.0 * sample_rate)
    start = min(end - 1, start + edge)
    end = max(start + 1, end - edge)
    return samples[start:end].copy()


def _run_pyin(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    if samples.size < PYIN_FRAME_LENGTH:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    f0, _voiced_flag, voiced_probability = librosa.pyin(
        samples,
        fmin=PYIN_FMIN_HZ,
        fmax=PYIN_FMAX_HZ,
        sr=sample_rate,
        frame_length=PYIN_FRAME_LENGTH,
        hop_length=PYIN_HOP_LENGTH,
        center=False,
    )
    return np.asarray(f0, dtype=float), np.asarray(voiced_probability, dtype=float)


def _robust_log_median(voiced: np.ndarray) -> float:
    values = np.asarray(voiced, dtype=np.float64)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        raise CalibrationError("CALIBRATION_NOT_VOICED", "No voiced F0 frames.")
    log_hz = np.log(values)
    median = float(np.exp(np.median(log_hz)))
    # Discard octave outliers (> 12 st) and recompute once.
    deviation = 12.0 * np.log2(values / median)
    inliers = values[np.abs(deviation) <= OCTAVE_OUTLIER_SEMITONES]
    if inliers.size == 0:
        return median
    return float(np.exp(np.median(np.log(inliers))))


def _iqr(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    q75 = float(np.percentile(values, 75))
    q25 = float(np.percentile(values, 25))
    return q75 - q25


__all__ = [
    "CalibrationError",
    "ComfortablePitchResult",
    "EXTRACTOR_VERSION",
    "PitchTargets",
    "PYIN_FMAX_HZ",
    "PYIN_FMIN_HZ",
    "estimate_comfortable_pitch",
    "pitch_targets_from_f0",
]
