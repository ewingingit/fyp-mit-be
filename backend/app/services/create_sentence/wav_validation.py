"""Imported WAV validation for the external DiffSinger synthesis workflow (FR-07).

OpenUTAU renders and the operator exports a WAV; before that WAV is registered
against a phrase and made available to the mobile application it must be
validated as a readable, non-silent, voiced signal.  Praat (``parselmouth``) is
retained for the voiced-signal check; the Kokoro base-TTS + Praat pitch
retargeting pipeline that used to *synthesize* audio is gone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..constants import AUDIO_SAMPLE_RATE_HZ
from .audio_utils import decode_wav_bytes

PITCH_FLOOR_HZ: float = 60.0
PITCH_CEILING_HZ: float = 1000.0
_SILENCE_ABSOLUTE_FLOOR: float = 1e-4
_VOICED_FRACTION_MIN: float = 0.02
_MIN_VOICED_FRAMES: int = 3


class SynthesisError(RuntimeError):
    """Raised when a WAV cannot be validated or registered."""


class SynthesisDependencyError(SynthesisError):
    """Raised when a validation dependency (Praat) is unavailable."""


@dataclass(frozen=True)
class WavValidationResult:
    """Decoded, validated WAV content."""

    samples: np.ndarray
    sample_rate: int
    duration_ms: float

    @property
    def duration_seconds(self) -> float:
        return float(self.samples.size) / float(self.sample_rate)


def validate_wav_bytes(wav_bytes: bytes) -> WavValidationResult:
    """Validate a WAV as readable, non-empty, non-silent, and voiced.

    Returns decoded float samples plus metadata, or raises
    :class:`SynthesisError`.  No fabricated metadata is produced on failure.
    """

    if not wav_bytes:
        raise SynthesisError("Imported WAV is empty.")
    if wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        raise SynthesisError("Imported audio is not a RIFF/WAVE file.")

    try:
        samples, sample_rate = decode_wav_bytes(wav_bytes)
    except Exception as exc:
        raise SynthesisError("Imported WAV could not be decoded.") from exc

    samples = np.asarray(samples, dtype=np.float64).reshape(-1)
    if samples.size == 0:
        raise SynthesisError("Imported WAV contains no samples.")
    if not np.all(np.isfinite(samples)):
        raise SynthesisError("Imported WAV contains non-finite samples.")
    peak = float(np.max(np.abs(samples)))
    if peak <= _SILENCE_ABSOLUTE_FLOOR:
        raise SynthesisError("Imported WAV is silent.")

    _require_voiced_signal(samples, sample_rate)

    duration_ms = float(samples.size) / float(sample_rate) * 1000.0
    if duration_ms <= 0.0:
        raise SynthesisError("Imported WAV has zero duration.")
    return WavValidationResult(samples=samples, sample_rate=sample_rate, duration_ms=duration_ms)


def _require_voiced_signal(samples: np.ndarray, sample_rate: int) -> None:
    """Confirm the WAV contains a measurable voiced signal (Praat)."""

    try:
        import parselmouth  # type: ignore[import-not-found]
    except Exception as exc:
        raise SynthesisDependencyError(
            "praat-parselmouth is required to validate imported WAV audio."
        ) from exc

    try:
        sound = parselmouth.Sound(samples, sampling_frequency=float(sample_rate), start_time=0.0)
        pitch = sound.to_pitch_ac(
            time_step=0.01,
            pitch_floor=PITCH_FLOOR_HZ,
            pitch_ceiling=PITCH_CEILING_HZ,
        )
    except Exception as exc:
        raise SynthesisError("Praat could not analyze the imported WAV.") from exc

    frames = pitch.get_number_of_frames()
    voiced = 0
    for frame_number in range(1, frames + 1):
        value = pitch.get_value_at_time(pitch.get_time_from_frame_number(frame_number))
        if value is not None:
            frequency = float(value)
            if PITCH_FLOOR_HZ <= frequency <= PITCH_CEILING_HZ and np.isfinite(frequency):
                voiced += 1

    if frames <= 0 or voiced < _MIN_VOICED_FRAMES or voiced / frames < _VOICED_FRACTION_MIN:
        raise SynthesisError("Imported WAV contains no measurable voiced signal.")


def normalize_to_contract_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    """Resample + re-encode to the shared 16 kHz mono 16-bit PCM contract."""

    from .audio_utils import encode_wav_bytes, resample_to_sample_rate

    target_rate = AUDIO_SAMPLE_RATE_HZ
    mono = np.asarray(samples, dtype=np.float64).reshape(-1)
    resampled = (
        mono
        if sample_rate == target_rate
        else resample_to_sample_rate(mono, sample_rate, target_rate)
    )
    return encode_wav_bytes(
        resampled,
        target_rate,
        channels=1,
        sample_width_bits=16,
    )
