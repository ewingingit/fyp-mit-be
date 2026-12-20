"""Comfortable-pitch vocal calibration (distinct from attempt scoring).

This package measures a sustained vowel's comfortable F0 and derives the low/high
melody targets used to render calibrated intoned phrases.  It is separate from
:mod:`backend.app.services.f0_calibration`, which scores Phase 3/4 attempts.
"""

from __future__ import annotations

from .comfortable_pitch import (
    CalibrationError,
    ComfortablePitchResult,
    PitchTargets,
    estimate_comfortable_pitch,
    pitch_targets_from_f0,
)

__all__ = [
    "CalibrationError",
    "ComfortablePitchResult",
    "PitchTargets",
    "estimate_comfortable_pitch",
    "pitch_targets_from_f0",
]
