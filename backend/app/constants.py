"""Shared constants for the Melodic Intonation Therapy prototype.

These constants are contracts.  Do not rename or silently change them; other
agents (therapy UI, synthesis, evaluation, persistence) depend on them.

Canonical source requirements: ``new-REQUIREMENTS.md`` v2.0.0 + Agent 1 task.
"""

from __future__ import annotations

import math
from typing import Final

# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

BPM: Final = 55
"""Prototype tempo in beats per minute."""

T_BEAT_MS: Final[float] = 1090.9
"""Reported milliseconds per beat for BPM = 55.

The contract value is ``1090.9``.  Internally it is confirmed against
``60000 / BPM``; the reported contract value is not rewritten.
"""

T_BEAT_EXACT_MS: Final[float] = 60000.0 / BPM
"""Unrounded milliseconds per beat derived from BPM (``60000 / 55``)."""

BEAT_TOLERANCE_MS: Final[float] = 250.0
"""On-beat tolerance window in milliseconds (``±250 ms``)."""

# Confirm without changing the required reported value.
if round(T_BEAT_EXACT_MS, 1) != T_BEAT_MS:
    raise RuntimeError("T_BEAT_MS must equal 60000 / BPM rounded to one decimal")

# ---------------------------------------------------------------------------
# Pitch
# ---------------------------------------------------------------------------

F_LOW_HZ: Final[float] = 130.8
"""Low melody note, C3."""

F_HIGH_HZ: Final[float] = 155.6
"""High melody note, Eb3; +3 semitones above F_LOW_HZ."""

F_HIGH_DERIVED_HZ: Final[float] = F_LOW_HZ * (2.0 ** (3.0 / 12.0))
"""Unrounded +3-semitone check for F_HIGH_HZ."""

# Confirm +3 semitones within the rounding precision of the reported values;
# the required contract values F_LOW_HZ=130.8 and F_HIGH_HZ=155.6 are unchanged.
if not math.isclose(F_HIGH_HZ, F_HIGH_DERIVED_HZ, abs_tol=0.1):
    raise RuntimeError("F_HIGH_HZ must equal F_LOW_HZ + 3 semitones within rounding tolerance")

# ---------------------------------------------------------------------------
# Phases & thresholds
# ---------------------------------------------------------------------------

PHASES: Final[tuple[int, int, int, int, int]] = (1, 2, 3, 4, 5)
PHASE_NUMBERS: Final[tuple[int, int, int, int, int]] = PHASES
ATTEMPT_PHASES: Final[tuple[int, int, int]] = (3, 4, 5)
"""Phases that accept scored vocal recordings."""

PHASE_3_4_THRESHOLDS: Final[dict[str, float]] = {
    "pronunciation": 80.0,  # pronunciation_score >= 80
    "prosody": 80.0,  # prosody_score >= 80
    "pitch": 60.0,  # pitch_score >= 60
}
"""Phase 3 and Phase 4 advancement thresholds (0-100 scores)."""

PHASE_5_THRESHOLDS: Final[dict[str, float | bool]] = {
    "pronunciation": 80.0,  # pronunciation_score >= 80
    "prosody": 80.0,  # prosody_score >= 80
    "pitch_exempt": True,  # pitch_score is not gated in Phase 5
}
"""Phase 5 advancement thresholds; pitch accuracy is exempt/not gated."""

# Individual aliases for consumers that prefer flat constants.
PHASE_3_4_PRONUNCIATION_THRESHOLD: Final[float] = PHASE_3_4_THRESHOLDS["pronunciation"]
PHASE_3_4_PROSODY_THRESHOLD: Final[float] = PHASE_3_4_THRESHOLDS["prosody"]
PHASE_3_4_PITCH_THRESHOLD: Final[float] = PHASE_3_4_THRESHOLDS["pitch"]
PHASE_5_PRONUNCIATION_THRESHOLD: Final[float] = 80.0
PHASE_5_PROSODY_THRESHOLD: Final[float] = 80.0
PHASE_5_PITCH_EXEMPT: Final[bool] = True

# ---------------------------------------------------------------------------
# Audio format
# ---------------------------------------------------------------------------

AUDIO_SAMPLE_RATE_HZ: Final[int] = 16_000
AUDIO_CHANNELS: Final[int] = 1
AUDIO_SAMPLE_WIDTH_BITS: Final[int] = 16
AUDIO_BIT_DEPTH: Final[int] = AUDIO_SAMPLE_WIDTH_BITS
AUDIO_FORMAT: Final[str] = "wav"
AUDIO_CONTAINER: Final[str] = "wav"
AUDIO_ENCODING: Final[str] = "pcm_s16le"
AUDIO_MIME_TYPE: Final[str] = "audio/wav"
AUDIO_TARGET_DESCRIPTION: Final[str] = "16 kHz, mono, 16-bit PCM WAV"

# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

REFERENCE_STORAGE_BUCKET: Final[str] = "phrases"
RECORDING_STORAGE_BUCKET: Final[str] = "recordings"
PHRASES_BUCKET: Final[str] = REFERENCE_STORAGE_BUCKET
RECORDINGS_BUCKET: Final[str] = RECORDING_STORAGE_BUCKET

REFERENCE_AUDIO_FILENAME: Final[str] = "ref_55bpm.wav"
REFERENCE_OBJECT_PATH_TEMPLATE: Final[str] = "{phrase_id}/ref_55bpm.wav"
RECORDING_OBJECT_PATH_TEMPLATE: Final[str] = (
    "{session_id}/phase_{phase_number}_attempt_{n}.wav"
)

# ---------------------------------------------------------------------------
# Musical pitch / MIDI
# ---------------------------------------------------------------------------

A4_MIDI: Final[int] = 69
"""MIDI note number for A4 (reference pitch)."""

A4_FREQUENCY_HZ: Final[float] = 440.0
"""Concert A4 frequency used to convert Hz <-> MIDI note numbers."""

DEFAULT_INTERVAL_SEMITONES: Final[int] = 3
"""Default MIT musical interval (minor third, +3 semitones)."""

PERFECT_FOURTH_SEMITONES: Final[int] = 5
"""Alternate MIT musical interval (perfect fourth, +5 semitones)."""

SUPPORTED_INTERVAL_SEMITONES: Final[tuple[int, ...]] = (3, 5)
"""Supported stressed/unstressed pitch intervals in semitones."""


def midi_note_from_f0(f0_hz: float) -> int:
    """Return the nearest MIDI note number for ``f0_hz`` (A4 = 440 Hz = 69)."""

    return round(A4_MIDI + 12.0 * math.log2(f0_hz / A4_FREQUENCY_HZ))


def f0_from_semitones_above(base_f0_hz: float, semitones: int) -> float:
    """Return the frequency ``semitones`` above ``base_f0_hz``."""

    return base_f0_hz * (2.0 ** (semitones / 12.0))


# ---------------------------------------------------------------------------
# OpenUTAU synthesis workspace / project
# ---------------------------------------------------------------------------

USTX_TICKS_PER_QUARTER: Final[int] = 480
"""OpenUTAU resolution: ticks per quarter note (always 480)."""

USTX_VERSION: Final[str] = "0.6"
"""USTX format version emitted by the project generator."""

PROJECT_FILENAME_TEMPLATE: Final[str] = "phrase-{phrase_id}.ustx"
"""Generated OpenUTAU project filename in the synthesis workspace."""

AUDIO_IMPORT_FILENAME_TEMPLATE: Final[str] = "phrase-{phrase_id}.wav"
"""Exported DiffSinger WAV filename expected in the audio import directory."""

DEFAULT_PROJECT_DIR: Final[str] = "/media/projects"
"""Default OpenUTAU project workspace (overridable via OPENUTAU_PROJECT_DIR)."""

DEFAULT_AUDIO_IMPORT_DIR: Final[str] = "/media/audio/phrases"
"""Default exported-WAV import directory (overridable via OPENUTAU_AUDIO_IMPORT_DIR)."""

# ---------------------------------------------------------------------------
# API defaults
# ---------------------------------------------------------------------------

DEFAULT_QUESTION_PROMPT: Final[str] = "What would you like to say?"
"""Non-null question_prompt used by backend when PhraseCreate omits it."""

API_V1_PREFIX: Final[str] = "/api/v1"


def reference_object_path(phrase_id: str) -> str:
    """Return ``{phrase_id}/ref_55bpm.wav`` for Supabase ``phrases`` bucket."""

    return REFERENCE_OBJECT_PATH_TEMPLATE.format(phrase_id=phrase_id)


def recording_object_path(session_id: str, phase_number: int, attempt_number: int) -> str:
    """Return ``{session_id}/phase_{phase_number}_attempt_{n}.wav``.

    ``n`` is the per-phase attempt number.  The returned value is an object
    path inside the Supabase ``recordings`` bucket, not a full URL.
    """

    return RECORDING_OBJECT_PATH_TEMPLATE.format(
        session_id=session_id,
        phase_number=phase_number,
        n=attempt_number,
    )
