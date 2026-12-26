"""Pure phase scoring, advancement, and session-summary feedback.

No FastAPI, Supabase, DSP, or external scoring services are used here.
Scores are percentages in the inclusive range 0-100.  ``None`` means *not
measured*; it is never converted to zero.

The numeric DSP calibration lives in :mod:`.pronunciation`, :mod:`.prosody`,
and :mod:`.pitch`.  This module only applies the shared contract gates.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Final

from ...core.constants import (
    PHASE_3_4_PITCH_THRESHOLD,
    PHASE_3_4_PRONUNCIATION_THRESHOLD,
    PHASE_3_4_PROSODY_THRESHOLD,
    PHASE_5_PRONUNCIATION_THRESHOLD,
    PHASE_5_PROSODY_THRESHOLD,
)
from ...models import AttemptResult

SCORE_MIN: Final[float] = 0.0
SCORE_MAX: Final[float] = 100.0

ATTEMPT_PHASES_REQUIRING_DSP: Final[tuple[int, int, int]] = (3, 4, 5)
PHASES_WITH_PITCH: Final[tuple[int, int]] = (3, 4)
PHASES_WITHOUT_DSP: Final[tuple[int, int]] = (1, 2)

GREAT_MASTERY_MESSAGE: Final[str] = (
    "Great mastery! Ready to try a longer phrase or higher difficulty."
)
PITCH_MESSAGE: Final[str] = (
    "Focus on matching the high and low melody notes during unison singing."
)
PRACTICE_MESSAGE: Final[str] = (
    "Practice tapping slowly at 55 BPM and enunciating each syllable clearly."
)
# Documented deterministic fallback for completed scores in the remaining
# ranges.  It is intentionally not an LLM-generated recommendation.
FALLBACK_MESSAGE: Final[str] = (
    "Review the per-phase scores and retry the phase with weaker pronunciation, "
    "prosody, or pitch before trying a harder phrase."
)
INCOMPLETE_MESSAGE: Final[str] = (
    "Session summary incomplete; complete Phases 3-5 with evaluated scores "
    "(or explicit override) for a next-steps recommendation."
)

NEXT_STEPS_MESSAGES: Final[tuple[str, str, str, str, str]] = (
    GREAT_MASTERY_MESSAGE,
    PITCH_MESSAGE,
    PRACTICE_MESSAGE,
    FALLBACK_MESSAGE,
    INCOMPLETE_MESSAGE,
)

__all__ = [
    "FALLBACK_MESSAGE",
    "GREAT_MASTERY_MESSAGE",
    "INCOMPLETE_MESSAGE",
    "PITCH_MESSAGE",
    "PRACTICE_MESSAGE",
    "clamp_score",
    "evaluate_phase",
    "next_steps",
    "session_can_advance",
]


def clamp_score(value: float) -> float:
    """Clamp a real numeric score to [0, 100].

    Non-finite values are rejected rather than converted into a falsely
    successful or failed measured score.  ``None`` has no meaning here; callers
    preserve unevaluated scores as ``None``.
    """

    numeric = float(value)
    if math.isnan(numeric):
        raise ValueError("Score cannot be NaN.")
    if numeric == math.inf:
        return SCORE_MAX
    if numeric == -math.inf:
        return SCORE_MIN
    return max(SCORE_MIN, min(SCORE_MAX, numeric))


def evaluate_phase(
    phase: int,
    scores: Mapping[str, float | None],
    overridden: bool = False,
) -> bool:
    """Return whether one phase's scores (or explicit override) permit advance.

    Required score map keys are ``pronunciation``, ``prosody``, and ``pitch``.
    Common aliases ending in ``_score`` are accepted for convenience.  Any
    required missing/non-finite score fails unless ``overridden`` is true.

    Phases 1 and 2 have no vocal DSP gate.  No vocal scores are created for
    them.  Unsupported phase numbers return ``False`` (or true only for an
    explicit override on a phase already known to the caller).
    """

    if overridden:
        return True
    if phase in PHASES_WITHOUT_DSP:
        return True
    required: tuple[str, ...]
    if phase in PHASES_WITH_PITCH:
        pronunciation_threshold = PHASE_3_4_PRONUNCIATION_THRESHOLD
        prosody_threshold = PHASE_3_4_PROSODY_THRESHOLD
        pitch_threshold = PHASE_3_4_PITCH_THRESHOLD
        required = ("pronunciation", "prosody", "pitch")
    elif phase == 5:
        pronunciation_threshold = PHASE_5_PRONUNCIATION_THRESHOLD
        prosody_threshold = PHASE_5_PROSODY_THRESHOLD
        pitch_threshold = None
        required = ("pronunciation", "prosody")
    else:
        return False

    thresholds = {
        "pronunciation": pronunciation_threshold,
        "prosody": prosody_threshold,
        "pitch": pitch_threshold,
    }
    for name in required:
        value = _score_value(scores, name)
        threshold = thresholds[name]
        if value is None or threshold is None or value < threshold:
            return False
    return True


def session_can_advance(
    phase: int, attempts: Iterable[AttemptResult], overridden: bool = False
) -> bool:
    """Shared pure session gate for one phase.

    Attempt selection does not mutate or rewrite retry history.  Any explicitly
    passed or overridden attempt for the requested phase can open the gate;
    failed attempts cannot.  Older failed retries remain in ``attempts`` and do
    not erase a later passed attempt.  For phase attempts, an unpassed attempt
    whose actual scores meet thresholds is also checked through
    :func:`evaluate_phase`, but ``evaluation_status='failed'`` can never pass.
    """

    if overridden:
        return True
    if phase in PHASES_WITHOUT_DSP:
        return True
    if phase not in ATTEMPT_PHASES_REQUIRING_DSP:
        return False

    for attempt in attempts:
        if attempt.phase_number != phase:
            continue
        if attempt.passed and attempt.overridden:
            return True
        if attempt.evaluation_status == "failed":
            continue
        if attempt.passed:
            return True
        if attempt.evaluation_status != "completed":
            continue
        scores = {
            "pronunciation": attempt.pronunciation_score,
            "prosody": attempt.prosody_score,
            "pitch": attempt.pitch_score,
        }
        if evaluate_phase(phase, scores, overridden=attempt.overridden):
            return True
    return False


def next_steps(
    pronunciation: float | None,
    prosody: float | None,
    pitch: float | None,
) -> str:
    """Select deterministic hardcoded next-steps feedback in contract order.

    Tier order:

    1. pronunciation, prosody, and pitch all >= 85 -> great mastery;
    2. pitch < 70 -> melody-note practice;
    3. prosody < 80 or pronunciation < 80 -> practice;
    4. remaining completed score ranges -> documented fallback.

    ``pitch`` here is session pitch from Phases 3/4 only; callers must not
    supply Phase 5 pitch.  Missing any relevant summarized score returns the
    explicit incomplete-summary state and cannot trigger a claim of mastery.
    Scores outside 0-100 are clamped only after confirming they are finite.
    """

    if pronunciation is None or prosody is None or pitch is None:
        return INCOMPLETE_MESSAGE

    pronunciation_value = _checked_finite(pronunciation)
    prosody_value = _checked_finite(prosody)
    pitch_value = _checked_finite(pitch)
    if pronunciation_value is None or prosody_value is None or pitch_value is None:
        return INCOMPLETE_MESSAGE

    pronunciation_value = clamp_score(pronunciation_value)
    prosody_value = clamp_score(prosody_value)
    pitch_value = clamp_score(pitch_value)

    if pronunciation_value >= 85.0 and prosody_value >= 85.0 and pitch_value >= 85.0:
        return GREAT_MASTERY_MESSAGE
    if pitch_value < 70.0:
        return PITCH_MESSAGE
    if prosody_value < 80.0 or pronunciation_value < 80.0:
        return PRACTICE_MESSAGE
    return FALLBACK_MESSAGE


def _score_value(scores: Mapping[str, float | None], name: str) -> float | None:
    raw = scores.get(name)
    if raw is None:
        raw = scores.get(f"{name}_score")
    if raw is None:
        return None
    value = _checked_finite(raw)
    if value is None:
        return None
    return clamp_score(value)


def _checked_finite(value: float | str | None) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return numeric
