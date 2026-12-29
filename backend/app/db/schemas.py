"""Persistence and domain schemas for the MIT prototype.

This module defines *shape* and *vocabulary* for database rows and domain
models: the Pydantic models and their type aliases that represent persisted
therapy data.  It contains no synthesis, DSP evaluation, per-attempt
scoring, persistence, or router implementation.

API-facing request/response contracts live in ``backend.app.models.dto``;
this module is concerned only with what the database stores and returns.

The pure :func:`aggregate_session_summary` helper is the single place where
session-level summary scores are aggregated.  It reduces already-computed
attempt scores; it does not calculate pronunciation, prosody, or pitch scores.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Final, Literal

from pydantic import BaseModel, Field, model_validator

from ..core.constants import BPM

SyllableStress = Literal["low", "high"]
PhaseNumber = Literal[1, 2, 3, 4, 5]
AttemptPhaseNumber = Literal[3, 4, 5]
EvaluationStatus = Literal["pending", "processing", "completed", "failed"]
SessionStatus = Literal["in_progress", "completed"]


__all__ = [
    "AggregatedSummaryScores",
    "AttemptPhaseNumber",
    "AttemptResult",
    "EvaluationStatus",
    "PhaseNumber",
    "Phrase",
    "SessionStatus",
    "SessionSummary",
    "Syllable",
    "SyllableStress",
    "TherapySession",
    "VocalCalibration",
    "aggregate_session_summary",
    "get_syllable_count",
]

_FINAL_PRONUNCIATION_PHASES: Final[tuple[int, int, int]] = (3, 4, 5)
_FINAL_PITCH_PHASES: Final[tuple[int, int]] = (3, 4)
_SCORE_MIN: Final[float] = 0.0
_SCORE_MAX: Final[float] = 100.0


class Syllable(BaseModel):
    """One syllable in a phrase."""

    text: str
    stress: SyllableStress
    onset_ms: float


class Phrase(BaseModel):
    """A therapeutic phrase plus generated/reference intoned-audio metadata."""

    id: str
    patient_id: str | None = Field(default=None, exclude=True)
    text: str
    question_prompt: str
    bpm: int = BPM
    syllables: list[Syllable]
    syllable_onsets_ms: list[float]
    reference_f0_hz: list[float]
    reference_audio_path: str | None
    created_at: str
    syllable_count: int | None = None
    calibration_id: str | None = None
    target_low_hz: float | None = None
    target_high_hz: float | None = None
    synthesis_engine: str | None = None
    soulx_prompt_id: str | None = None

    @model_validator(mode="after")
    def derive_syllable_count(self) -> Phrase:
        """Populate optional ``syllable_count`` from ``syllables`` when absent."""

        if self.syllable_count is None:
            self.syllable_count = len(self.syllables)
        return self


class VocalCalibration(BaseModel):
    """Comfortable-pitch calibration: measured F0 + derived low/high targets."""

    id: str
    patient_id: str | None = Field(default=None, exclude=True)
    vowel: Literal["aah", "uhh"] = "aah"
    f0_hz: float
    low_hz: float
    high_hz: float
    interval_semitones: float = 3.0
    voiced_ratio: float | None = None
    stability_semitones: float | None = None
    voiced_frame_count: int | None = None
    recording_duration_ms: float | None = None
    recording_path: str | None = None
    extractor_version: str | None = None
    created_at: str


class AttemptResult(BaseModel):
    """Result for one recorded phase attempt.

    Scores remain nullable.  Failed or pending attempts must never contain
    invented scores.  Phase 5 pitch is not gated and remains null; pitch is
    scored only for Phases 3 and 4.
    """

    id: str
    session_id: str
    phase_number: int
    attempt_number: int
    recording_path: str | None
    evaluation_status: EvaluationStatus
    pronunciation_score: float | None = Field(default=None, ge=_SCORE_MIN, le=_SCORE_MAX)
    prosody_score: float | None = Field(default=None, ge=_SCORE_MIN, le=_SCORE_MAX)
    pitch_score: float | None = Field(default=None, ge=_SCORE_MIN, le=_SCORE_MAX)
    passed: bool
    overridden: bool
    error_code: str | None = None
    error_message: str | None = None
    created_at: str


class TherapySession(BaseModel):
    """Persistent therapy session."""

    id: str
    phrase_id: str
    patient_id: str | None = Field(default=None, exclude=True)
    current_phase: PhaseNumber = 1
    status: SessionStatus = "in_progress"
    final_pronunciation_score: float | None = Field(default=None, ge=_SCORE_MIN, le=_SCORE_MAX)
    final_prosody_score: float | None = Field(default=None, ge=_SCORE_MIN, le=_SCORE_MAX)
    final_pitch_score: float | None = Field(default=None, ge=_SCORE_MIN, le=_SCORE_MAX)
    next_steps_comment: str | None = None
    started_at: str
    completed_at: str | None = None
    phase_results: list[AttemptResult] | None = None


class SessionSummary(TherapySession):
    """Session summary; optionally embeds phase attempts."""

    phase_results: list[AttemptResult] | None = None


class AggregatedSummaryScores(BaseModel):
    """Session-level scores returned by :func:`aggregate_session_summary`."""

    final_pronunciation_score: float | None
    final_prosody_score: float | None
    final_pitch_score: float | None


def get_syllable_count(phrase: Phrase) -> int:
    """Return stored ``syllable_count`` when present, else derive it."""

    if phrase.syllable_count is not None:
        return phrase.syllable_count
    return len(phrase.syllables)


def aggregate_session_summary(attempts: Iterable[AttemptResult]) -> AggregatedSummaryScores:
    """Aggregate phase attempts into final session scores.

    Rule (shared prototype contract):

    1. Consider Phases 3, 4, and 5 for pronunciation/prosody; consider only
       Phases 3 and 4 for pitch.  Phase 5 pitch is exempt and can never affect
       ``final_pitch_score``.
    2. For each phase, choose the *latest passed* attempt when any passed
       attempts exist; otherwise choose the *latest attempted* attempt.
       "Latest" is ordered by ``created_at``, then ``attempt_number``, then
       ``id``.  Attempt numbering is per phase.
    3. ``final_pronunciation_score`` is the arithmetic mean of available
       pronunciation scores among the chosen Phase 3, 4, and 5 attempts.
       ``final_prosody_score`` likewise averages available prosody scores.
       ``final_pitch_score`` averages available pitch scores among chosen
       Phase 3 and 4 attempts only.
    4. Phases with no attempt, or whose chosen attempt has null scores, are
       omitted from the corresponding mean.  If no score values are available,
       the result is null.  Scores are never invented.
    """

    attempts_list = list(attempts)
    selected = [
        attempt
        for phase in _FINAL_PRONUNCIATION_PHASES
        if (attempt := _select_latest_attempt_for_phase(attempts_list, phase)) is not None
    ]

    pronunciation_values = [
        attempt.pronunciation_score
        for attempt in selected
        if attempt.pronunciation_score is not None
    ]
    prosody_values = [
        attempt.prosody_score for attempt in selected if attempt.prosody_score is not None
    ]
    pitch_values = [
        attempt.pitch_score
        for attempt in selected
        if attempt.phase_number in _FINAL_PITCH_PHASES and attempt.pitch_score is not None
    ]

    return AggregatedSummaryScores(
        final_pronunciation_score=_mean(pronunciation_values),
        final_prosody_score=_mean(prosody_values),
        final_pitch_score=_mean(pitch_values),
    )


def _select_latest_attempt_for_phase(
    attempts: Iterable[AttemptResult], phase_number: int
) -> AttemptResult | None:
    phase_attempts = [attempt for attempt in attempts if attempt.phase_number == phase_number]
    if not phase_attempts:
        return None

    passed_attempts = [attempt for attempt in phase_attempts if attempt.passed]
    pool = passed_attempts if passed_attempts else phase_attempts
    return max(pool, key=_attempt_sort_key)


def _attempt_sort_key(attempt: AttemptResult) -> tuple[float, int, str]:
    return (_created_at_epoch(attempt.created_at), attempt.attempt_number, attempt.id)


def _created_at_epoch(value: str) -> float:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return float("-inf")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def _mean(values: Iterable[float]) -> float | None:
    values_list = list(values)
    if not values_list:
        return None
    return sum(values_list) / len(values_list)
