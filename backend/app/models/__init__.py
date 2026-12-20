"""DTO/persistence layer: Pydantic schemas, type aliases, and helpers.

This package is the canonical home for the backend's data models.  Import
schemas and their type aliases directly from here::

    from backend.app.models import Phrase, AttemptResult, aggregate_session_summary
    from backend.app.models import PhraseCreate, SessionCreate, AttemptMetadata  # API contracts

API-facing request/response contracts live in :mod:`backend.app.models.dto`.
Persistence/domain models live in :mod:`backend.app.db.schemas`.

The legacy ``backend.app.core.contracts`` module has been removed;
canonical definitions live in :mod:`backend.app.models.dto` and
:mod:`backend.app.db.schemas`.
"""

from .dto import (
    ApiResponse,
    AttemptMetadata,
    ErrorDetail,
    ErrorResponse,
    PhraseCreate,
    SessionCreate,
    SyllableStress,
    AttemptPhaseNumber,
)
from ..db.schemas import (
    AggregatedSummaryScores,
    AttemptResult,
    EvaluationStatus,
    PhaseNumber,
    Phrase,
    SessionStatus,
    SessionSummary,
    Syllable,
    TherapySession,
    VocalCalibration,
    aggregate_session_summary,
    get_syllable_count,
)

__all__ = [
    "AggregatedSummaryScores",
    "ApiResponse",
    "AttemptMetadata",
    "AttemptPhaseNumber",
    "AttemptResult",
    "ErrorDetail",
    "ErrorResponse",
    "EvaluationStatus",
    "PhaseNumber",
    "Phrase",
    "PhraseCreate",
    "SessionCreate",
    "SessionStatus",
    "SessionSummary",
    "Syllable",
    "SyllableStress",
    "TherapySession",
    "VocalCalibration",
    "aggregate_session_summary",
    "get_syllable_count",
]
