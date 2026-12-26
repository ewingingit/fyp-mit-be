"""API data transfer objects (DTOs) for the MIT prototype.

These models define the *accepted parameters* and response shapes for the
HTTP API.  They are intentionally separate from the persistence schemas in
``backend.app.db.schemas`` so that API contracts and database columns can
evolve independently.

The data flow is:

    API request (JSON)  ->  DTO validation  ->  service/repository  ->  DB row
    DB row              ->  domain model    ->  DTO response         ->  API response
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

SyllableStress = Literal["low", "high"]
AttemptPhaseNumber = Literal[3, 4, 5]


class ApiResponse(BaseModel):
    """Standard JSON envelope for every API response.

    ``code`` mirrors the HTTP status code (200, 201, 404, 422, 500, ...).
    ``message`` is a human-readable success/error string; error messages are
    prefixed with their semantic code (e.g. ``PHRASE_NOT_FOUND: ...``).
    ``data`` carries the response payload (``None`` on error).
    """

    code: int
    message: str
    data: Any = None


class ErrorDetail(BaseModel):
    """Machine-readable error payload inside FastAPI ``detail``."""

    code: str
    message: str


class ErrorResponse(BaseModel):
    """Structured API error envelope."""

    detail: ErrorDetail


class PhraseCreate(BaseModel):
    """Request body for ``POST /api/v1/phrases``.

    ``question_prompt`` is optional; the backend supplies
    ``backend.app.constants.DEFAULT_QUESTION_PROMPT`` when omitted or null.
    ``calibration_id`` is optional; when supplied, the phrase is rendered with
    the stored calibration's low/high melody targets instead of the default
    ``F_LOW_HZ``/``F_HIGH_HZ``.
    """

    text: str = Field(min_length=1)
    question_prompt: str | None = None
    calibration_id: str | None = None
    bpm: float | None = Field(default=None, ge=30.0, le=200.0)
    """Optional tempo; defaults to 55 BPM when omitted."""


class SessionCreate(BaseModel):
    """Request body for ``POST /api/v1/sessions``."""

    phrase_id: str


class AttemptMetadata(BaseModel):
    """Non-file metadata submitted alongside a phase recording."""

    phase_number: AttemptPhaseNumber
    attempt_number: int = Field(gt=0)
    tap_timestamps_ms: list[float]
    active_start_ms: float = Field(ge=0)
    active_end_ms: float = Field(ge=0)
    recording_filename: str | None = None
    recording_content_type: str | None = None

    @model_validator(mode="after")
    def check_active_window(self) -> AttemptMetadata:
        if self.active_end_ms < self.active_start_ms:
            raise ValueError("active_end_ms must be greater than or equal to active_start_ms")
        return self


__all__ = [
    "ApiResponse",
    "AttemptMetadata",
    "AttemptPhaseNumber",
    "ErrorDetail",
    "ErrorResponse",
    "PhraseCreate",
    "SessionCreate",
    "SyllableStress",
]
