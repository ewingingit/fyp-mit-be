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

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..core.constants import (
    PHRASE_BPM_MAX,
    PHRASE_BPM_MIN,
    PHRASE_PREVIEW_BPM_MAX,
    PHRASE_PREVIEW_BPM_MIN,
    PROFILE_DISPLAY_NAME_MAX_LENGTH,
)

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
    bpm: float | None = Field(
        default=None, ge=PHRASE_BPM_MIN, le=PHRASE_BPM_MAX
    )
    """Optional tempo; defaults to 55 BPM when omitted."""


class PhrasePreviewCreate(BaseModel):
    """Request body for transient ``POST /api/v1/phrases/preview``.

    Mirrors only the phrase-create inputs that affect synthesized audio:
    normalized ``text``, optional ``bpm`` (25-70, default 55), and optional
    ``calibration_id`` resolved exactly like phrase creation. No persistence
    fields (``question_prompt`` etc.) are accepted or stored.
    """

    text: str = Field(min_length=1)
    calibration_id: str | None = None
    bpm: float | None = Field(
        default=None, ge=PHRASE_PREVIEW_BPM_MIN, le=PHRASE_PREVIEW_BPM_MAX
    )
    """Optional tempo; defaults to 55 BPM when omitted (preview range 25-70)."""


class SessionCreate(BaseModel):
    """Request body for ``POST /api/v1/sessions``."""

    phrase_id: str


class AuthSignup(BaseModel):
    email: str
    password: str = Field(min_length=12, max_length=128)
    role: Literal["patient", "clinician"]

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        normalized = value.strip().casefold()
        if len(normalized) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", normalized):
            raise ValueError("email must be a valid email address")
        return normalized


class AuthLogin(BaseModel):
    email: str
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        normalized = value.strip().casefold()
        if len(normalized) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", normalized):
            raise ValueError("email must be a valid email address")
        return normalized


class AuthRefresh(BaseModel):
    refresh_token: str = Field(min_length=1, max_length=4096)


class ClinicianPatientRequestCreate(BaseModel):
    patient_id: str


class ClinicianPatientRequest(BaseModel):
    id: str
    clinician_id: str
    patient_id: str
    status: Literal["pending", "approved", "rejected", "revoked"]
    created_at: str
    updated_at: str
    responded_at: str | None = None
    clinician_display_name: str | None = None
    patient_display_name: str | None = None


class UserProfile(BaseModel):
    user_id: str
    email: str
    role: Literal["patient", "clinician"]
    display_name: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class ProfileUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_name: str | None

    @field_validator("display_name")
    @classmethod
    def normalize_display_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = " ".join(value.split())
        if not normalized:
            return None
        if len(normalized) > PROFILE_DISPLAY_NAME_MAX_LENGTH:
            raise ValueError(
                f"display_name must be at most {PROFILE_DISPLAY_NAME_MAX_LENGTH} characters"
            )
        if any(not char.isprintable() for char in normalized):
            raise ValueError("display_name must not contain control characters")
        return normalized


class AuthResult(BaseModel):
    authenticated: bool
    access_token: str | None = None
    refresh_token: str | None = None
    token_type: str | None = None
    expires_in: int | None = None
    expires_at: int | None = None
    profile: UserProfile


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
    "AuthLogin",
    "AuthRefresh",
    "AuthResult",
    "AuthSignup",
    "ClinicianPatientRequest",
    "ClinicianPatientRequestCreate",
    "ProfileUpdate",
    "UserProfile",
    "AttemptMetadata",
    "AttemptPhaseNumber",
    "ErrorDetail",
    "ErrorResponse",
    "PhraseCreate",
    "PhrasePreviewCreate",
    "SessionCreate",
    "SyllableStress",
]
