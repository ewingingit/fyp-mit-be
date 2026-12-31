"""FastAPI sessions + asynchronous local-DSP attempts.

Routes (prefix ``/api/v1``):

* ``POST   /sessions``
* ``GET    /sessions/{session_id}``
* ``POST   /sessions/{session_id}/attempts`` (multipart ``recording`` + JSON
  ``metadata`` encoded as a string; shared AttemptMetadata fields)
* ``GET    /attempts/{attempt_id}``
* ``POST   /attempts/{attempt_id}/override``

No phrase synthesis, frontend, shared-contract, or Supabase migration changes.
CPU-heavy ffmpeg/librosa/scipy work is dispatched to FastAPI's worker threadpool
through Starlette ``run_in_threadpool`` for upload validation and through
synchronous ``BackgroundTasks`` workers for evaluation.  The async endpoint
itself never runs librosa/scipy/ffmpeg work on the event loop.

This module contains only HTTP concerns: route definitions, FastAPI dependency
injection, and the response envelope.  All business logic (safe errors,
metadata parsing, upload validation, and the evaluation worker) lives in
``backend.app.services.attempt_service``.
"""

from __future__ import annotations

import shutil
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    status,
)
from starlette.concurrency import run_in_threadpool

from ..core.constants import API_V1_PREFIX, recording_object_path
from ..auth import get_current_user
from ..models import ApiResponse, SessionCreate
from ..models.dto import UserProfile
from ..services.patient_access import require_patient_access
from ..services.attempt_service.attempt_service import (
    PHRASE_NOT_FOUND_MESSAGE,
    UNKNOWN_ATTEMPT_MESSAGE,
    UNKNOWN_SESSION_MESSAGE,
    api_error,
    invalid_audio,
    invalid_metadata,
    parse_attempt_metadata,
    process_attempt_job,
    read_upload_limited,
    repository_unavailable,
    validate_upload_recording,
)
from ..services.audio_normalization.audio_normalization import (
    MIN_ACTIVE_DURATION_MS,
    MIN_TOTAL_DURATION_MS,
    AudioNormalizationError,
    new_attempt_temp_directory,
    suffix_for_recording,
)
from ..services.session_persistence.session_persistence import (
    DuplicateAttemptError,
    SessionRepository,
    SessionRepositoryError,
    SessionRepositoryUnavailable,
    SupabaseSessionRepository,
    lock_for_attempt,
    lock_for_session,
    phrase_reference_is_ready,
    refresh_session_summary,
)

router = APIRouter(prefix=API_V1_PREFIX)

_repository: SessionRepository = SupabaseSessionRepository()
_repository_lock = threading.Lock()


def get_repository() -> SessionRepository:
    return _repository


def set_repository(repository: SessionRepository) -> None:
    """Test/embedding hook; no alternate scoring or persistence logic."""

    global _repository
    with _repository_lock:
        _repository = repository


def register_attempts_router(app: Any) -> None:
    app.include_router(router)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post(
    "/sessions", response_model=ApiResponse, status_code=status.HTTP_201_CREATED
)
async def create_session(
    body: SessionCreate,
    repository: SessionRepository = Depends(get_repository),  # noqa: B008 - FastAPI dependency injection
    user: UserProfile = Depends(get_current_user),  # noqa: B008 - FastAPI dependency injection
) -> ApiResponse:
    if user.role != "patient":
        raise api_error(403, "FORBIDDEN", "Only patients can create therapy sessions.")
    phrase_id = body.phrase_id.strip()
    if not phrase_id:
        raise api_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "INVALID_METADATA",
            "phrase_id is required.",
        )

    try:
        phrase = repository.get_phrase_reference(phrase_id)
    except SessionRepositoryUnavailable as exc:
        raise repository_unavailable(exc) from exc
    except SessionRepositoryError as exc:
        raise repository_unavailable(exc) from exc
    except Exception as exc:
        raise repository_unavailable(exc) from exc

    if phrase is None:
        raise api_error(
            status.HTTP_404_NOT_FOUND, "PHRASE_NOT_FOUND", PHRASE_NOT_FOUND_MESSAGE
        )
    if phrase.get("patient_id") not in (None, user.user_id):
        raise api_error(404, "PHRASE_NOT_FOUND", PHRASE_NOT_FOUND_MESSAGE)
    if phrase.get("patient_id") is None and (
        phrase.get("calibration_id") is not None
        or phrase.get("target_low_hz") is not None
        or phrase.get("target_high_hz") is not None
    ):
        raise api_error(404, "PHRASE_NOT_FOUND", PHRASE_NOT_FOUND_MESSAGE)
    if phrase.get("patient_id") is not None and phrase.get("patient_id") != user.user_id:
        raise api_error(404, "PHRASE_NOT_FOUND", PHRASE_NOT_FOUND_MESSAGE)
    if not phrase_reference_is_ready(phrase):
        raise api_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "PHRASE_NOT_READY",
            "Phrase reference audio + syllable onset/F0 metadata is not ready.",
        )

    reference_path = str(phrase.get("reference_audio_path") or "")
    try:
        audio_ready = repository.reference_audio_exists(reference_path)
    except SessionRepositoryUnavailable as exc:
        raise repository_unavailable(exc) from exc
    except SessionRepositoryError as exc:
        raise repository_unavailable(exc) from exc
    except Exception as exc:
        raise repository_unavailable(exc) from exc
    if not audio_ready:
        raise api_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "PHRASE_NOT_READY",
            "Phrase reference audio + syllable onset/F0 metadata is not ready.",
        )

    try:
        created = repository.create_session(phrase_id, patient_id=user.user_id)
    except SessionRepositoryUnavailable as exc:
        raise repository_unavailable(exc) from exc
    except SessionRepositoryError as exc:
        raise repository_unavailable(exc) from exc
    except Exception as exc:
        raise repository_unavailable(exc) from exc
    created.phase_results = []
    return ApiResponse(
        code=status.HTTP_201_CREATED,
        message="Session created successfully.",
        data=created.model_dump(mode="json"),
    )


@router.get("/sessions/{session_id}", response_model=ApiResponse)
async def get_session(
    session_id: str,
    repository: SessionRepository = Depends(get_repository),  # noqa: B008 - FastAPI dependency injection
    user: UserProfile = Depends(get_current_user),  # noqa: B008 - FastAPI dependency injection
) -> ApiResponse:
    # Return shared SessionSummary-compatible shape; response model accepts
    # phase_results + summary fields. Unknown session is safe + structured.
    try:
        session = repository.get_session(session_id)
        if session is None:
            raise api_error(
                status.HTTP_404_NOT_FOUND, "SESSION_NOT_FOUND", UNKNOWN_SESSION_MESSAGE
            )
        patient_id = repository.get_session_patient_id(session_id)
        require_patient_access(user, patient_id)
        session.phase_results = repository.list_attempts(session_id)
    except HTTPException:
        raise
    except SessionRepositoryUnavailable as exc:
        raise repository_unavailable(exc) from exc
    except SessionRepositoryError as exc:
        raise repository_unavailable(exc) from exc
    except Exception as exc:
        raise repository_unavailable(exc) from exc
    return ApiResponse(
        code=status.HTTP_200_OK,
        message="Session retrieved successfully.",
        data=session.model_dump(mode="json"),
    )


@router.post(
    "/sessions/{session_id}/attempts",
    response_model=ApiResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_attempt(
    session_id: str,
    background_tasks: BackgroundTasks,
    recording: UploadFile | None = File(default=None),  # noqa: B008 - FastAPI form upload
    metadata: str | None = Form(default=None),
    repository: SessionRepository = Depends(get_repository),  # noqa: B008 - FastAPI dependency injection
    user: UserProfile = Depends(get_current_user),  # noqa: B008 - FastAPI dependency injection
) -> ApiResponse:
    """Create pending attempt + dispatch async local DSP; return immediately."""

    if user.role != "patient":
        raise api_error(403, "FORBIDDEN", "Only patients can submit therapy attempts.")

    if recording is None:
        raise invalid_metadata("multipart recording file is required.")
    if metadata is None:
        raise invalid_metadata("multipart metadata JSON field is required.")

    meta = parse_attempt_metadata(metadata, recording)

    try:
        session = repository.get_session(session_id)
    except SessionRepositoryUnavailable as exc:
        raise repository_unavailable(exc) from exc
    except SessionRepositoryError as exc:
        raise repository_unavailable(exc) from exc
    except Exception as exc:
        raise repository_unavailable(exc) from exc
    if session is None:
        raise api_error(
            status.HTTP_404_NOT_FOUND, "SESSION_NOT_FOUND", UNKNOWN_SESSION_MESSAGE
        )
    try:
        patient_id = repository.get_session_patient_id(session_id)
        require_patient_access(user, patient_id)
    except HTTPException:
        raise
    except SessionRepositoryUnavailable as exc:
        raise repository_unavailable(exc) from exc
    except SessionRepositoryError as exc:
        raise repository_unavailable(exc) from exc

    # Reject a client-side duplicate early; DB UNIQUE remains authoritative for
    # concurrent double-submission. No storage object can overwrite another
    # phase/attempt key.
    try:
        existing_attempts = repository.list_attempts(session_id)
    except SessionRepositoryUnavailable as exc:
        raise repository_unavailable(exc) from exc
    except SessionRepositoryError as exc:
        raise repository_unavailable(exc) from exc
    if any(
        attempt.phase_number == meta.phase_number
        and attempt.attempt_number == meta.attempt_number
        for attempt in existing_attempts
    ):
        raise api_error(
            status.HTTP_409_CONFLICT,
            "DUPLICATE_ATTEMPT",
            "attempt_number already exists for this session + phase; use the next per-phase attempt number.",
        )

    try:
        suffix = suffix_for_recording(
            recording.filename or meta.recording_filename,
            recording.content_type or meta.recording_content_type,
        )
    except AudioNormalizationError as exc:
        raise invalid_audio(exc.code, exc.safe_message) from exc

    content = await read_upload_limited(recording)

    temp_dir: Path | None = None
    try:
        temp_dir = new_attempt_temp_directory(
            prefix=f"phase_{meta.phase_number}_attempt_{meta.attempt_number}_"
        )
        original_path = temp_dir / f"recording{suffix}"
        original_path.write_bytes(content)
    except OSError as exc:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise invalid_audio(
            "INVALID_AUDIO", "Recording could not be saved for secure processing."
        ) from exc
    del content  # raw patient bytes are no longer held in memory

    # Validate real decodability + format + duration + actual trim against
    # measured audio, in a worker thread. No extension-only acceptance.
    try:
        clamped_active_start_ms, clamped_active_end_ms = await run_in_threadpool(
            validate_upload_recording,
            original_path,
            active_start_ms=meta.active_start_ms,
            active_end_ms=meta.active_end_ms,
            min_total_duration_ms=MIN_TOTAL_DURATION_MS,
            min_active_duration_ms=MIN_ACTIVE_DURATION_MS,
        )
    except HTTPException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise invalid_audio("INVALID_AUDIO", "Recording could not be decoded.") from exc

    attempt_id = str(uuid4())
    phase_number = meta.phase_number
    attempt_number = meta.attempt_number
    recording_path = recording_object_path(session_id, phase_number, attempt_number)
    payload = {
        "id": attempt_id,
        "session_id": session_id,
        "phase_number": phase_number,
        "attempt_number": attempt_number,
        "recording_path": recording_path,
        "tap_timestamps_ms": meta.tap_timestamps_ms,
        "evaluation_status": "pending",
        "pronunciation_score": None,
        "prosody_score": None,
        "pitch_score": None,
        "passed": False,
        "overridden": False,
        "error_code": None,
        "error_message": None,
        "active_start_ms": clamped_active_start_ms,
        "active_end_ms": clamped_active_end_ms,
        "recording_filename": meta.recording_filename,
        "recording_content_type": meta.recording_content_type,
        "created_at": datetime.now(UTC).isoformat(),
    }

    try:
        pending = repository.insert_attempt(payload)
    except DuplicateAttemptError as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise api_error(
            status.HTTP_409_CONFLICT,
            "DUPLICATE_ATTEMPT",
            "attempt_number already exists for this session + phase; use the next per-phase attempt number.",
        ) from exc
    except SessionRepositoryUnavailable as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise repository_unavailable(exc) from exc
    except SessionRepositoryError as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise repository_unavailable(exc) from exc
    except Exception as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise repository_unavailable(exc) from exc

    # FastAPI BackgroundTasks runs sync workers in its threadpool after the
    # pending response; librosa/scipy/ffmpeg never run on the event loop.
    background_tasks.add_task(
        process_attempt_job,
        pending.id or attempt_id,
        original_path,
        temp_dir,
        repository,
        clamped_active_start_ms,
        clamped_active_end_ms,
        phase_number,
    )
    return ApiResponse(
        code=status.HTTP_201_CREATED,
        message="Attempt submitted; evaluation is pending.",
        data=pending.model_dump(mode="json"),
    )


@router.get("/attempts/{attempt_id}", response_model=ApiResponse)
async def get_attempt(
    attempt_id: str,
    repository: SessionRepository = Depends(get_repository),  # noqa: B008 - FastAPI dependency injection
    user: UserProfile = Depends(get_current_user),  # noqa: B008 - FastAPI dependency injection
) -> ApiResponse:
    try:
        attempt = repository.get_attempt(attempt_id)
    except SessionRepositoryUnavailable as exc:
        raise repository_unavailable(exc) from exc
    except SessionRepositoryError as exc:
        raise repository_unavailable(exc) from exc
    except Exception as exc:
        raise repository_unavailable(exc) from exc
    if attempt is None:
        raise api_error(
            status.HTTP_404_NOT_FOUND, "ATTEMPT_NOT_FOUND", UNKNOWN_ATTEMPT_MESSAGE
        )
    try:
        require_patient_access(user, repository.get_session_patient_id(attempt.session_id))
    except HTTPException:
        raise
    except SessionRepositoryUnavailable as exc:
        raise repository_unavailable(exc) from exc
    except SessionRepositoryError as exc:
        raise repository_unavailable(exc) from exc
    return ApiResponse(
        code=status.HTTP_200_OK,
        message="Attempt retrieved successfully.",
        data=attempt.model_dump(mode="json"),
    )


@router.post("/attempts/{attempt_id}/override", response_model=ApiResponse)
async def override_attempt(
    attempt_id: str,
    repository: SessionRepository = Depends(get_repository),  # noqa: B008 - FastAPI dependency injection
    user: UserProfile = Depends(get_current_user),  # noqa: B008 - FastAPI dependency injection
) -> ApiResponse:
    """Skip / Override: passed+overridden only; no DSP scores are fabricated.

    Patients may skip their own attempts; clinicians may override attempts for
    patients they have an approved relationship with.
    """

    attempt_lock = lock_for_attempt(attempt_id)
    with attempt_lock:
        try:
            current = repository.get_attempt(attempt_id)
        except SessionRepositoryUnavailable as exc:
            raise repository_unavailable(exc) from exc
        except SessionRepositoryError as exc:
            raise repository_unavailable(exc) from exc
        except Exception as exc:
            raise repository_unavailable(exc) from exc
        if current is None:
            raise api_error(
                status.HTTP_404_NOT_FOUND, "ATTEMPT_NOT_FOUND", UNKNOWN_ATTEMPT_MESSAGE
            )
        try:
            patient_id = repository.get_session_patient_id(current.session_id)
        except SessionRepositoryUnavailable as exc:
            raise repository_unavailable(exc) from exc
        except SessionRepositoryError as exc:
            raise repository_unavailable(exc) from exc
        if not patient_id:
            raise api_error(404, "ATTEMPT_NOT_FOUND", UNKNOWN_ATTEMPT_MESSAGE)
        if user.user_id != patient_id:
            require_patient_access(user, patient_id)

        try:
            updated = repository.update_attempt(
                attempt_id,
                {
                    "passed": True,
                    "overridden": True,
                    # Deliberately no evaluation_status/score/error changes.
                },
            )
        except SessionRepositoryUnavailable as exc:
            raise repository_unavailable(exc) from exc
        except SessionRepositoryError as exc:
            raise repository_unavailable(exc) from exc
        except Exception as exc:
            raise repository_unavailable(exc) from exc

        session_id = current.session_id or updated.session_id
        try:
            with lock_for_session(session_id):
                refresh_session_summary(
                    repository, session_id, session_lock=lock_for_session(session_id)
                )
        except SessionRepositoryUnavailable as exc:
            raise repository_unavailable(exc) from exc
        except SessionRepositoryError as exc:
            raise repository_unavailable(exc) from exc
        except Exception as exc:
            raise repository_unavailable(exc) from exc

    # Return truthful attempt state, including any actual measured scores or
    # failed evaluation error; only passed + overridden changed.
    try:
        latest = repository.get_attempt(attempt_id)
    except SessionRepositoryUnavailable as exc:
        raise repository_unavailable(exc) from exc
    except SessionRepositoryError as exc:
        raise repository_unavailable(exc) from exc
    except Exception as exc:
        raise repository_unavailable(exc) from exc
    result = latest or updated
    return ApiResponse(
        code=status.HTTP_200_OK,
        message="Attempt overridden successfully.",
        data=result.model_dump(mode="json"),
    )


__all__ = [
    "create_attempt",
    "create_session",
    "get_attempt",
    "get_repository",
    "get_session",
    "override_attempt",
    "process_attempt_job",
    "register_attempts_router",
    "router",
    "set_repository",
]
