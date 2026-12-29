"""FastAPI vocal-calibration endpoints.

Routes (prefix ``/api/v1``):

* ``POST /calibrations`` (multipart ``recording`` + optional JSON ``metadata``)
  normalizes the sustained vowel to 16 kHz mono WAV, measures comfortable F0
  (pyin median + stability), uploads the WAV to the private ``calibrations``
  bucket, and inserts a ``vocal_calibrations`` row.
* ``GET /calibrations`` lists the caller's calibrations newest first. Patients
  see their own; clinicians may filter by an approved patient with the optional
  ``patient_id`` query parameter, otherwise they see approved patients' rows.
* ``GET /calibrations/{calibration_id}`` returns the stored calibration.

All DB/storage access goes through a dependency-injected
:class:`~backend.app.services.vocal_calibration.repository.CalibrationRepository`
matching ``attempts.py`` (``get_repository`` / ``set_repository``).
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from starlette.concurrency import run_in_threadpool

from ..core.constants import API_V1_PREFIX, calibration_object_path
from ..auth import get_current_user
from ..models import ApiResponse
from ..models.dto import UserProfile
from ..services.patient_access import normalize_uuid, require_patient_access
from ..services.relationship_service import patient_ids_for_clinician
from ..services.attempt_service.attempt_service import (
    api_error,
    invalid_audio,
    invalid_metadata,
    read_upload_limited,
)
from ..services.audio_normalization.audio_normalization import (
    AudioNormalizationError,
    new_attempt_temp_directory,
    normalize_audio,
    read_normalized_wav,
    suffix_for_recording,
)
from ..services.vocal_calibration.comfortable_pitch import (
    CalibrationError,
    ComfortablePitchResult,
    estimate_comfortable_pitch,
)
from ..services.vocal_calibration.repository import (
    CalibrationRepository,
    CalibrationRepositoryUnavailable,
    SupabaseCalibrationRepository,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix=API_V1_PREFIX)

_repository: CalibrationRepository = SupabaseCalibrationRepository()
_repository_lock = threading.Lock()

CALIBRATION_MIN_DURATION_MS: float = 1_000.0
CALIBRATION_MAX_DURATION_MS: float = 15_000.0
CALIBRATION_NOT_FOUND_MESSAGE: str = (
    "No vocal calibration exists for the supplied calibration_id."
)


def get_repository() -> CalibrationRepository:
    return _repository


def set_repository(repository: CalibrationRepository) -> None:
    """Test/embedding hook; no alternate scoring or persistence logic."""

    global _repository
    with _repository_lock:
        _repository = repository


def register_calibrations_router(app: Any) -> None:
    app.include_router(router)


# ---------------------------------------------------------------------------
# Metadata parsing + safe errors
# ---------------------------------------------------------------------------


def _parse_calibration_metadata(metadata: str | None) -> str:
    if metadata is None:
        return "aah"
    try:
        raw = json.loads(metadata)
    except (TypeError, ValueError) as exc:
        raise invalid_metadata("metadata must be JSON-encoded calibration metadata.") from exc
    if not isinstance(raw, Mapping):
        raise invalid_metadata("metadata must decode to a JSON object.")
    vowel = raw.get("vowel", "aah")
    if not isinstance(vowel, str) or vowel not in ("aah", "uhh"):
        raise invalid_metadata("vowel must be 'aah' or 'uhh'.")
    return vowel


def _calibration_not_found() -> HTTPException:
    return api_error(
        status.HTTP_404_NOT_FOUND, "CALIBRATION_NOT_FOUND", CALIBRATION_NOT_FOUND_MESSAGE
    )


def _validate_uuid(calibration_id: str) -> None:
    try:
        UUID(calibration_id)
    except (ValueError, AttributeError, TypeError):
        raise _calibration_not_found()


def _normalize_and_estimate(
    original_path: Path, temp_dir: Path
) -> tuple[Path, float, ComfortablePitchResult]:
    normalized_path = temp_dir / "vowel_16k_mono.wav"
    normalized = normalize_audio(original_path, normalized_path)
    duration_ms = normalized.duration_ms
    if duration_ms + 1e-6 < CALIBRATION_MIN_DURATION_MS:
        raise AudioNormalizationError(
            "AUDIO_TOO_SHORT", "Recording is too short for calibration."
        )
    if duration_ms > CALIBRATION_MAX_DURATION_MS:
        raise AudioNormalizationError(
            "AUDIO_TOO_LONG", "Recording exceeds the calibration duration limit."
        )
    samples, sample_rate = read_normalized_wav(normalized_path)
    result = estimate_comfortable_pitch(samples, sample_rate)
    return normalized_path, duration_ms, result


def _storage_upload_failed() -> HTTPException:
    return api_error(
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "STORAGE_UPLOAD_FAILED",
        "Calibration recording upload failed.",
    )


def _database_insert_failed() -> HTTPException:
    return api_error(
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "DATABASE_INSERT_FAILED",
        "Calibration persistence failed; partial uploads were cleaned up.",
    )


def _best_effort_remove(repository: CalibrationRepository, object_path: str) -> None:
    try:
        repository.remove_calibration_recording(object_path)
    except Exception:  # noqa: BLE001,S110 - cleanup must not mask the original failure
        pass


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post(
    "/calibrations", response_model=ApiResponse, status_code=status.HTTP_201_CREATED
)
async def create_calibration(
    recording: UploadFile | None = File(default=None),  # noqa: B008 - FastAPI form upload
    metadata: str | None = Form(default=None),
    repository: CalibrationRepository = Depends(get_repository),  # noqa: B008 - FastAPI DI
    user: UserProfile = Depends(get_current_user),  # noqa: B008 - FastAPI DI
) -> ApiResponse:
    if user.role != "patient":
        raise api_error(
            status.HTTP_403_FORBIDDEN,
            "FORBIDDEN",
            "Only patients can create vocal calibrations.",
        )
    if recording is None:
        raise invalid_metadata("multipart recording file is required.")
    vowel = _parse_calibration_metadata(metadata)

    try:
        suffix = suffix_for_recording(recording.filename, recording.content_type)
    except AudioNormalizationError as exc:
        raise invalid_audio(exc.code, exc.safe_message) from exc

    content = await read_upload_limited(recording)

    temp_dir: Path | None = None
    try:
        temp_dir = new_attempt_temp_directory(prefix="calibration_")
        original_path = temp_dir / f"recording{suffix}"
        original_path.write_bytes(content)
    except OSError as exc:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise invalid_audio(
            "INVALID_AUDIO", "Recording could not be saved for secure processing."
        ) from exc
    del content

    try:
        normalized_path, duration_ms, result = await run_in_threadpool(
            _normalize_and_estimate, original_path, temp_dir
        )
    except CalibrationError as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise invalid_audio(exc.code, exc.safe_message) from exc
    except AudioNormalizationError as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        if exc.code == "FFMPEG_UNAVAILABLE":
            raise api_error(
                status.HTTP_503_SERVICE_UNAVAILABLE, "FFMPEG_UNAVAILABLE", exc.safe_message
            ) from exc
        raise invalid_audio(exc.code, exc.safe_message) from exc
    except ValueError as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise invalid_audio("INVALID_AUDIO", "Recording could not be analyzed.") from exc

    calibration_id = str(uuid4())
    logger.info(
        "calibration f0_hz=%.1f low_hz=%.1f high_hz=%.1f",
        result.f0_hz,
        result.low_hz,
        result.high_hz,
    )
    object_path = calibration_object_path(calibration_id)
    wav_bytes = normalized_path.read_bytes()

    try:
        repository.upload_calibration_recording(object_path, wav_bytes)
    except Exception as exc:  # noqa: BLE001 - safe storage failure
        _best_effort_remove(repository, object_path)
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise _storage_upload_failed() from exc

    payload = {
        "id": calibration_id,
        "patient_id": user.user_id,
        "vowel": vowel,
        "f0_hz": result.f0_hz,
        "low_hz": result.low_hz,
        "high_hz": result.high_hz,
        "interval_semitones": result.interval_semitones,
        "voiced_ratio": result.voiced_ratio,
        "stability_semitones": result.stability_semitones,
        "voiced_frame_count": result.voiced_frame_count,
        "recording_duration_ms": duration_ms,
        "recording_path": object_path,
        "extractor_version": result.extractor_version,
        "created_at": datetime.now(UTC).isoformat(),
    }
    try:
        created = repository.insert_calibration(payload)
    except Exception as exc:  # noqa: BLE001 - safe DB failure
        _best_effort_remove(repository, object_path)
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise _database_insert_failed() from exc
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return ApiResponse(
        code=status.HTTP_201_CREATED,
        message="Calibration created successfully.",
        data=created.model_dump(mode="json"),
    )


@router.get("/calibrations", response_model=ApiResponse)
async def list_calibrations(
    patient_id: str | None = Query(default=None),
    repository: CalibrationRepository = Depends(get_repository),  # noqa: B008 - FastAPI DI
    user: UserProfile = Depends(get_current_user),  # noqa: B008 - FastAPI DI
) -> ApiResponse:
    if patient_id is not None:
        normalized_id = normalize_uuid(patient_id)
        require_patient_access(user, normalized_id)
        patient_ids = [normalized_id] if normalized_id is not None else []
    elif user.role == "patient":
        patient_ids = [user.user_id]
    else:
        patient_ids = patient_ids_for_clinician(user.user_id)

    try:
        calibrations = repository.list_calibrations(patient_ids)
    except CalibrationRepositoryUnavailable as exc:
        raise api_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "SUPABASE_UNAVAILABLE",
            "Supabase persistence is unavailable.",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - safe repository failure
        raise api_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "SUPABASE_UNAVAILABLE",
            "Supabase persistence is unavailable.",
        ) from exc

    return ApiResponse(
        code=status.HTTP_200_OK,
        message="Calibrations retrieved successfully.",
        data=[calibration.model_dump(mode="json") for calibration in calibrations],
    )


@router.get("/calibrations/{calibration_id}", response_model=ApiResponse)
async def get_calibration(
    calibration_id: str,
    repository: CalibrationRepository = Depends(get_repository),  # noqa: B008 - FastAPI DI
    user: UserProfile = Depends(get_current_user),  # noqa: B008 - FastAPI DI
) -> ApiResponse:
    _validate_uuid(calibration_id)
    try:
        calibration = repository.get_calibration(calibration_id)
    except CalibrationRepositoryUnavailable as exc:
        raise api_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "SUPABASE_UNAVAILABLE",
            "Supabase persistence is unavailable.",
        ) from exc
    except Exception as exc:  # noqa: BLE001 - safe repository failure
        raise api_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "SUPABASE_UNAVAILABLE",
            "Supabase persistence is unavailable.",
        ) from exc
    if calibration is None:
        raise _calibration_not_found()
    require_patient_access(user, calibration.patient_id)
    return ApiResponse(
        code=status.HTTP_200_OK,
        message="Calibration retrieved successfully.",
        data=calibration.model_dump(mode="json"),
    )


__all__ = [
    "create_calibration",
    "get_calibration",
    "get_repository",
    "list_calibrations",
    "register_calibrations_router",
    "router",
    "set_repository",
]
