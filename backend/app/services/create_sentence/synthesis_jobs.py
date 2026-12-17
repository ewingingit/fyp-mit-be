"""Synthesis job management for the external DiffSinger workflow (FR-06/FR-08).

Approach A (external synthesis) cannot return a completed WAV from the phrase
endpoint, so synthesis is modelled as a job with identifiable states:

    Pending -> Project Ready -> Awaiting Render -> Rendered -> Completed
                                                       |-> Failed

The backend generates the OpenUTAU project and records a job in ``awaiting
render`` state.  After an operator renders and exports a WAV, the import
endpoint validates and registers the audio, then marks the job ``completed``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel

from ..constants import (
    AUDIO_MIME_TYPE,
    REFERENCE_OBJECT_PATH_TEMPLATE,
)
from ..supabase_client import get_supabase_client
from .wav_validation import (
    SynthesisError,
    normalize_to_contract_wav,
    validate_wav_bytes,
)

SynthesisJobStatus = Literal[
    "pending",
    "project_ready",
    "awaiting_render",
    "rendered",
    "completed",
    "failed",
]

_JOB_SELECT_COLUMNS = (
    "id,phrase_id,status,project_path,reference_audio_path,duration_ms,"
    "error_code,error_message,created_at,updated_at"
)


class SynthesisJob(BaseModel):
    """Persistent synthesis job record."""

    job_id: str
    phrase_id: str
    status: SynthesisJobStatus
    project_path: str | None = None
    reference_audio_path: str | None = None
    duration_ms: float | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: str
    updated_at: str


class SynthesisJobResponse(BaseModel):
    """API-visible job status plus (when completed) audio metadata."""

    phrase_id: str
    job_id: str
    status: SynthesisJobStatus
    project_path: str | None = None
    audio_url: str | None = None
    duration_ms: float | None = None
    syllables: list[dict] | None = None
    error_code: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class RegisteredAudio:
    """Result of validating + registering an exported DiffSinger WAV."""

    object_path: str
    duration_ms: float


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _row_to_job(row: dict) -> SynthesisJob:
    return SynthesisJob(
        job_id=str(row.get("id") or ""),
        phrase_id=str(row.get("phrase_id") or ""),
        status=str(row.get("status") or "pending"),
        project_path=_none_or_str(row.get("project_path")),
        reference_audio_path=_none_or_str(row.get("reference_audio_path")),
        duration_ms=_optional_float(row.get("duration_ms")),
        error_code=_none_or_str(row.get("error_code")),
        error_message=_none_or_str(row.get("error_message")),
        created_at=str(row.get("created_at") or _now()),
        updated_at=str(row.get("updated_at") or _now()),
    )


def _none_or_str(value: Any) -> str | None:
    return str(value) if value is not None else None


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None  # NaN -> None


def _as_rows(data: Any) -> list[dict]:
    if isinstance(data, dict):
        return [data] if "id" in data else []
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    return []


def create_job(
    phrase_id: str,
    *,
    status: SynthesisJobStatus = "awaiting_render",
    project_path: str | None = None,
) -> SynthesisJob:
    """Insert a new synthesis job row and return it."""

    job_id = str(uuid4())
    timestamp = _now()
    payload = {
        "id": job_id,
        "phrase_id": phrase_id,
        "status": status,
        "project_path": project_path,
        "reference_audio_path": None,
        "duration_ms": None,
        "error_code": None,
        "error_message": None,
        "created_at": timestamp,
        "updated_at": timestamp,
    }
    client = get_supabase_client()
    response = (
        client.from_("synthesis_jobs")
        .insert(payload)
        .select(_JOB_SELECT_COLUMNS)
        .single()
        .execute()
    )
    rows = _as_rows(response.data if response else None)
    if not rows:
        raise RuntimeError("Synthesis job insert returned no row.")
    return _row_to_job(rows[0])


def get_job(job_id: str) -> SynthesisJob | None:
    """Fetch a job by id, or ``None``."""

    client = get_supabase_client()
    response = (
        client.from_("synthesis_jobs")
        .select(_JOB_SELECT_COLUMNS)
        .eq("id", job_id)
        .maybe_single()
        .execute()
    )
    rows = _as_rows(response.data if response else None)
    return _row_to_job(rows[0]) if rows else None


def update_job(job_id: str, **fields: Any) -> SynthesisJob:
    """Update a job's mutable fields and return the refreshed row."""

    client = get_supabase_client()
    client.from_("synthesis_jobs").update(fields).eq("id", job_id).execute()
    refreshed = get_job(job_id)
    if refreshed is None:
        raise RuntimeError("Synthesis job disappeared after update.")
    return refreshed


def fail_job(job_id: str, error_code: str, error_message: str) -> SynthesisJob:
    """Mark a job failed with a machine-readable code."""

    return update_job(
        job_id,
        status="failed",
        error_code=error_code,
        error_message=error_message,
        updated_at=_now(),
    )


def upload_intoned_audio(phrase_id: str, wav_bytes: bytes) -> str:
    """Upload validated reference WAV to the private ``phrases`` bucket.

    Returns the bucket-relative object path (``{phrase_id}/ref_55bpm.wav``).
    """

    if not wav_bytes:
        raise SynthesisError("Cannot upload empty WAV bytes.")
    object_path = REFERENCE_OBJECT_PATH_TEMPLATE.format(phrase_id=phrase_id)
    client = get_supabase_client()
    try:
        client.storage.from_("phrases").upload(  # type: ignore[call-arg]
            object_path,
            wav_bytes,
            {"content-type": AUDIO_MIME_TYPE, "x-upsert": "false"},
        )
    except Exception as exc:
        raise SynthesisError("Supabase storage upload failed.") from exc
    return object_path


def _update_phrase_audio_path(phrase_id: str, object_path: str) -> None:
    client = get_supabase_client()
    client.from_("phrases").update({"reference_audio_path": object_path}).eq("id", phrase_id).execute()


def register_completed_audio(
    job: SynthesisJob,
    wav_bytes: bytes,
) -> RegisteredAudio:
    """Validate, normalize, upload, and associate a WAV with its phrase.

    Raises :class:`SynthesisError` when the WAV is invalid; the job is left in
    its current state by the caller (which marks it failed).
    """

    validated = validate_wav_bytes(wav_bytes)
    normalized = normalize_to_contract_wav(validated.samples, validated.sample_rate)
    object_path = upload_intoned_audio(job.phrase_id, normalized)
    _update_phrase_audio_path(job.phrase_id, object_path)
    return RegisteredAudio(object_path=object_path, duration_ms=validated.duration_ms)


def import_wav_and_complete(
    job_id: str,
    *,
    wav_bytes: bytes | None = None,
    wav_path: str | Path | None = None,
) -> SynthesisJobResponse:
    """Import an exported WAV, register it, and complete the job (FR-06/07)."""

    job = get_job(job_id)
    if job is None:
        raise KeyError(job_id)

    if wav_bytes is None and wav_path is not None:
        path = Path(wav_path)
        if not path.is_file():
            raise SynthesisError(f"Imported WAV not found at {path}.")
        wav_bytes = path.read_bytes()
    if not wav_bytes:
        raise SynthesisError("No WAV bytes were supplied for import.")

    registered = register_completed_audio(job, wav_bytes)
    completed = update_job(
        job_id,
        status="completed",
        reference_audio_path=registered.object_path,
        duration_ms=registered.duration_ms,
        error_code=None,
        error_message=None,
        updated_at=_now(),
    )
    return job_response(completed, include_audio=True)


def job_response(job: SynthesisJob, *, include_audio: bool = False) -> SynthesisJobResponse:
    """Build the API response for a job, optionally embedding audio metadata."""

    syllables: list[dict] | None = None
    audio_url: str | None = job.reference_audio_path if job.status == "completed" else None
    duration_ms: float | None = job.duration_ms if job.status == "completed" else None

    if include_audio and job.status == "completed":
        syllables = _phrase_syllable_payloads(job.phrase_id)

    return SynthesisJobResponse(
        phrase_id=job.phrase_id,
        job_id=job.job_id,
        status=job.status,
        project_path=job.project_path,
        audio_url=audio_url,
        duration_ms=duration_ms,
        syllables=syllables,
        error_code=job.error_code,
        error_message=job.error_message,
    )


def _phrase_syllable_payloads(phrase_id: str) -> list[dict] | None:
    """Fetch per-syllable pitch/stress metadata for a completed job (FR-07.1)."""

    client = get_supabase_client()
    response = (
        client.from_("phrases")
        .select("syllables,reference_f0_hz")
        .eq("id", phrase_id)
        .maybe_single()
        .execute()
    )
    rows = _as_rows(response.data if response else None)
    if not rows:
        return None
    row = rows[0]
    f0s = _number_list(row.get("reference_f0_hz"))
    return _syllable_payloads(row, f0s)


def _syllable_payloads(row: dict, f0s: list[float]) -> list[dict] | None:
    import json

    value = row.get("syllables")
    items = value if isinstance(value, list) else json.loads(value) if isinstance(value, str) else []
    if not isinstance(items, list):
        return None
    result: list[dict] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        pitch_hz = f0s[index] if index < len(f0s) else None
        result.append(
            {
                "syllable": str(item.get("text") or ""),
                "stressed": item.get("stress") == "high",
                "pitch_hz": pitch_hz,
            }
        )
    return result


def _number_list(value: Any) -> list[float]:
    import json
    import math

    items = value if isinstance(value, list) else json.loads(value) if isinstance(value, str) else []
    if not isinstance(items, list):
        return []
    numbers: list[float] = []
    for item in items:
        try:
            number = float(item)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            numbers.append(number)
    return numbers
