"""FastAPI phrase + synthesis-job endpoints for external DiffSinger synthesis.

Routes (mounted under shared API prefix ``/api/v1``):

- ``POST /api/v1/phrases`` — validate text, build the structured synthesis
  representation, generate an OpenUTAU USTX project, persist the phrase, and
  create a synthesis job in ``awaiting_render`` state (FR-06/FR-08).  Returns a
  :class:`~backend.app.services.synthesis_jobs.SynthesisJobResponse` rather than
  a completed WAV.
- ``GET /api/v1/phrases`` — list stored phrases.
- ``GET /api/v1/phrases/{phrase_id}/reference-audio`` — stream registered audio.
- ``GET /api/v1/synthesis-jobs`` — list synthesis jobs.
- ``GET /api/v1/synthesis-jobs/{job_id}`` — current job status.
- ``POST /api/v1/synthesis-jobs/{job_id}/import`` — import + validate + register
  an exported DiffSinger WAV, completing the job (FR-07).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse

from ..constants import (
    API_V1_PREFIX,
    AUDIO_MIME_TYPE,
    BPM,
    DEFAULT_INTERVAL_SEMITONES,
    DEFAULT_QUESTION_PROMPT,
    F_LOW_HZ,
    REFERENCE_OBJECT_PATH_TEMPLATE,
    SUPPORTED_INTERVAL_SEMITONES,
)
from ..contracts import Phrase, PhraseCreate, Syllable, SyllableStress
from ..services.openutau_project import (
    OpenUtauProjectError,
    OpenUtauProjectGenerator,
    audio_import_path_for,
    load_voicebank_config,
)
from ..services.structured_phrase import (
    StructuredPhraseError,
    build_structured_phrase,
)
from ..services.synthesis_jobs import (
    SynthesisJob,
    SynthesisJobResponse,
    _row_to_job,
    create_job,
    fail_job,
    get_job,
    import_wav_and_complete,
    job_response,
)
from ..services.syllable_stress import SyllableStressService
from ..services.wav_validation import SynthesisDependencyError, SynthesisError
from ..supabase_client import get_supabase_client

router = APIRouter(prefix=API_V1_PREFIX)

_MAX_PHRASE_LENGTH: int = 200
_MAX_QUESTION_PROMPT_LENGTH: int = 500
_MAX_SYLLABLES: int = 32
_BPM: int = BPM
_SYNTHESIS_ERROR_STATUS: int = 500
_SYNTHESIS_DEPENDENCY_STATUS: int = 503

_PHRASE_SELECT_COLUMNS = (
    "id,text,question_prompt,bpm,syllables,syllable_onsets_ms,reference_f0_hz,"
    "reference_audio_path,created_at"
)


def register_phrases_router(app: FastAPI) -> None:
    """Additive router registration hook for the app entry point."""

    app.include_router(router)


# ---------------------------------------------------------------------------
# Structured errors / normalization
# ---------------------------------------------------------------------------


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


def _invalid_phrase(message: str) -> HTTPException:
    return _error(422, "INVALID_PHRASE", message)


def _normalize_text(value: str) -> str:
    return " ".join(value.strip().split())


def _resolve_question_prompt(value: str | None) -> str:
    if value is None:
        return DEFAULT_QUESTION_PROMPT
    prompt = _normalize_text(value)
    return prompt if prompt else DEFAULT_QUESTION_PROMPT


def _validate_phrase_text(raw_text: str) -> str:
    if not isinstance(raw_text, str):
        raise _invalid_phrase("Phrase text must be a string.")
    text = _normalize_text(raw_text)
    if not text:
        raise _invalid_phrase("Phrase text must be a non-empty string.")
    if "\x00" in text:
        raise _invalid_phrase("Phrase text contains an invalid NUL character.")
    if len(text) > _MAX_PHRASE_LENGTH:
        raise _invalid_phrase(f"Phrase text exceeds {_MAX_PHRASE_LENGTH} characters.")
    try:
        syllable_count = SyllableStressService().plan(text).syllable_count
    except Exception as exc:
        raise _invalid_phrase("Phrase text could not be syllabified.") from exc
    if syllable_count == 0:
        raise _invalid_phrase("Phrase text must contain at least one syllable.")
    if syllable_count > _MAX_SYLLABLES:
        raise _invalid_phrase(
            f"Phrase has {syllable_count} syllables; prototype maximum is {_MAX_SYLLABLES}."
        )
    return text


def _validate_question_prompt(value: str | None) -> str:
    if value is not None and not isinstance(value, str):
        raise _invalid_phrase("question_prompt must be a string when provided.")
    prompt = _resolve_question_prompt(value)
    if len(prompt) > _MAX_QUESTION_PROMPT_LENGTH:
        raise _invalid_phrase(f"question_prompt exceeds {_MAX_QUESTION_PROMPT_LENGTH} characters.")
    return prompt


# ---------------------------------------------------------------------------
# JSONB / Supabase row helpers
# ---------------------------------------------------------------------------


def _as_rows(response_data: Any) -> list[dict]:
    if isinstance(response_data, dict):
        if "id" in response_data or "text" in response_data:
            return [response_data]
        return []
    if isinstance(response_data, list):
        return [row for row in response_data if isinstance(row, dict)]
    return []


def _json_array(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return []
        return decoded if isinstance(decoded, list) else []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []


def _number_list(value: Any) -> list[float]:
    numbers: list[float] = []
    for item in _json_array(value):
        if isinstance(item, bool) or not isinstance(item, (int, float, str)):
            continue
        try:
            number = float(item)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            numbers.append(number)
    return numbers


def _syllable_stress(value: Any) -> SyllableStress:
    return "high" if value == "high" else "low"


def _syllables(value: Any) -> list[Syllable]:
    syllables: list[Syllable] = []
    for item in _json_array(value):
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "")
        if not text:
            continue
        onset_raw = item.get("onset_ms", 0.0)
        try:
            onset_ms = float(onset_raw or 0.0)
        except (TypeError, ValueError):
            onset_ms = 0.0
        syllables.append(
            Syllable(
                text=text,
                stress=_syllable_stress(item.get("stress")),
                onset_ms=onset_ms,
            )
        )
    return syllables


def _row_to_phrase(row: dict) -> Phrase:
    syllable_items = _syllables(row.get("syllables"))
    onsets = _number_list(row.get("syllable_onsets_ms"))
    f0s = _number_list(row.get("reference_f0_hz"))
    reference_audio_path = row.get("reference_audio_path")
    created_at = str(row.get("created_at") or datetime.now(UTC).isoformat())
    return Phrase(
        id=str(row.get("id") or ""),
        text=str(row.get("text") or ""),
        question_prompt=str(row.get("question_prompt") or DEFAULT_QUESTION_PROMPT),
        bpm=_BPM,
        syllables=syllable_items,
        syllable_onsets_ms=onsets,
        reference_f0_hz=f0s,
        reference_audio_path=str(reference_audio_path) if reference_audio_path else None,
        created_at=created_at,
        syllable_count=len(syllable_items) if syllable_items else None,
    )


def _find_phrase_by_text(text: str) -> Phrase | None:
    client = get_supabase_client()
    response = client.from_("phrases").select(_PHRASE_SELECT_COLUMNS).eq("text", text).limit(1).execute()
    rows = _as_rows(response.data)
    return _row_to_phrase(rows[0]) if rows else None


def _insert_phrase(
    text: str,
    question_prompt: str,
    syllables: list[dict],
    onsets: list[float],
    f0s: list[float],
    object_path: str | None,
    phrase_id: str | None = None,
    created_at: str | None = None,
) -> dict:
    """Insert a phrase row; JSONB payloads are real arrays, never JSON strings."""

    reserved_id = phrase_id or str(uuid4())
    timestamp = created_at or datetime.now(UTC).isoformat()
    payload = {
        "id": reserved_id,
        "text": text,
        "question_prompt": question_prompt,
        "bpm": _BPM,
        "syllables": syllables,
        "syllable_onsets_ms": [float(value) for value in onsets],
        "reference_audio_path": object_path,
        "reference_f0_hz": [float(value) for value in f0s],
        "created_at": timestamp,
    }
    client = get_supabase_client()
    response = (
        client.from_("phrases")
        .insert(payload)
        .select(_PHRASE_SELECT_COLUMNS)
        .single()
        .execute()
    )
    data = response.data
    if isinstance(data, list):
        returned = data[0] if data else {}
    elif isinstance(data, dict):
        returned = data
    else:
        returned = {}
    if not returned:
        raise RuntimeError("Phrase insert returned no row.")
    return {**payload, **returned}


def _remove_storage_object(phrase_id: str) -> None:
    """Best-effort cleanup of only this request's generated object."""

    try:
        client = get_supabase_client()
        object_path = REFERENCE_OBJECT_PATH_TEMPLATE.format(phrase_id=phrase_id)
        client.storage.from_("phrases").remove([object_path])
    except Exception:  # noqa: BLE001,S110 - cleanup must not mask original failure
        pass


def _remove_phrase_record(phrase_id: str) -> None:
    """Best-effort cleanup of only this request's DB row on partial failure."""

    try:
        client = get_supabase_client()
        client.from_("phrases").delete().eq("id", phrase_id).execute()
    except Exception:  # noqa: BLE001,S110 - cleanup must not mask original failure
        pass


def _remove_job_record(job_id: str) -> None:
    try:
        client = get_supabase_client()
        client.from_("synthesis_jobs").delete().eq("id", job_id).execute()
    except Exception:  # noqa: BLE001,S110 - cleanup must not mask original failure
        pass


def _get_stored_phrase(phrase_id: str) -> Phrase | None:
    client = get_supabase_client()
    response = client.from_("phrases").select(_PHRASE_SELECT_COLUMNS).eq("id", phrase_id).maybe_single().execute()
    rows = _as_rows(response.data if response else None)
    return _row_to_phrase(rows[0]) if rows else None


def _cleanup_partial_phrase(phrase_id: str, *, db_row_may_exist: bool) -> None:
    _remove_storage_object(phrase_id)
    if db_row_may_exist:
        _remove_phrase_record(phrase_id)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/phrases", status_code=status.HTTP_202_ACCEPTED)
async def create_phrase_endpoint(body: PhraseCreate) -> SynthesisJobResponse:
    """Create a phrase, generate its OpenUTAU project, and return a synthesis job."""

    text = _validate_phrase_text(body.text)
    question_prompt = _validate_question_prompt(body.question_prompt)

    baseline_f0_hz = body.baseline_f0_hz if body.baseline_f0_hz is not None else F_LOW_HZ
    interval = (
        body.interval_semitones if body.interval_semitones is not None else DEFAULT_INTERVAL_SEMITONES
    )
    if interval not in SUPPORTED_INTERVAL_SEMITONES:
        raise _invalid_phrase(
            f"Unsupported interval {interval}; expected one of {SUPPORTED_INTERVAL_SEMITONES}."
        )
    if body.bpm is not None and body.bpm != _BPM:
        raise _invalid_phrase(f"Prototype reference tempo is fixed at {_BPM} BPM.")

    config = load_voicebank_config()
    if not config.configured:
        raise _error(
            _SYNTHESIS_DEPENDENCY_STATUS,
            "SYNTHESIS_UNAVAILABLE",
            "No DiffSinger voicebank is configured; set OPENUTAU_SINGER.",
        )

    try:
        structured = build_structured_phrase(
            text,
            baseline_f0_hz=baseline_f0_hz,
            interval_semitones=interval,
            bpm=_BPM,
            voicebank_id=config.singer,
            stress_service=SyllableStressService(),
            custom_syllable_stress=body.custom_syllable_stress,
        )
    except StructuredPhraseError as exc:
        raise _invalid_phrase(str(exc)) from exc

    phrase_id = str(uuid4())
    try:
        project_path = OpenUtauProjectGenerator(config).write(structured, phrase_id)
    except OpenUtauProjectError as exc:
        raise _error(
            _SYNTHESIS_DEPENDENCY_STATUS,
            "SYNTHESIS_UNAVAILABLE",
            "OpenUTAU project generation failed.",
        ) from exc
    except Exception as exc:
        raise _error(
            _SYNTHESIS_ERROR_STATUS,
            "SYNTHESIS_FAILED",
            "OpenUTAU project generation failed.",
        ) from exc

    syllables = [
        {
            "text": syllable.text,
            "stress": "high" if syllable.stressed else "low",
            "onset_ms": syllable.onset_ms,
        }
        for syllable in structured.syllables
    ]
    onsets = [syllable.onset_ms for syllable in structured.syllables]
    f0s = [syllable.f0_hz for syllable in structured.syllables]
    n = len(syllables)
    if not (n == len(onsets) == len(f0s)) or n == 0:
        raise _error(_SYNTHESIS_ERROR_STATUS, "SYNTHESIS_FAILED", "Syllable metadata counts did not match.")

    try:
        _insert_phrase(
            text=text,
            question_prompt=question_prompt,
            syllables=syllables,
            onsets=onsets,
            f0s=f0s,
            object_path=None,
            phrase_id=phrase_id,
            created_at=datetime.now(UTC).isoformat(),
        )
    except Exception as exc:
        raise _error(
            _SYNTHESIS_ERROR_STATUS,
            "DATABASE_INSERT_FAILED",
            "Generated phrase persistence failed.",
        ) from exc

    try:
        job = create_job(phrase_id, status="awaiting_render", project_path=str(project_path))
    except Exception as exc:
        _cleanup_partial_phrase(phrase_id, db_row_may_exist=True)
        raise _error(
            _SYNTHESIS_ERROR_STATUS,
            "SYNTHESIS_FAILED",
            "Synthesis job creation failed; phrase was rolled back.",
        ) from exc

    return job_response(job)


@router.get("/phrases")
async def list_phrases_endpoint() -> list[Phrase]:
    client = get_supabase_client()
    response = client.from_("phrases").select(_PHRASE_SELECT_COLUMNS).order("created_at", desc=False).execute()
    return [_row_to_phrase(row) for row in _as_rows(response.data)]


@router.get("/phrases/{phrase_id}/reference-audio")
async def get_reference_audio_endpoint(phrase_id: str) -> StreamingResponse:
    try:
        phrase = _get_stored_phrase(phrase_id)
    except Exception as exc:
        raise _error(500, "STORAGE_AUDIO_UNAVAILABLE", "Generated reference audio could not be retrieved.") from exc
    if phrase is None:
        raise _error(404, "PHRASE_NOT_FOUND", "No therapy phrase exists for the supplied phrase_id.")
    if not phrase.reference_audio_path:
        raise _error(404, "REFERENCE_AUDIO_NOT_READY", "Generated reference audio is not ready for this phrase.")

    client = get_supabase_client()
    try:
        audio_bytes = client.storage.from_("phrases").download(str(phrase.reference_audio_path))
    except Exception as exc:
        raise _error(500, "STORAGE_AUDIO_UNAVAILABLE", "Generated reference audio could not be retrieved.") from exc

    if isinstance(audio_bytes, (bytearray, memoryview)):
        content_bytes = bytes(audio_bytes)
    elif isinstance(audio_bytes, bytes):
        content_bytes = audio_bytes
    else:
        content_bytes = bytes(audio_bytes) if audio_bytes is not None else b""
    if not content_bytes:
        raise _error(500, "STORAGE_AUDIO_UNAVAILABLE", "Generated reference audio is empty.")

    return StreamingResponse(
        content=iter([content_bytes]),
        media_type=AUDIO_MIME_TYPE,
        headers={"Content-Disposition": 'inline; filename="ref_55bpm.wav"'},
    )


@router.get("/synthesis-jobs")
async def list_synthesis_jobs_endpoint() -> list[SynthesisJob]:
    client = get_supabase_client()
    response = client.from_("synthesis_jobs").select("*").order("created_at", desc=False).execute()
    rows = _as_rows(response.data)
    return [_row_to_job(row) for row in rows]


@router.get("/synthesis-jobs/{job_id}")
async def get_synthesis_job_endpoint(job_id: str) -> SynthesisJobResponse:
    job = get_job(job_id)
    if job is None:
        raise _error(404, "JOB_NOT_FOUND", "No synthesis job exists for the supplied job_id.")
    return job_response(job, include_audio=(job.status == "completed"))


@router.post("/synthesis-jobs/{job_id}/import")
async def import_synthesis_job_endpoint(
    job_id: str,
    file: UploadFile | None = File(default=None),
) -> SynthesisJobResponse:
    """Import an exported DiffSinger WAV, validate it, and complete the job."""

    job = get_job(job_id)
    if job is None:
        raise _error(404, "JOB_NOT_FOUND", "No synthesis job exists for the supplied job_id.")

    wav_bytes: bytes | None = None
    wav_path = audio_import_path_for(job.phrase_id)
    if file is not None:
        wav_bytes = await file.read()
    else:
        if not wav_path.is_file():
            raise _error(
                404,
                "WAV_NOT_FOUND",
                "No exported WAV was found; upload one or place it at the configured import path.",
            )

    try:
        return import_wav_and_complete(
            job_id,
            wav_bytes=wav_bytes,
            wav_path=None if wav_bytes else wav_path,
        )
    except KeyError:
        raise _error(404, "JOB_NOT_FOUND", "No synthesis job exists for the supplied job_id.")
    except SynthesisError as exc:
        try:
            fail_job(job_id, "WAV_INVALID", str(exc))
        except Exception:  # noqa: BLE001,S110 - best-effort failure marking
            pass
        raise _error(422, "WAV_INVALID", str(exc)) from exc


__all__ = [
    "SynthesisJob",
    "SynthesisJobResponse",
    "create_job",
    "fail_job",
    "get_job",
    "import_wav_and_complete",
    "job_response",
    "register_phrases_router",
    "router",
]
