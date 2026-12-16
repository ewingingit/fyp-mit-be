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

Every API error uses ``{detail:{code,message}}``.  Safe evaluation failures are
stored on attempts as ``evaluation_status='failed'`` + ``error_code`` +
``error_message``; they are never converted to score=0 or passed=true.  Override
only changes ``passed`` + ``overridden`` (and derived session progression), not
DSP scores or evaluation truth.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final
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
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from ..constants import API_V1_PREFIX, recording_object_path
from ..contracts import (
    AttemptMetadata,
    AttemptResult,
    SessionCreate,
    SessionSummary,
    TherapySession,
)
from ..services.audio_normalization import (
    MIN_ACTIVE_DURATION_MS,
    MIN_TOTAL_DURATION_MS,
    AudioNormalizationError,
    new_attempt_temp_directory,
    normalize_audio,
    resolve_trim_window,
    safe_upload_size,
    suffix_for_recording,
)
from ..services.evaluation import (
    EvaluationError,
    evaluate_phase_scores,
    run_attempt_evaluation,
)
from ..services.scoring import clamp_score
from ..services.session_persistence import (
    DuplicateAttemptError,
    SessionRepository,
    SessionRepositoryError,
    SessionRepositoryUnavailable,
    SupabaseSessionRepository,
    _json_array,  # type: ignore[attr-defined]
    _number_list,  # type: ignore[attr-defined]
    lock_for_attempt,
    lock_for_session,
    phrase_reference_is_ready,
    refresh_session_summary,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix=API_V1_PREFIX)

SUPPORTED_ATTEMPT_PHASES: Final[tuple[int, int, int]] = (3, 4, 5)
UNKNOWN_SESSION_MESSAGE: Final[str] = (
    "No therapy session exists for the supplied session_id."
)
UNKNOWN_ATTEMPT_MESSAGE: Final[str] = (
    "No phase attempt exists for the supplied attempt_id."
)
PHRASE_NOT_FOUND_MESSAGE: Final[str] = (
    "No therapy phrase exists for the supplied phrase_id."
)
SUPABASE_UNAVAILABLE_MESSAGE: Final[str] = "Supabase persistence is unavailable."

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
# Safe errors + metadata validation
# ---------------------------------------------------------------------------


def api_error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}
    )


def unsupported_phase(
    message: str = "phase_number must be 3, 4, or 5.",
) -> HTTPException:
    return api_error(
        status.HTTP_422_UNPROCESSABLE_CONTENT, "UNSUPPORTED_PHASE", message
    )


def invalid_metadata(message: str = "Attempt metadata is invalid.") -> HTTPException:
    return api_error(status.HTTP_422_UNPROCESSABLE_CONTENT, "INVALID_METADATA", message)


def invalid_audio(
    code: str = "INVALID_AUDIO",
    message: str = "Recording is empty, too short, or invalid.",
) -> HTTPException:
    return api_error(status.HTTP_422_UNPROCESSABLE_CONTENT, code, message)


def repository_unavailable(exc: BaseException | None = None) -> HTTPException:
    if exc is not None:
        logger.warning("Supabase operation failed type=%s", type(exc).__name__)
    return api_error(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "SUPABASE_UNAVAILABLE",
        SUPABASE_UNAVAILABLE_MESSAGE,
    )


def parse_attempt_metadata(metadata: str, recording: UploadFile) -> AttemptMetadata:
    """Strictly parse shared AttemptMetadata; no FastAPI string-detail leaks."""

    try:
        raw = json.loads(metadata)
    except (TypeError, ValueError) as exc:
        raise invalid_metadata(
            "metadata must be JSON-encoded AttemptMetadata."
        ) from exc
    if not isinstance(raw, Mapping):
        raise invalid_metadata("metadata must decode to a JSON object.")

    phase = raw.get("phase_number")
    if isinstance(phase, bool) or not isinstance(phase, int):
        raise unsupported_phase("phase_number must be integer 3, 4, or 5.")
    if phase not in SUPPORTED_ATTEMPT_PHASES:
        raise unsupported_phase()

    attempt_number = raw.get("attempt_number")
    if (
        isinstance(attempt_number, bool)
        or not isinstance(attempt_number, int)
        or attempt_number <= 0
    ):
        raise invalid_metadata("attempt_number must be a positive integer per phase.")

    tap_timestamps = raw.get("tap_timestamps_ms")
    if not isinstance(tap_timestamps, list):
        raise invalid_metadata(
            "tap_timestamps_ms must be an array of monotonic milliseconds."
        )
    checked_taps: list[float] = []
    previous = -math.inf
    for value in tap_timestamps:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise invalid_metadata("tap_timestamps_ms entries must be finite numbers.")
        numeric = float(value)
        if numeric < previous:
            raise invalid_metadata(
                "tap_timestamps_ms must be monotonic relative to T0."
            )
        checked_taps.append(numeric)
        previous = numeric

    active_start = _metadata_number(raw.get("active_start_ms"), "active_start_ms")
    active_end = _metadata_number(raw.get("active_end_ms"), "active_end_ms")
    if active_start < 0 or active_end < active_start:
        raise invalid_metadata("active_start_ms/active_end_ms range is impossible.")
    if active_start == active_end and active_start == 0:
        # Empty trim can reach evaluation only when a real already-trimmed
        # recording has nonzero duration? Contract requires nonnegative order;
        # actual too-short audio is rejected against measured duration.
        pass

    recording_filename = raw.get("recording_filename")
    recording_content_type = raw.get("recording_content_type")
    if recording_filename is not None and not isinstance(recording_filename, str):
        raise invalid_metadata("recording_filename must be a string when provided.")
    if recording_content_type is not None and not isinstance(
        recording_content_type, str
    ):
        raise invalid_metadata("recording_content_type must be a string when provided.")

    try:
        return AttemptMetadata(
            phase_number=phase,  # type: ignore[arg-type]
            attempt_number=attempt_number,
            tap_timestamps_ms=checked_taps,
            active_start_ms=active_start,
            active_end_ms=active_end,
            recording_filename=recording_filename or recording.filename,
            recording_content_type=recording_content_type or recording.content_type,
        )
    except ValidationError as exc:
        raise invalid_metadata() from exc


def _metadata_number(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise invalid_metadata(f"{name} must be a finite number.")
    return float(value)


def _phrase_reference_metadata(phrase: Mapping[str, Any]) -> dict[str, Any]:
    syllables = _json_array(phrase.get("syllables"))
    onsets = _number_list(phrase.get("syllable_onsets_ms"))
    f0s = _number_list(phrase.get("reference_f0_hz"))
    return {
        "reference_audio_path": str(phrase.get("reference_audio_path") or ""),
        "syllable_onsets_ms": onsets,
        "reference_f0_hz": f0s,
        "syllable_count": len(syllables),
    }


# ---------------------------------------------------------------------------
# Upload validation (runs in worker threadpool)
# ---------------------------------------------------------------------------


def validate_upload_recording(
    original_path: Path,
    *,
    active_start_ms: float,
    active_end_ms: float,
    min_total_duration_ms: float = MIN_TOTAL_DURATION_MS,
    min_active_duration_ms: float = MIN_ACTIVE_DURATION_MS,
) -> tuple[float, float]:
    """Validate actual ffmpeg input + output + duration + trim range."""

    if not original_path.is_file() or original_path.stat().st_size <= 0:
        raise invalid_audio("EMPTY_AUDIO", "Recording is empty.")

    probe_dir = original_path.parent / "postcheck"
    probe_dir.mkdir(parents=True, exist_ok=True)
    full_probe_path = probe_dir / "full_probe.wav"
    trimmed_probe_path = probe_dir / "trimmed_probe.wav"
    try:
        try:
            full_probe = normalize_audio(original_path, full_probe_path)
        except AudioNormalizationError as exc:
            raise invalid_audio(exc.code, exc.safe_message) from exc
        except Exception as exc:
            raise invalid_audio(
                "INVALID_AUDIO", "Recording could not be decoded."
            ) from exc

        if full_probe.duration_ms + 1e-6 < min_total_duration_ms:
            raise invalid_audio("AUDIO_TOO_SHORT", "Recording is too short.")
        if full_probe.duration_ms > 120_000.0:
            raise invalid_audio(
                "AUDIO_TOO_LONG", "Recording exceeds prototype duration limit."
            )

        try:
            trim = resolve_trim_window(
                active_start_ms,
                active_end_ms,
                full_probe.duration_ms,
                min_active_duration_ms=min_active_duration_ms,
            )
        except AudioNormalizationError as exc:
            code = exc.code
            if code == "AUDIO_TOO_SHORT":
                raise invalid_audio("AUDIO_TOO_SHORT", exc.safe_message) from exc
            raise invalid_audio("INVALID_TRIM", exc.safe_message) from exc

        try:
            trimmed_probe = normalize_audio(
                original_path,
                trimmed_probe_path,
                trim_start_ms=trim.active_start_ms,
                trim_end_ms=trim.active_end_ms,
            )
        except AudioNormalizationError as exc:
            raise invalid_audio(exc.code, exc.safe_message) from exc

        if trimmed_probe.duration_ms + 1e-6 < min_active_duration_ms:
            raise invalid_audio(
                "AUDIO_TOO_SHORT", "Requested active recording window is too short."
            )
        return trim.active_start_ms, trim.active_end_ms
    finally:
        shutil.rmtree(probe_dir, ignore_errors=True)


async def read_upload_limited(recording: UploadFile) -> bytes:
    """Read at most MAX_UPLOAD_BYTES+1; reject empty/too-large uploads."""

    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            try:
                chunk = await recording.read(1024 * 1024)
            except Exception as exc:
                raise invalid_audio(
                    "INVALID_AUDIO", "Recording upload could not be read."
                ) from exc
            if not chunk:
                break
            total += len(chunk)
            try:
                safe_upload_size(total)
            except AudioNormalizationError as exc:
                raise invalid_audio(exc.code, exc.safe_message) from exc
            chunks.append(chunk)
        content = b"".join(chunks)
        try:
            safe_upload_size(len(content))
        except AudioNormalizationError as exc:
            raise invalid_audio(exc.code, exc.safe_message) from exc
        return content
    finally:
        await recording.close()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post(
    "/sessions", response_model=TherapySession, status_code=status.HTTP_201_CREATED
)
async def create_session(
    body: SessionCreate,
    repository: SessionRepository = Depends(get_repository),  # noqa: B008 - FastAPI dependency injection
) -> TherapySession:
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
        created = repository.create_session(phrase_id)
    except SessionRepositoryUnavailable as exc:
        raise repository_unavailable(exc) from exc
    except SessionRepositoryError as exc:
        raise repository_unavailable(exc) from exc
    except Exception as exc:
        raise repository_unavailable(exc) from exc
    created.phase_results = []
    return created


@router.get("/sessions/{session_id}", response_model=SessionSummary)
async def get_session(
    session_id: str,
    repository: SessionRepository = Depends(get_repository),  # noqa: B008 - FastAPI dependency injection
) -> TherapySession:
    # Return shared SessionSummary-compatible shape; response model accepts
    # phase_results + summary fields. Unknown session is safe + structured.
    try:
        session = repository.get_session(session_id)
        if session is None:
            raise api_error(
                status.HTTP_404_NOT_FOUND, "SESSION_NOT_FOUND", UNKNOWN_SESSION_MESSAGE
            )
        session.phase_results = repository.list_attempts(session_id)
    except HTTPException:
        raise
    except SessionRepositoryUnavailable as exc:
        raise repository_unavailable(exc) from exc
    except SessionRepositoryError as exc:
        raise repository_unavailable(exc) from exc
    except Exception as exc:
        raise repository_unavailable(exc) from exc
    return session


@router.post(
    "/sessions/{session_id}/attempts",
    response_model=AttemptResult,
    status_code=status.HTTP_201_CREATED,
)
async def create_attempt(
    session_id: str,
    background_tasks: BackgroundTasks,
    recording: UploadFile | None = File(default=None),  # noqa: B008 - FastAPI form upload
    metadata: str | None = Form(default=None),
    repository: SessionRepository = Depends(get_repository),  # noqa: B008 - FastAPI dependency injection
) -> AttemptResult:
    """Create pending attempt + dispatch async local DSP; return immediately."""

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
    return pending


@router.get("/attempts/{attempt_id}", response_model=AttemptResult)
async def get_attempt(
    attempt_id: str,
    repository: SessionRepository = Depends(get_repository),  # noqa: B008 - FastAPI dependency injection
) -> AttemptResult:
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
    return attempt


@router.post("/attempts/{attempt_id}/override", response_model=AttemptResult)
async def override_attempt(
    attempt_id: str,
    repository: SessionRepository = Depends(get_repository),  # noqa: B008 - FastAPI dependency injection
) -> AttemptResult:
    """Skip / Override: passed+overridden only; no DSP scores are fabricated."""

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
    return latest or updated


# ---------------------------------------------------------------------------
# Asynchronous evaluation worker
# ---------------------------------------------------------------------------


def process_attempt_job(
    attempt_id: str,
    original_path: Path,
    temp_dir: Path,
    repository: SessionRepository,
    active_start_ms: float,
    active_end_ms: float,
    phase_number: int,
) -> None:
    """Sync background worker suitable for FastAPI threadpool execution."""

    original_path = Path(original_path)
    temp_dir = Path(temp_dir)
    session_id: str | None = None
    try:
        with lock_for_attempt(attempt_id):
            current = repository.get_attempt(attempt_id)
            if current is None:
                raise EvaluationError("ATTEMPT_NOT_FOUND", UNKNOWN_ATTEMPT_MESSAGE)
            if current.evaluation_status != "pending":
                # Idempotency + retry safety: never re-run/double-submit an
                # attempt; retries create a new per-phase attempt number.
                return
            session_id = current.session_id
            repository.update_attempt(attempt_id, {"evaluation_status": "processing"})

            session = repository.get_session(current.session_id)
            if session is None:
                raise EvaluationError("SESSION_NOT_FOUND", UNKNOWN_SESSION_MESSAGE)
            phrase = repository.get_phrase_reference(session.phrase_id)
            if phrase is None:
                raise EvaluationError(
                    "MISSING_REFERENCE_AUDIO",
                    "Phrase reference audio/metadata is not ready.",
                )
            reference_metadata = _reference_metadata_for_evaluation(phrase)

            reference_path_value = reference_metadata["reference_audio_path"]
            reference_wav_bytes = repository.download_reference_audio(
                reference_path_value
            )
            if not reference_wav_bytes:
                raise EvaluationError(
                    "MISSING_REFERENCE_AUDIO", "Reference intoned WAV is missing."
                )
            reference_temp_path = temp_dir / "original_reference.wav"
            reference_temp_path.write_bytes(reference_wav_bytes)

            scores = run_attempt_evaluation(
                phase_number=phase_number,
                original_recording_path=original_path,
                reference_wav_path=reference_temp_path,
                reference_metadata=_evaluation_reference_metadata(reference_metadata),
                active_start_ms=active_start_ms,
                active_end_ms=active_end_ms,
                work_directory=temp_dir / "dsp",
                original_is_already_trimmed=False,
            )

            # Persist the normalized + active-window-trimmed evaluation WAV at
            # the contract key. Normalization/trim happened once; storage does
            # not trigger another evaluation trim. Paths are per session/phase/
            # per-phase attempt and can never overwrite another phase.
            dsp_dir = temp_dir / "dsp"
            normalized_artifact_path = dsp_dir / "trimmed_16k_mono.wav"
            if (
                not normalized_artifact_path.is_file()
                or normalized_artifact_path.stat().st_size <= 0
            ):
                raise EvaluationError(
                    "EMPTY_OUTPUT", "No normalized evaluation audio was produced."
                )
            normalized_artifact_bytes = normalized_artifact_path.read_bytes()
            recording_path = current.recording_path or recording_object_path(
                current.session_id,
                phase_number,
                current.attempt_number,
            )
            repository.upload_recording(recording_path, normalized_artifact_bytes)

            evaluation_passed = evaluate_phase_scores(
                phase_number, scores, overridden=False
            )
            currently = repository.get_attempt(attempt_id)
            currently_overridden = (
                bool(currently.overridden) if currently is not None else False
            )
            overridden = currently_overridden
            passed = evaluation_passed or overridden

            repository.update_attempt(
                attempt_id,
                {
                    "evaluation_status": "completed",
                    "pronunciation_score": clamp_score(scores.pronunciation_score),
                    "prosody_score": clamp_score(scores.prosody_score),
                    "pitch_score": clamp_score(scores.pitch_score)
                    if scores.pitch_score is not None
                    else None,
                    "passed": passed,
                    "overridden": overridden,
                    "error_code": None,
                    "error_message": None,
                },
            )
        if session_id is not None:
            _refresh_session_safely(repository, session_id)
    except Exception as exc:  # noqa: BLE001 - async evaluation must never hang/fail silently
        code, safe_message = _safe_evaluation_error(exc)
        logger.warning(
            "attempt evaluation failed attempt_id=%s code=%s type=%s",
            attempt_id,
            code,
            type(exc).__name__,
        )
        try:
            currently = repository.get_attempt(attempt_id)
            currently_overridden = (
                bool(currently.overridden) if currently is not None else False
            )
            repository.update_attempt(
                attempt_id,
                {
                    "evaluation_status": "failed",
                    "pronunciation_score": None,
                    "prosody_score": None,
                    "pitch_score": None,
                    "passed": currently_overridden,
                    "overridden": currently_overridden,
                    "error_code": code,
                    "error_message": safe_message,
                },
            )
            resolved_session_id = session_id or (
                currently.session_id if currently is not None else None
            )
            if resolved_session_id:
                _refresh_session_safely(repository, resolved_session_id)
        except Exception as persistence_exc:  # noqa: BLE001 - report, don't leave unhandled task
            # If Supabase itself is unavailable no database update can honestly
            # claim persisted failure. Log diagnostic only; processing-forever
            # is prevented for ffmpeg/DSP/schema/validation errors.
            logger.warning(
                "could not persist evaluation failure attempt_id=%s type=%s",
                attempt_id,
                type(persistence_exc).__name__,
            )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _refresh_session_safely(repository: SessionRepository, session_id: str) -> None:
    with lock_for_session(session_id):
        refresh_session_summary(
            repository, session_id, session_lock=lock_for_session(session_id)
        )


def _reference_metadata_for_evaluation(phrase: Mapping[str, Any]) -> dict[str, Any]:
    metadata = _phrase_reference_metadata(phrase)
    if not phrase_reference_is_ready(phrase):
        raise EvaluationError(
            "MISSING_REFERENCE_METADATA",
            "Phrase reference audio/metadata is not ready.",
        )
    return metadata


def _evaluation_reference_metadata(metadata: Mapping[str, Any]) -> Any:
    from ..services.evaluation import PhraseReferenceMetadata

    return PhraseReferenceMetadata(
        reference_audio_path=str(metadata["reference_audio_path"]),
        syllable_onsets_ms=[float(value) for value in metadata["syllable_onsets_ms"]],
        reference_f0_hz=[float(value) for value in metadata["reference_f0_hz"]],
        syllable_count=int(metadata["syllable_count"]),
    )

# Make a decorator pattern 
def _safe_evaluation_error(exc: BaseException) -> tuple[str, str]:
    if isinstance(exc, EvaluationError):
        return exc.code, exc.safe_message
    if isinstance(exc, AudioNormalizationError):
        return exc.code, exc.safe_message
    if isinstance(exc, SessionRepositoryUnavailable):
        return "SUPABASE_UNAVAILABLE", SUPABASE_UNAVAILABLE_MESSAGE
    if isinstance(exc, SessionRepositoryError):
        return "SUPABASE_UNAVAILABLE", SUPABASE_UNAVAILABLE_MESSAGE
    if isinstance(exc, ValueError):
        return "DSP_FAILED", "Local DSP evaluation failed."
    return (
        "EVALUATION_FAILED",
        "Evaluation failed safely; retry or use explicit override.",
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
