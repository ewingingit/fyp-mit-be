"""Business logic for sessions + asynchronous local-DSP attempts.

This module holds everything that is not an HTTP concern for the attempts
router: message/phase constants, safe error helpers, strict metadata parsing,
upload validation, and the asynchronous evaluation worker.  Route handlers in
``backend.app.routers.attempts`` import these helpers and keep only FastAPI
route definitions, dependency injection, and the response envelope.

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
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from fastapi import HTTPException, UploadFile, status
from pydantic import ValidationError

from ...core.constants import recording_object_path
from ...models import AttemptMetadata
from ..audio_normalization.audio_normalization import (
    MIN_ACTIVE_DURATION_MS,
    MIN_TOTAL_DURATION_MS,
    AudioNormalizationError,
    normalize_audio,
    resolve_trim_window,
    safe_upload_size,
)
from ..evaluation.evaluation import (
    EvaluationError,
    evaluate_phase_scores,
    run_attempt_evaluation,
)
from ..scoring.scoring import clamp_score
from ..session_persistence.session_persistence import (
    SessionRepository,
    SessionRepositoryError,
    SessionRepositoryUnavailable,
    _json_array,  # type: ignore[attr-defined]
    _number_list,  # type: ignore[attr-defined]
    lock_for_attempt,
    lock_for_session,
    phrase_reference_is_ready,
    refresh_session_summary,
)

logger = logging.getLogger(__name__)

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
    from ..evaluation.evaluation import PhraseReferenceMetadata

    return PhraseReferenceMetadata(
        reference_audio_path=str(metadata["reference_audio_path"]),
        syllable_onsets_ms=[float(value) for value in metadata["syllable_onsets_ms"]],
        reference_f0_hz=[float(value) for value in metadata["reference_f0_hz"]],
        syllable_count=int(metadata["syllable_count"]),
    )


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
