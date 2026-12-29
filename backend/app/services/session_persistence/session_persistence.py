"""Supabase persistence + pure session progression for MIT therapy.

Schema names come from ``supabase/migrations/20261208000000_mit_prototype.sql``
(Agent 1; not modified): public.phrases, public.therapy_sessions,
public.phase_attempts; private storage buckets ``phrases`` + ``recordings``.
Required per-attempt fields are preserved: tap_timestamps_ms, attempt_number,
recording_path, evaluation_status, passed, overridden, per-phase scores.
Phase 1/2 schema nulls are unaffected; only Phase 3/4/5 attempts are inserted
here.

Session progression is recomputed from actual persisted attempts after each
update.  Retries append attempts; earlier failed attempts are never deleted or
rewritten.  Latest-passed/latest-attempted aggregation is delegated to Agent
1's pure :func:`aggregate_session_summary`, with latest-passed preferred per
phase.  Final pitch uses Phases 3/4 only.  Completion requires Phase 5 passed
or explicitly overridden; override never invents scores.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any, Final, Protocol, cast
from uuid import uuid4

from ...core.constants import (
    AUDIO_MIME_TYPE,
    PHRASES_BUCKET,
    RECORDINGS_BUCKET,
    recording_object_path,
)
from ...models import (
    AttemptResult,
    EvaluationStatus,
    SessionStatus,
    TherapySession,
    aggregate_session_summary,
)
from ...supabase_client import get_supabase_client
from ..scoring.scoring import next_steps

ATTEMPT_TABLE: Final[str] = "phase_attempts"
SESSION_TABLE: Final[str] = "therapy_sessions"
PHRASE_TABLE: Final[str] = "phrases"

PHRASE_SELECT_COLUMNS: Final[str] = (
    "id,text,question_prompt,bpm,syllables,syllable_onsets_ms,"
    "reference_audio_path,reference_f0_hz,created_at,patient_id,calibration_id,"
    "target_low_hz,target_high_hz"
)
SESSION_SELECT_COLUMNS: Final[str] = (
    "id,phrase_id,patient_id,current_phase,status,final_pronunciation_score,"
    "final_prosody_score,final_pitch_score,next_steps_comment,started_at,"
    "completed_at"
)
ATTEMPT_SELECT_COLUMNS: Final[str] = (
    "id,session_id,phase_number,attempt_number,recording_path,tap_timestamps_ms,"
    "evaluation_status,pronunciation_score,prosody_score,pitch_score,passed,"
    "overridden,error_code,error_message,active_start_ms,active_end_ms,"
    "recording_filename,recording_content_type,created_at"
)

_ALLOWED_EVALUATION_STATUSES: Final[frozenset[str]] = frozenset(
    {"pending", "processing", "completed", "failed"}
)


class SessionRepositoryError(RuntimeError):
    """Safe repository failure; raw database details are not returned."""


class SessionRepositoryUnavailable(SessionRepositoryError):
    """Supabase/database/storage is unavailable or returned an invalid row."""


class DuplicateAttemptError(SessionRepositoryError):
    """UNIQUE(session_id, phase_number, attempt_number) conflict."""


class UnknownSessionError(SessionRepositoryError):
    """Session id does not exist."""


class UnknownAttemptError(SessionRepositoryError):
    """Attempt id does not exist."""


class SessionRepository(Protocol):
    def get_phrase_reference(self, phrase_id: str) -> Mapping[str, Any] | None: ...
    def download_reference_audio(self, object_path: str) -> bytes: ...
    def reference_audio_exists(self, object_path: str) -> bool: ...
    def create_session(self, phrase_id: str, patient_id: str | None = None) -> TherapySession: ...
    def get_session(self, session_id: str) -> TherapySession | None: ...
    def get_session_patient_id(self, session_id: str) -> str | None: ...
    def list_attempts(self, session_id: str) -> list[AttemptResult]: ...
    def get_attempt(self, attempt_id: str) -> AttemptResult | None: ...
    def insert_attempt(self, payload: Mapping[str, Any]) -> AttemptResult: ...
    def update_attempt(
        self, attempt_id: str, payload: Mapping[str, Any]
    ) -> AttemptResult: ...
    def upload_recording(self, object_path: str, wav_bytes: bytes) -> None: ...
    def update_session(
        self, session_id: str, payload: Mapping[str, Any]
    ) -> TherapySession: ...


# ---------------------------------------------------------------------------
# Pure row + session conversion
# ---------------------------------------------------------------------------


def attempt_from_row(row: Mapping[str, Any]) -> AttemptResult:
    """Validate/shape a Supabase phase_attempts row into shared AttemptResult."""

    created_at = str(row.get("created_at") or datetime.now(UTC).isoformat())
    status_raw = str(row.get("evaluation_status") or "pending")
    status = (
        cast(EvaluationStatus, status_raw)
        if status_raw in _ALLOWED_EVALUATION_STATUSES
        else "failed"
    )
    phase_raw = int(row.get("phase_number") or 0)
    phase_number = phase_raw if 1 <= phase_raw <= 5 else 1
    pitch = _optional_score(row.get("pitch_score")) if phase_number in (3, 4) else None
    return AttemptResult(
        id=str(row.get("id") or ""),
        session_id=str(row.get("session_id") or ""),
        phase_number=phase_number,
        attempt_number=max(1, int(row.get("attempt_number") or 1)),
        recording_path=_optional_str(row.get("recording_path")),
        evaluation_status=status,
        pronunciation_score=_optional_score(row.get("pronunciation_score")),
        prosody_score=_optional_score(row.get("prosody_score")),
        pitch_score=pitch,
        passed=bool(row.get("passed") is True),
        overridden=bool(row.get("overridden") is True),
        error_code=_optional_str(row.get("error_code")),
        error_message=_optional_str(row.get("error_message")),
        created_at=created_at,
    )


def session_from_row(
    row: Mapping[str, Any], phase_results: list[AttemptResult] | None = None
) -> TherapySession:
    current_phase_raw = int(row.get("current_phase") or 1)
    current_phase = current_phase_raw if 1 <= current_phase_raw <= 5 else 1
    status_raw = str(row.get("status") or "in_progress")
    status = (
        cast(SessionStatus, status_raw)
        if status_raw in ("in_progress", "completed")
        else "in_progress"
    )
    return TherapySession(
        id=str(row.get("id") or ""),
        phrase_id=str(row.get("phrase_id") or ""),
        patient_id=_optional_str(row.get("patient_id")),
        current_phase=current_phase,  # type: ignore[arg-type]
        status=status,
        final_pronunciation_score=_optional_score(row.get("final_pronunciation_score")),
        final_prosody_score=_optional_score(row.get("final_prosody_score")),
        final_pitch_score=_optional_score(row.get("final_pitch_score")),
        next_steps_comment=_optional_str(row.get("next_steps_comment")),
        started_at=str(row.get("started_at") or datetime.now(UTC).isoformat()),
        completed_at=_optional_str(row.get("completed_at")),
        phase_results=phase_results,
    )


def session_can_advance_from_attempts(
    phase_number: int, attempts: Iterable[AttemptResult]
) -> bool:
    """Compatibility re-export of shared pure scoring gate."""

    from ..scoring.scoring import session_can_advance

    return session_can_advance(phase_number, attempts)


def derive_session_update(
    current_session: TherapySession,
    attempts: Iterable[AttemptResult],
    *,
    now_iso: str | None = None,
) -> dict[str, Any]:
    """Pure recompute session phase + summary + completion from real attempts."""

    attempts_list = list(attempts)
    summary = aggregate_session_summary(attempts_list)

    phase3_passed = session_can_advance_from_attempts(3, attempts_list)
    phase4_passed = session_can_advance_from_attempts(4, attempts_list)
    phase5_attempt_passed = session_can_advance_from_attempts(5, attempts_list)

    inferred_phase = current_session.current_phase
    if phase3_passed:
        inferred_phase = max(inferred_phase, 4)
    if phase3_passed and phase4_passed:
        inferred_phase = max(inferred_phase, 5)
    if current_session.status == "completed":
        inferred_phase = max(inferred_phase, current_session.current_phase)

    phase5_complete = phase3_passed and phase4_passed and phase5_attempt_passed
    current_phase = min(5, max(1, inferred_phase))
    if phase5_complete:
        current_phase = 5

    completed = phase5_complete or current_session.status == "completed"
    timestamp = now_iso or datetime.now(UTC).isoformat()
    completed_at: str | None
    if completed:
        status = "completed"
        completed_at = current_session.completed_at or timestamp
        # Explicitly recompute feedback from actual aggregated final scores.
        next_steps_comment = next_steps(
            summary.final_pronunciation_score,
            summary.final_prosody_score,
            summary.final_pitch_score,
        )
    else:
        status = "in_progress"
        completed_at = current_session.completed_at
        next_steps_comment = None

    return {
        "current_phase": current_phase,
        "status": status,
        "final_pronunciation_score": summary.final_pronunciation_score,
        "final_prosody_score": summary.final_prosody_score,
        "final_pitch_score": summary.final_pitch_score,
        "next_steps_comment": next_steps_comment,
        "completed_at": completed_at,
    }


def refresh_session_summary(
    repository: SessionRepository,
    session_id: str,
    *,
    session_lock: threading.RLock | None = None,
) -> TherapySession:
    """Recompute + persist session summary; per-session locking avoids races."""

    lock = session_lock or lock_for_session(session_id)
    with lock:
        current = repository.get_session(session_id)
        if current is None:
            raise UnknownSessionError(
                "No therapy session exists for the supplied session_id."
            )
        attempts = repository.list_attempts(session_id)
        update = derive_session_update(current, attempts)
        return repository.update_session(session_id, update)


def lock_for_session(session_id: str) -> threading.RLock:
    """Process-local per-session reentrant lock for concurrent phase updates."""

    with _SESSION_LOCKS_GUARD:
        lock = _SESSION_LOCKS.get(session_id)
        if lock is None:
            lock = threading.RLock()
            _SESSION_LOCKS[session_id] = lock
        return lock


def lock_for_attempt(attempt_id: str) -> threading.RLock:
    with _SESSION_LOCKS_GUARD:
        lock = _ATTEMPT_LOCKS.get(attempt_id)
        if lock is None:
            lock = threading.RLock()
            _ATTEMPT_LOCKS[attempt_id] = lock
        return lock


_SESSION_LOCKS: dict[str, threading.RLock] = {}
_ATTEMPT_LOCKS: dict[str, threading.RLock] = {}
_SESSION_LOCKS_GUARD = threading.Lock()


# ---------------------------------------------------------------------------
# Supabase repository
# ---------------------------------------------------------------------------


class SupabaseSessionRepository:
    """Thin validated Supabase client wrapper; service role stays server-side."""

    def __init__(self, client: Any | None = None) -> None:
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            return get_supabase_client()
        except Exception as exc:
            raise SessionRepositoryUnavailable(
                "Supabase persistence is unavailable."
            ) from exc

    def get_phrase_reference(self, phrase_id: str) -> Mapping[str, Any] | None:
        try:
            response = (
                self.client.from_(PHRASE_TABLE)
                .select(PHRASE_SELECT_COLUMNS)
                .eq("id", phrase_id)
                .maybe_single()
                .execute()
            )
            data = response.data if response else None
        except Exception as exc:
            raise SessionRepositoryUnavailable(
                "Supabase persistence is unavailable."
            ) from exc
        if data is None:
            return None
        if isinstance(data, list):
            return data[0] if data else None
        if isinstance(data, Mapping):
            return data
        raise SessionRepositoryUnavailable("Supabase returned an invalid phrase row.")

    def download_reference_audio(self, object_path: str) -> bytes:
        if not object_path:
            raise SessionRepositoryUnavailable("Reference audio path is missing.")
        try:
            content = self.client.storage.from_(PHRASES_BUCKET).download(object_path)
        except Exception as exc:
            raise SessionRepositoryUnavailable(
                "Reference audio could not be retrieved."
            ) from exc
        if isinstance(content, (bytearray, memoryview)):
            return bytes(content)
        if isinstance(content, bytes):
            return content
        if content is None:
            raise SessionRepositoryUnavailable("Reference audio is empty.")
        return bytes(content)

    def reference_audio_exists(self, object_path: str) -> bool:
        if not object_path:
            return False
        try:
            content = self.client.storage.from_(PHRASES_BUCKET).download(object_path)
            return bool(content)
        except Exception as exc:
            message = str(exc).lower()
            if "not found" in message or "no such" in message or "404" in message:
                return False
            raise SessionRepositoryUnavailable(
                "Supabase storage is unavailable."
            ) from exc

    def create_session(self, phrase_id: str, patient_id: str | None = None) -> TherapySession:
        now = datetime.now(UTC).isoformat()
        payload = {
            "id": str(uuid4()),
            "phrase_id": phrase_id,
            "patient_id": patient_id,
            "current_phase": 1,
            "status": "in_progress",
            "final_pronunciation_score": None,
            "final_prosody_score": None,
            "final_pitch_score": None,
            "next_steps_comment": None,
            "started_at": now,
            "completed_at": None,
        }
        try:
            response = (
                self.client.from_(SESSION_TABLE)
                .insert(payload)
                .select(SESSION_SELECT_COLUMNS)
                .single()
                .execute()
            )
            data = response.data if response else None
        except Exception as exc:
            raise SessionRepositoryUnavailable(
                "Supabase persistence is unavailable."
            ) from exc
        row = _single_row(data)
        if row is None:
            raise SessionRepositoryUnavailable("Supabase returned no created session.")
        return session_from_row(row, phase_results=[])

    def get_session_patient_id(self, session_id: str) -> str | None:
        try:
            response = (
                self.client.from_(SESSION_TABLE)
                .select("patient_id")
                .eq("id", session_id)
                .maybe_single()
                .execute()
            )
            data = response.data if response else None
        except Exception as exc:
            raise SessionRepositoryUnavailable("Supabase persistence is unavailable.") from exc
        row = _single_row(data)
        return str(row["patient_id"]) if row and row.get("patient_id") else None

    def get_session(self, session_id: str) -> TherapySession | None:
        try:
            response = (
                self.client.from_(SESSION_TABLE)
                .select(SESSION_SELECT_COLUMNS)
                .eq("id", session_id)
                .maybe_single()
                .execute()
            )
            data = response.data if response else None
        except Exception as exc:
            raise SessionRepositoryUnavailable(
                "Supabase persistence is unavailable."
            ) from exc
        if data is None:
            return None
        if isinstance(data, list):
            return session_from_row(data[0], phase_results=None) if data else None
        if isinstance(data, Mapping):
            return session_from_row(data, phase_results=None)
        raise SessionRepositoryUnavailable("Supabase returned an invalid session row.")

    def list_attempts(self, session_id: str) -> list[AttemptResult]:
        try:
            response = (
                self.client.from_(ATTEMPT_TABLE)
                .select(ATTEMPT_SELECT_COLUMNS)
                .eq("session_id", session_id)
                .execute()
            )
            data = response.data if response else None
        except Exception as exc:
            raise SessionRepositoryUnavailable(
                "Supabase persistence is unavailable."
            ) from exc
        if data is None:
            return []
        if isinstance(data, Mapping):
            return [attempt_from_row(data)]
        if not isinstance(data, list):
            raise SessionRepositoryUnavailable("Supabase returned invalid attempts.")
        return [attempt_from_row(row) for row in data if isinstance(row, Mapping)]

    def get_attempt(self, attempt_id: str) -> AttemptResult | None:
        try:
            response = (
                self.client.from_(ATTEMPT_TABLE)
                .select(ATTEMPT_SELECT_COLUMNS)
                .eq("id", attempt_id)
                .maybe_single()
                .execute()
            )
            data = response.data if response else None
        except Exception as exc:
            raise SessionRepositoryUnavailable(
                "Supabase persistence is unavailable."
            ) from exc
        if data is None:
            return None
        if isinstance(data, list):
            return attempt_from_row(data[0]) if data else None
        if isinstance(data, Mapping):
            return attempt_from_row(data)
        raise SessionRepositoryUnavailable("Supabase returned an invalid attempt row.")

    def insert_attempt(self, payload: Mapping[str, Any]) -> AttemptResult:
        try:
            response = (
                self.client.from_(ATTEMPT_TABLE)
                .insert(dict(payload))
                .select(ATTEMPT_SELECT_COLUMNS)
                .single()
                .execute()
            )
            data = response.data if response else None
        except Exception as exc:
            if _is_duplicate_error(exc):
                raise DuplicateAttemptError(
                    "Attempt number already exists for this session + phase."
                ) from exc
            raise SessionRepositoryUnavailable(
                "Supabase persistence is unavailable."
            ) from exc
        row = _single_row(data)
        if row is None:
            raise SessionRepositoryUnavailable("Supabase returned no created attempt.")
        return attempt_from_row(row)

    def update_attempt(
        self, attempt_id: str, payload: Mapping[str, Any]
    ) -> AttemptResult:
        try:
            response = (
                self.client.from_(ATTEMPT_TABLE)
                .update(dict(payload))
                .eq("id", attempt_id)
                .select(ATTEMPT_SELECT_COLUMNS)
                .single()
                .execute()
            )
            data = response.data if response else None
        except Exception as exc:
            raise SessionRepositoryUnavailable(
                "Supabase persistence is unavailable."
            ) from exc
        row = _single_row(data)
        if row is None:
            current = self.get_attempt(attempt_id)
            if current is not None:
                return current
            raise UnknownAttemptError(
                "No phase attempt exists for the supplied attempt_id."
            )
        return attempt_from_row(row)

    def upload_recording(self, object_path: str, wav_bytes: bytes) -> None:
        if not wav_bytes:
            raise SessionRepositoryUnavailable(
                "Cannot upload an empty normalized recording."
            )
        try:
            self.client.storage.from_(RECORDINGS_BUCKET).upload(  # type: ignore[call-arg]
                object_path,
                wav_bytes,
                {"content-type": AUDIO_MIME_TYPE, "x-upsert": "false"},
            )
        except Exception as exc:
            raise SessionRepositoryUnavailable(
                "Supabase storage upload failed."
            ) from exc

    def update_session(
        self, session_id: str, payload: Mapping[str, Any]
    ) -> TherapySession:
        safe_payload = {
            key: value
            for key, value in payload.items()
            if value is not None or key in _NULLABLE_SESSION_FIELDS
        }
        try:
            response = (
                self.client.from_(SESSION_TABLE)
                .update(safe_payload)
                .eq("id", session_id)
                .select(SESSION_SELECT_COLUMNS)
                .single()
                .execute()
            )
            data = response.data if response else None
        except Exception as exc:
            raise SessionRepositoryUnavailable(
                "Supabase persistence is unavailable."
            ) from exc
        row = _single_row(data)
        if row is None:
            raise SessionRepositoryUnavailable("Supabase returned no updated session.")
        return session_from_row(row)


_NULLABLE_SESSION_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "final_pronunciation_score",
        "final_prosody_score",
        "final_pitch_score",
        "next_steps_comment",
        "completed_at",
    }
)


# ---------------------------------------------------------------------------
# In-memory repository for tests + local prototype mocking (never patient disk)
# ---------------------------------------------------------------------------


class InMemorySessionRepository:
    """Small contract-compatible repository; DB/storage can be mocked safely."""

    def __init__(self) -> None:
        self.phrases: dict[str, Mapping[str, Any]] = {}
        self.reference_audio: dict[str, bytes] = {}
        self.sessions: dict[str, dict[str, Any]] = {}
        self.attempts: dict[str, dict[str, Any]] = {}
        self.recordings: dict[str, bytes] = {}

    def get_phrase_reference(self, phrase_id: str) -> Mapping[str, Any] | None:
        return self.phrases.get(phrase_id)

    def download_reference_audio(self, object_path: str) -> bytes:
        if object_path not in self.reference_audio:
            raise SessionRepositoryUnavailable(
                "Reference audio could not be retrieved."
            )
        return self.reference_audio[object_path]

    def reference_audio_exists(self, object_path: str) -> bool:
        return bool(object_path) and object_path in self.reference_audio

    def create_session(self, phrase_id: str, patient_id: str | None = None) -> TherapySession:
        session_id = str(uuid4())
        row = {
            "id": session_id,
            "phrase_id": phrase_id,
            "patient_id": patient_id,
            "current_phase": 1,
            "status": "in_progress",
            "final_pronunciation_score": None,
            "final_prosody_score": None,
            "final_pitch_score": None,
            "next_steps_comment": None,
            "started_at": datetime.now(UTC).isoformat(),
            "completed_at": None,
        }
        self.sessions[session_id] = row
        return session_from_row(row, phase_results=[])

    def get_session_patient_id(self, session_id: str) -> str | None:
        row = self.sessions.get(session_id)
        owner = row.get("patient_id") if row is not None else None
        return str(owner) if owner else None

    def get_session(self, session_id: str) -> TherapySession | None:
        row = self.sessions.get(session_id)
        return session_from_row(row, phase_results=None) if row is not None else None

    def list_attempts(self, session_id: str) -> list[AttemptResult]:
        rows = [
            row for row in self.attempts.values() if row["session_id"] == session_id
        ]
        return [attempt_from_row(row) for row in rows]

    def get_attempt(self, attempt_id: str) -> AttemptResult | None:
        row = self.attempts.get(attempt_id)
        return attempt_from_row(row) if row is not None else None

    def insert_attempt(self, payload: Mapping[str, Any]) -> AttemptResult:
        key = (
            payload["session_id"],
            int(payload["phase_number"]),
            int(payload["attempt_number"]),
        )
        for row in self.attempts.values():
            existing_key = (
                row["session_id"],
                int(row["phase_number"]),
                int(row["attempt_number"]),
            )
            if existing_key == key:
                raise DuplicateAttemptError(
                    "Attempt number already exists for this session + phase."
                )
        row = dict(payload)
        self.attempts[str(row["id"])] = row
        return attempt_from_row(row)

    def update_attempt(
        self, attempt_id: str, payload: Mapping[str, Any]
    ) -> AttemptResult:
        if attempt_id not in self.attempts:
            raise UnknownAttemptError(
                "No phase attempt exists for the supplied attempt_id."
            )
        self.attempts[attempt_id].update(dict(payload))
        return attempt_from_row(self.attempts[attempt_id])

    def upload_recording(self, object_path: str, wav_bytes: bytes) -> None:
        if not wav_bytes:
            raise SessionRepositoryUnavailable("Cannot upload empty recording.")
        self.recordings[object_path] = bytes(wav_bytes)

    def update_session(
        self, session_id: str, payload: Mapping[str, Any]
    ) -> TherapySession:
        if session_id not in self.sessions:
            raise UnknownSessionError(
                "No therapy session exists for the supplied session_id."
            )
        self.sessions[session_id].update(dict(payload))
        return session_from_row(self.sessions[session_id])


def phrase_reference_is_ready(phrase: Mapping[str, Any]) -> bool:
    """Check phrase reference audio path + per-syllable metadata counts."""

    reference_path = str(phrase.get("reference_audio_path") or "").strip()
    if not reference_path:
        return False
    syllables = _json_array(phrase.get("syllables"))
    onsets = _number_list(phrase.get("syllable_onsets_ms"))
    f0s = _number_list(phrase.get("reference_f0_hz"))
    n = len(syllables)
    if n <= 0 or len(onsets) != n or len(f0s) != n:
        return False
    if onsets[0] > 1e-6 or any(
        onsets[i + 1] <= onsets[i] for i in range(len(onsets) - 1)
    ):
        return False
    if not all(math.isfinite(value) and value >= 0 for value in onsets):
        return False
    return all(math.isfinite(value) and value > 0 for value in f0s)


def reference_object_path(phrase_id: str) -> str:
    return f"{phrase_id}/ref_55bpm.wav"


def attempt_recording_path(
    session_id: str, phase_number: int, attempt_number: int
) -> str:
    return recording_object_path(session_id, phase_number, attempt_number)


def _single_row(data: Any) -> dict[str, Any] | None:
    if isinstance(data, list):
        return data[0] if data and isinstance(data[0], dict) else None
    return data if isinstance(data, dict) else None


def _is_duplicate_error(exc: BaseException) -> bool:
    code = getattr(exc, "code", None)
    if code == "23505":
        return True
    details = " ".join(
        str(getattr(exc, attr, "")) for attr in ("message", "details", "hint")
    )
    text = (details + " " + str(exc)).lower()
    return "23505" in text or "duplicate key" in text or "unique constraint" in text


def _optional_str(value: Any) -> str | None:
    return str(value) if value else None


def _optional_score(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return max(0.0, min(100.0, numeric))


def _json_array(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str):
        try:
            import json

            decoded = json.loads(value)
            return decoded if isinstance(decoded, list) else []
        except (TypeError, ValueError):
            return []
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
