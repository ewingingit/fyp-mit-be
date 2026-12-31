"""FastAPI phrase endpoints for dynamic intoned sentence creation (FR-PHR-01/02/03).

Routes (mounted under shared API prefix ``/api/v1`` by app integration):

- ``POST /api/v1/phrases`` â€” create + synthesize + cache an intoned phrase.
- ``GET /api/v1/phrases`` â€” list available phrases.
- ``GET /api/v1/phrases/{phrase_id}/reference-audio`` â€” FastAPI-mediated
  retrieval of private generated audio; no permanent public/signed URL is
  exposed.  ``phrase.reference_audio_path`` is a bucket-relative object path.

Additive router registration snippet (``backend.app.main`` intentionally not
modified by this agent)::

    from app.constants import API_V1_PREFIX       # backend-root imports
    from app.routers import phrases as phrases_router
    app.include_router(phrases_router.router)     # router already has prefix

    # Equivalent helper:
    # phrases_router.register_phrases_router(app)

If the app uses repository-style ``backend.app`` imports, substitute
``from backend.app...``.  Do **not** also pass ``prefix=API_V1_PREFIX``;
``router`` already includes ``/api/v1``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, FastAPI, HTTPException, status
from fastapi.responses import Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from ..core.constants import (
    API_V1_PREFIX,
    AUDIO_MIME_TYPE,
    BPM,
    DEFAULT_QUESTION_PROMPT,
    F_HIGH_HZ,
    F_LOW_HZ,
    REFERENCE_OBJECT_PATH_TEMPLATE,
)
from ..auth import get_current_user, get_optional_current_user
from ..db.schemas import Phrase, Syllable, SyllableStress
from ..models.dto import PhraseCreate, PhrasePreviewCreate, UserProfile
from ..services.patient_access import normalize_uuid, require_patient_access
from ..services.relationship_service import patient_ids_for_clinician
from ..services.create_sentence.syllable_stress import SyllableStressService
from ..services.intoned_synthesis.intoned_synthesis import (
    IntonedPhraseAudio,
    IntonedSynthesisService,
    SynthesisDependencyError,
    SynthesisError,
    upload_intoned_audio,
)
from ..services.soulx_singer.renderer import get_intoned_renderer, select_soulx_prompt
from ..services.vocal_calibration.comfortable_pitch import PitchTargets
from ..services.vocal_calibration.repository import CalibrationRepositoryUnavailable
from ..supabase_client import get_supabase_client
from .calibrations import get_repository as get_calibration_repository

router = APIRouter(prefix=API_V1_PREFIX)
logger = logging.getLogger(__name__)

_MAX_PHRASE_LENGTH: int = 200
_MAX_QUESTION_PROMPT_LENGTH: int = 500
_MAX_SYLLABLES: int = 32
_BPM: int = BPM
_SYNTHESIS_ERROR_STATUS: int = 500
_SYNTHESIS_DEPENDENCY_STATUS: int = 503

_PHRASE_SELECT_COLUMNS = (
    "id,text,question_prompt,bpm,syllables,syllable_onsets_ms,reference_f0_hz,"
    "reference_audio_path,created_at,calibration_id,target_low_hz,target_high_hz,"
    "synthesis_engine,soulx_prompt_id,patient_id"
)

_SYNTHESIS_ENGINE: str = "soulx"
_PREVIEW_CACHE_TTL_SECONDS: float = 600.0
"""Idle TTL for the transient in-memory preview cache (10 minutes)."""
_PREVIEW_CACHE_MAX_ENTRIES: int = 32
_PREVIEW_CACHE_MAX_BYTES: int = 32 * 1024 * 1024
"""Bounds so preview audio can never grow process memory without limit."""


@dataclass
class _PreviewCacheEntry:
    wav_bytes: bytes
    syllable_count: int
    last_used_at: float


class _PreviewCache:
    """Bounded, TTL + LRU in-memory cache for transient preview WAV bytes.

    No database or Storage rows exist.  Expired entries are pruned on every
    read/write; the oldest entries are evicted when entry or byte limits are
    exceeded.  Access updates ``last_used_at`` so the TTL is idle-based.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _PreviewCacheEntry] = OrderedDict()

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def _prune_locked(self, now: float) -> None:
        expired = [
            key
            for key, entry in self._entries.items()
            if now - entry.last_used_at >= _PREVIEW_CACHE_TTL_SECONDS
        ]
        for key in expired:
            del self._entries[key]

    def get(self, key: str) -> _PreviewCacheEntry | None:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            entry = self._entries.get(key)
            if entry is None:
                return None
            entry.last_used_at = now
            self._entries.move_to_end(key)
            return entry

    def put(self, key: str, wav_bytes: bytes, syllable_count: int) -> None:
        size = len(wav_bytes)
        if size <= 0 or size > _PREVIEW_CACHE_MAX_BYTES:
            return
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            self._entries[key] = _PreviewCacheEntry(
                wav_bytes=wav_bytes,
                syllable_count=syllable_count,
                last_used_at=now,
            )
            self._entries.move_to_end(key)
            while self._entries and (
                len(self._entries) > _PREVIEW_CACHE_MAX_ENTRIES
                or sum(len(entry.wav_bytes) for entry in self._entries.values())
                > _PREVIEW_CACHE_MAX_BYTES
            ):
                self._entries.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            self._prune_locked(time.monotonic())
            return len(self._entries)


_preview_cache = _PreviewCache()


class _KeyedLocks:
    """Per-key locks for single-flight preview synthesis; removed when idle."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[str, tuple[threading.Lock, int]] = {}

    def acquire(self, key: str) -> None:
        with self._guard:
            lock, count = self._locks.get(key, (None, 0))
            if lock is None:
                lock = threading.Lock()
            self._locks[key] = (lock, count + 1)
        lock.acquire()

    def release(self, key: str) -> None:
        with self._guard:
            lock, count = self._locks[key]
        lock.release()
        with self._guard:
            current_lock, current_count = self._locks[key]
            if current_count <= 1:
                del self._locks[key]
            else:
                self._locks[key] = (current_lock, current_count - 1)


_preview_locks = _KeyedLocks()


def _resolve_soulx_prompt_id(pitch_targets: PitchTargets | None) -> str | None:
    """Return the SoulX clinician prompt id the current request will use.

    Mirrors ``IntonedSynthesisService``'s prompt selection: ``SOULX_PROMPT_ID``
    (when set to a non-``auto`` value) wins verbatim, otherwise the
    pitch-tiered auto-selection.  Resolution failures degrade to a cache miss.
    """

    try:
        targets = pitch_targets or PitchTargets(low_hz=F_LOW_HZ, high_hz=F_HIGH_HZ)
        prompt_id = os.environ.get("SOULX_PROMPT_ID", "auto")
        resolved = select_soulx_prompt(targets, prompt_id or None)
    except Exception:  # noqa: BLE001 - unresolved prompt id must not sink creation
        return None
    return str(resolved) if resolved else None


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


def _validate_phrase_text_details(raw_text: str) -> tuple[str, int]:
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
    return text, syllable_count


def _validate_phrase_text(raw_text: str) -> str:
    text, _ = _validate_phrase_text_details(raw_text)
    return text


def _validate_question_prompt(value: str | None) -> str:
    if value is not None and not isinstance(value, str):
        raise _invalid_phrase("question_prompt must be a string when provided.")
    prompt = _resolve_question_prompt(value)
    if len(prompt) > _MAX_QUESTION_PROMPT_LENGTH:
        raise _invalid_phrase(f"question_prompt exceeds {_MAX_QUESTION_PROMPT_LENGTH} characters.")
    return prompt


_CALIBRATION_NOT_FOUND_MESSAGE = "No vocal calibration exists for the supplied calibration_id."


def _validate_calibration_uuid(calibration_id: str) -> None:
    """Return ``404 CALIBRATION_NOT_FOUND`` for malformed UUIDs (not 503)."""

    try:
        UUID(calibration_id)
    except (ValueError, AttributeError, TypeError):
        raise _error(404, "CALIBRATION_NOT_FOUND", _CALIBRATION_NOT_FOUND_MESSAGE)


def _resolve_calibration(calibration_id: str):
    """Look up a stored calibration; 404 not found / 503 store unavailable."""

    repository = get_calibration_repository()
    try:
        calibration = repository.get_calibration(calibration_id)
    except CalibrationRepositoryUnavailable as exc:
        raise _error(503, "SUPABASE_UNAVAILABLE", "Supabase persistence is unavailable.") from exc
    except Exception as exc:
        raise _error(503, "SUPABASE_UNAVAILABLE", "Supabase persistence is unavailable.") from exc
    if calibration is None:
        raise _error(404, "CALIBRATION_NOT_FOUND", _CALIBRATION_NOT_FOUND_MESSAGE)
    return calibration


def _resolve_calibration_inputs(
    raw_calibration_id: str | None,
) -> tuple[str | None, PitchTargets | None]:
    """Resolve optional calibration id exactly like phrase creation."""

    if raw_calibration_id is None:
        return None, None
    calibration_id = raw_calibration_id.strip()
    _validate_calibration_uuid(calibration_id)
    calibration = _resolve_calibration(calibration_id)
    pitch_targets = PitchTargets(low_hz=calibration.low_hz, high_hz=calibration.high_hz)
    return calibration_id, pitch_targets


# ---------------------------------------------------------------------------
# Shared synthesis helper (create + transient preview)
# ---------------------------------------------------------------------------


async def _synthesize_phrase_audio(
    text: str,
    phrase_id: str,
    *,
    pitch_targets: PitchTargets | None,
    calibration_id: str | None,
    bpm: float,
) -> IntonedPhraseAudio:
    """Run intoned synthesis in a threadpool with create's error mapping.

    Shared by persisted phrase creation and the non-persisting preview route
    so syllable/stress planning, SoulX prompt selection, calibrated pitch
    targets, and verifier failures have one code path.
    """

    try:
        synthesis_service = IntonedSynthesisService(
            stress_service=SyllableStressService(),
            renderer=get_intoned_renderer(),
        )

        def _run_synthesis() -> Any:
            try:
                return synthesis_service.synthesize(
                    text,
                    phrase_id,
                    pitch_targets=pitch_targets,
                    calibration_id=calibration_id,
                    bpm=bpm,
                )
            except TypeError as exc:
                if "bpm" not in str(exc) and "unexpected keyword" not in str(exc):
                    raise
                # Custom/stub services without a bpm parameter.
                return synthesis_service.synthesize(
                    text,
                    phrase_id,
                    pitch_targets=pitch_targets,
                    calibration_id=calibration_id,
                )

        return await run_in_threadpool(_run_synthesis)
    except SynthesisDependencyError as exc:
        logger.warning(
            "Intoned synthesis dependency unavailable for phrase_id=%s: %s",
            phrase_id,
            exc,
        )
        raise _error(
            _SYNTHESIS_DEPENDENCY_STATUS,
            "SYNTHESIS_UNAVAILABLE",
            "Local TTS, Praat, alignment, or another synthesis dependency is unavailable.",
        ) from exc
    except SynthesisError as exc:
        logger.error(
            "Intoned synthesis failed for phrase_id=%s: %s",
            phrase_id,
            exc,
        )
        raise _error(
            _SYNTHESIS_ERROR_STATUS,
            "SYNTHESIS_FAILED",
            "Intoned audio synthesis failed; no phrase was marked ready.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected intoned synthesis failure for phrase_id=%s", phrase_id)
        raise _error(
            _SYNTHESIS_ERROR_STATUS,
            "SYNTHESIS_FAILED",
            "Intoned audio synthesis failed; no phrase was marked ready.",
        ) from exc


def _build_preview_id(
    *,
    text: str,
    bpm: float,
    pitch_targets: PitchTargets | None,
    calibration_id: str | None,
    prompt_id: str | None,
) -> str:
    """Privacy-safe stable hash of every input that changes rendered audio."""

    low_hz = pitch_targets.low_hz if pitch_targets is not None else F_LOW_HZ
    high_hz = pitch_targets.high_hz if pitch_targets is not None else F_HIGH_HZ
    payload = json.dumps(
        [
            "phrase-preview-v1",
            text,
            float(bpm),
            float(low_hz),
            float(high_hz),
            calibration_id or "",
            _SYNTHESIS_ENGINE,
            prompt_id or "auto",
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _format_bpm_header(bpm: float) -> str:
    value = float(bpm)
    return str(int(value)) if value.is_integer() else f"{value:g}"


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
    calibration_id = row.get("calibration_id")
    return Phrase(
        id=str(row.get("id") or ""),
        patient_id=str(row.get("patient_id")) if row.get("patient_id") else None,
        text=str(row.get("text") or ""),
        question_prompt=str(row.get("question_prompt") or DEFAULT_QUESTION_PROMPT),
        bpm=int(round(float(row.get("bpm") or _BPM))),
        syllables=syllable_items,
        syllable_onsets_ms=onsets,
        reference_f0_hz=f0s,
        reference_audio_path=str(reference_audio_path) if reference_audio_path else None,
        created_at=created_at,
        syllable_count=len(syllable_items) if syllable_items else None,
        calibration_id=str(calibration_id) if calibration_id else None,
        target_low_hz=_optional_float(row.get("target_low_hz")),
        target_high_hz=_optional_float(row.get("target_high_hz")),
        synthesis_engine=str(row.get("synthesis_engine")) if row.get("synthesis_engine") else None,
        soulx_prompt_id=str(row.get("soulx_prompt_id")) if row.get("soulx_prompt_id") else None,
    )


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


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
    object_path: str,
    phrase_id: str | None = None,
    created_at: str | None = None,
    calibration_id: str | None = None,
    target_low_hz: float | None = None,
    target_high_hz: float | None = None,
    bpm: float = _BPM,
    synthesis_engine: str | None = None,
    soulx_prompt_id: str | None = None,
    patient_id: str | None = None,
) -> dict:
    """Insert a phrase row; JSONB payloads are real arrays, never JSON strings."""

    reserved_id = phrase_id or str(uuid4())
    timestamp = created_at or datetime.now(UTC).isoformat()
    payload = {
        "id": reserved_id,
        "text": text,
        "question_prompt": question_prompt,
        "bpm": int(round(float(bpm))),
        "syllables": syllables,
        "syllable_onsets_ms": [float(value) for value in onsets],
        "reference_audio_path": object_path,
        "reference_f0_hz": [float(value) for value in f0s],
        "created_at": timestamp,
    }
    if calibration_id is not None:
        payload["calibration_id"] = calibration_id
    if target_low_hz is not None:
        payload["target_low_hz"] = float(target_low_hz)
    if target_high_hz is not None:
        payload["target_high_hz"] = float(target_high_hz)
    if synthesis_engine is not None:
        payload["synthesis_engine"] = synthesis_engine
    if soulx_prompt_id is not None:
        payload["soulx_prompt_id"] = soulx_prompt_id
    if patient_id is not None:
        payload["patient_id"] = patient_id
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


def _get_stored_phrase(phrase_id: str) -> Phrase | None:
    client = get_supabase_client()
    response = client.from_("phrases").select(_PHRASE_SELECT_COLUMNS).eq("id", phrase_id).maybe_single().execute()
    rows = _as_rows(response.data if response else None)
    return _row_to_phrase(rows[0]) if rows else None


def _is_shared_phrase(phrase: Phrase) -> bool:
    """Only uncalibrated catalogue content is public during auth rollout."""

    return (
        phrase.patient_id is None
        and phrase.calibration_id is None
        and phrase.target_low_hz is None
        and phrase.target_high_hz is None
    )


def _cleanup_partial_phrase(phrase_id: str, *, db_row_may_exist: bool) -> None:
    _remove_storage_object(phrase_id)
    if db_row_may_exist:
        _remove_phrase_record(phrase_id)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/phrases", status_code=status.HTTP_201_CREATED)
async def create_phrase_endpoint(
    body: PhraseCreate,
    user: UserProfile = Depends(get_current_user),  # noqa: B008
) -> Phrase:
    """Create, render, upload, cache, and return one intoned phrase."""

    if user.role != "patient":
        raise _error(403, "FORBIDDEN", "Only patients can create phrases.")

    text = _validate_phrase_text(body.text)
    question_prompt = _validate_question_prompt(body.question_prompt)
    phrase_id = str(uuid4())
    object_path = REFERENCE_OBJECT_PATH_TEMPLATE.format(phrase_id=phrase_id)

    calibration_id, pitch_targets = _resolve_calibration_inputs(body.calibration_id)
    if calibration_id is not None:
        try:
            calibration = get_calibration_repository().get_calibration(calibration_id)
        except CalibrationRepositoryUnavailable as exc:
            raise _error(503, "SUPABASE_UNAVAILABLE", "Supabase persistence is unavailable.") from exc
        require_patient_access(user, calibration.patient_id if calibration else None)

    bpm: float = float(body.bpm) if getattr(body, "bpm", None) is not None else float(_BPM)
    if not math.isfinite(bpm) or bpm <= 0:
        raise _invalid_phrase("bpm must be a positive finite number.")

    engine = _SYNTHESIS_ENGINE
    soulx_prompt_id = _resolve_soulx_prompt_id(pitch_targets)

    # Reuse an identical calibrated render when one already exists:
    # keyed on (text, bpm, low_hz, high_hz, calibration_id, prompt, engine).
    try:
        existing = _find_phrase_by_text(text)
    except Exception:  # noqa: BLE001 - cache miss must not sink creation
        existing = None
    reuse_ok = (
        existing is not None
        and existing.reference_audio_path
        and existing.patient_id == user.user_id
        and existing.text == text
        and existing.question_prompt == question_prompt
        and int(round(float(existing.bpm))) == int(round(bpm))
        and existing.calibration_id == calibration_id
        and existing.synthesis_engine == engine
        and (
            (pitch_targets is None and existing.target_low_hz is None)
            or (
                pitch_targets is not None
                and existing.target_low_hz is not None
                and math.isclose(existing.target_low_hz, pitch_targets.low_hz)
                and existing.target_high_hz is not None
                and math.isclose(existing.target_high_hz, pitch_targets.high_hz)
            )
        )
    )
    # A SoulX cache hit must also come from the same clinician prompt; an
    # unresolved current prompt id degrades safely to a cache miss.
    reuse_ok = (
        reuse_ok
        and soulx_prompt_id is not None
        and existing is not None
        and existing.soulx_prompt_id == soulx_prompt_id
    )
    if reuse_ok:
        return existing

    audio = await _synthesize_phrase_audio(
        text,
        phrase_id,
        pitch_targets=pitch_targets,
        calibration_id=calibration_id,
        bpm=bpm,
    )
    soulx_prompt_id = getattr(audio, "soulx_prompt_id", None)

    # Synthesis produces no phrase row/object yet.  Any upload error cleans up
    # any partial object; no phrase row can claim ready audio on upload failure.
    try:
        uploaded_path = upload_intoned_audio(phrase_id, audio.wav_bytes)
        if uploaded_path != object_path:
            raise RuntimeError("Upload returned an unexpected object path.")
    except Exception as exc:
        _remove_storage_object(phrase_id)
        raise _error(
            _SYNTHESIS_ERROR_STATUS,
            "STORAGE_UPLOAD_FAILED",
            "Generated reference audio upload failed; no ready phrase was created.",
        ) from exc

    syllables = [
        {
            "text": segment.text,
            "stress": segment.stress,
            "onset_ms": float(segment.onset_ms),
        }
        for segment in audio.plan.syllables
    ]
    syllable_onsets_ms = [float(value) for value in audio.syllable_onsets_ms]
    reference_f0_hz = [float(value) for value in audio.reference_f0_hz]

    n = len(syllables)
    if not (n == len(syllable_onsets_ms) == len(reference_f0_hz)):
        _remove_storage_object(phrase_id)
        raise _error(_SYNTHESIS_ERROR_STATUS, "SYNTHESIS_FAILED", "Syllable metadata counts did not match.")
    if n == 0:
        _remove_storage_object(phrase_id)
        raise _error(_SYNTHESIS_ERROR_STATUS, "SYNTHESIS_FAILED", "No syllables were rendered.")

    created_at = datetime.now(UTC).isoformat()
    try:
        inserted = _insert_phrase(
            text=text,
            question_prompt=question_prompt,
            syllables=syllables,
            onsets=syllable_onsets_ms,
            f0s=reference_f0_hz,
            object_path=object_path,
            phrase_id=phrase_id,
            created_at=created_at,
            calibration_id=calibration_id,
            target_low_hz=audio.target_low_hz,
            target_high_hz=audio.target_high_hz,
            bpm=bpm,
            synthesis_engine=engine,
            soulx_prompt_id=soulx_prompt_id,
            patient_id=user.user_id,
        )
        merged = {**inserted, "reference_audio_path": object_path}
        phrase = _row_to_phrase(merged)
        if not phrase.id:
            raise RuntimeError("Database returned no phrase id.")
        if phrase.reference_audio_path != object_path:
            raise RuntimeError("Database returned a mismatched reference audio path.")
        if len(phrase.syllables) != n:
            raise RuntimeError("Database returned mismatched syllables.")
        if len(phrase.syllable_onsets_ms) != n or len(phrase.reference_f0_hz) != n:
            raise RuntimeError("Database returned mismatched metadata.")
        return phrase
    except Exception as exc:
        _cleanup_partial_phrase(phrase_id, db_row_may_exist=True)
        raise _error(
            _SYNTHESIS_ERROR_STATUS,
            "DATABASE_INSERT_FAILED",
            "Generated phrase persistence failed; partial uploads were cleaned up.",
        ) from exc


@router.post(
    "/phrases/preview",
    response_class=Response,
    responses={
        200: {
            "description": "Transient intoned phrase audio (raw WAV bytes, never persisted).",
            "content": {
                AUDIO_MIME_TYPE: {
                    "schema": {"type": "string", "format": "binary"},
                }
            },
        }
    },
)
async def preview_phrase_endpoint(
    body: PhrasePreviewCreate,
    user: UserProfile | None = Depends(get_optional_current_user),  # noqa: B008
) -> Response:
    """Synthesize and return draft phrase audio without any persistence.

    No phrase row, Storage upload, therapy session/attempt, score, or History
    entry is created.  A bounded in-memory TTL/LRU cache (idle 10 minutes,
    max 32 entries / 32 MiB) avoids regenerating expensive SoulX audio for
    repeated taps; it disappears with the process and is never persisted.
    """

    if body.calibration_id is not None:
        if user is not None and user.role != "patient":
            raise _error(403, "FORBIDDEN", "Only patients can use personal vocal calibrations.")
        if user is None:
            raise HTTPException(
                status_code=401,
                detail={"code": "UNAUTHORIZED", "message": "A valid bearer token is required."},
                headers={"WWW-Authenticate": "Bearer"},
            )
        calibration_id = normalize_uuid(body.calibration_id)
        if calibration_id is None:
            raise _error(404, "CALIBRATION_NOT_FOUND", _CALIBRATION_NOT_FOUND_MESSAGE)
        try:
            calibration = _resolve_calibration(calibration_id)
            require_patient_access(user, calibration.patient_id)
        except HTTPException:
            raise
        except Exception as exc:
            raise _error(503, "AUTHORIZATION_UNAVAILABLE", "Access control service is unavailable.") from exc
    text, syllable_count = _validate_phrase_text_details(body.text)
    calibration_id, pitch_targets = _resolve_calibration_inputs(body.calibration_id)

    bpm: float = float(body.bpm) if body.bpm is not None else float(_BPM)
    if not math.isfinite(bpm) or bpm <= 0:
        raise _invalid_phrase("bpm must be a positive finite number.")

    prompt_id = _resolve_soulx_prompt_id(pitch_targets)
    preview_id = _build_preview_id(
        text=text,
        bpm=bpm,
        pitch_targets=pitch_targets,
        calibration_id=calibration_id,
        prompt_id=prompt_id,
    )

    cache_status = "miss"
    entry = _preview_cache.get(preview_id)
    if entry is None:
        # Single-flight: at most one GPU render per preview hash at a time.
        await run_in_threadpool(_preview_locks.acquire, preview_id)
        try:
            entry = _preview_cache.get(preview_id)
            if entry is not None:
                cache_status = "hit"
            else:
                audio = await _synthesize_phrase_audio(
                    text,
                    f"preview-{preview_id[:32]}",
                    pitch_targets=pitch_targets,
                    calibration_id=calibration_id,
                    bpm=bpm,
                )
                wav_bytes = bytes(audio.wav_bytes) if audio.wav_bytes else b""
                rendered_syllables = len(audio.plan.syllables)
                if not wav_bytes or rendered_syllables <= 0:
                    raise _error(
                        _SYNTHESIS_ERROR_STATUS,
                        "SYNTHESIS_FAILED",
                        "Intoned audio synthesis failed; no phrase was marked ready.",
                    )
                if rendered_syllables != syllable_count:
                    raise _error(
                        _SYNTHESIS_ERROR_STATUS,
                        "SYNTHESIS_FAILED",
                        "Syllable metadata counts did not match.",
                    )
                _preview_cache.put(preview_id, wav_bytes, syllable_count)
                entry = _PreviewCacheEntry(
                    wav_bytes=wav_bytes,
                    syllable_count=syllable_count,
                    last_used_at=time.monotonic(),
                )
        finally:
            _preview_locks.release(preview_id)
    else:
        cache_status = "hit"

    headers = {
        "Cache-Control": "no-store",
        "X-Preview-Id": preview_id,
        "X-Syllable-Count": str(entry.syllable_count),
        "X-BPM": _format_bpm_header(bpm),
        "X-Preview-Cache": cache_status,
        "Content-Disposition": 'inline; filename="preview.wav"',
    }
    return Response(content=entry.wav_bytes, media_type=AUDIO_MIME_TYPE, headers=headers)


@router.get("/phrases")
async def list_phrases_endpoint(
    user: UserProfile | None = Depends(get_optional_current_user),  # noqa: B008
) -> list[Phrase]:
    client = get_supabase_client()
    response = client.from_("phrases").select(_PHRASE_SELECT_COLUMNS).order("created_at", desc=False).execute()
    phrases = [_row_to_phrase(row) for row in _as_rows(response.data)]
    if user is None:
        return [phrase for phrase in phrases if _is_shared_phrase(phrase)]
    patient_ids = {user.user_id} if user.role == "patient" else set(patient_ids_for_clinician(user.user_id))
    return [
        phrase
        for phrase in phrases
        if _is_shared_phrase(phrase) or phrase.patient_id in patient_ids
    ]


@router.get("/phrases/{phrase_id}/reference-audio")
async def get_reference_audio_endpoint(
    phrase_id: str,
    user: UserProfile | None = Depends(get_optional_current_user),  # noqa: B008
) -> StreamingResponse:
    try:
        phrase = _get_stored_phrase(phrase_id)
    except Exception as exc:
        raise _error(500, "STORAGE_AUDIO_UNAVAILABLE", "Generated reference audio could not be retrieved.") from exc
    if phrase is None:
        raise _error(404, "PHRASE_NOT_FOUND", "No therapy phrase exists for the supplied phrase_id.")
    if not _is_shared_phrase(phrase):
        if user is None:
            raise _error(404, "PHRASE_NOT_FOUND", "No therapy phrase exists for the supplied phrase_id.")
        require_patient_access(user, phrase.patient_id)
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


__all__ = [
    "IntonedSynthesisService",
    "SynthesisDependencyError",
    "SynthesisError",
    "register_phrases_router",
    "router",
]

