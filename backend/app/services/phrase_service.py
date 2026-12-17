"""Business logic for dynamic intoned phrase creation (FR-PHR-01/02/03).

This module holds everything that is not an HTTP concern for the phrases
router: validation/normalization helpers, structured error helpers, and the
Supabase/DB row helpers used to persist and read generated phrases plus their
reference audio.  Route handlers in ``backend.app.routers.phrases`` import these
helpers and keep only FastAPI route definitions and the response envelope.

Every API error uses ``{detail: {code, message}}``.  Phrase synthesis itself
(``IntonedSynthesisService``) and the audio upload/download plumbing remain
where the router needs them; this service only owns text validation and the
phrase-row persistence primitives.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from fastapi import HTTPException

from ..core.constants import (
    DEFAULT_QUESTION_PROMPT,
    REFERENCE_OBJECT_PATH_TEMPLATE,
)
from ..models import Phrase, Syllable, SyllableStress
from ..supabase_client import get_supabase_client
from .syllable_stress import SyllableStressService

_MAX_PHRASE_LENGTH: int = 200
_MAX_QUESTION_PROMPT_LENGTH: int = 500
_MAX_SYLLABLES: int = 32
_BPM: Literal[55] = 55
_SYNTHESIS_ERROR_STATUS: int = 500
_SYNTHESIS_DEPENDENCY_STATUS: int = 503

_PHRASE_SELECT_COLUMNS = (
    "id,text,question_prompt,bpm,syllables,syllable_onsets_ms,reference_f0_hz,"
    "reference_audio_path,created_at"
)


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
    object_path: str,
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


def _get_stored_phrase(phrase_id: str) -> Phrase | None:
    client = get_supabase_client()
    response = client.from_("phrases").select(_PHRASE_SELECT_COLUMNS).eq("id", phrase_id).maybe_single().execute()
    rows = _as_rows(response.data if response else None)
    return _row_to_phrase(rows[0]) if rows else None


def _cleanup_partial_phrase(phrase_id: str, *, db_row_may_exist: bool) -> None:
    _remove_storage_object(phrase_id)
    if db_row_may_exist:
        _remove_phrase_record(phrase_id)


__all__ = [
    "_BPM",
    "_MAX_PHRASE_LENGTH",
    "_MAX_QUESTION_PROMPT_LENGTH",
    "_MAX_SYLLABLES",
    "_PHRASE_SELECT_COLUMNS",
    "_SYNTHESIS_DEPENDENCY_STATUS",
    "_SYNTHESIS_ERROR_STATUS",
    "_as_rows",
    "_cleanup_partial_phrase",
    "_error",
    "_find_phrase_by_text",
    "_get_stored_phrase",
    "_insert_phrase",
    "_invalid_phrase",
    "_json_array",
    "_normalize_text",
    "_number_list",
    "_remove_phrase_record",
    "_remove_storage_object",
    "_resolve_question_prompt",
    "_row_to_phrase",
    "_syllable_stress",
    "_syllables",
    "_validate_phrase_text",
    "_validate_question_prompt",
]
