"""Pre-seed the required prototype phrases ("I want water" + "Sleepy").

Runs the full FR-PHR-03 pipeline (syllable/stress planning -> intoned synthesis
-> private storage upload -> DB insert) for each required pre-seeded phrase.
Idempotent per normalized phrase text: existing rows are checked first and are
never deleted, overwritten, or duplicated.

Blocker reporting: if the SoulX-Singer sidecar, synthesis dependencies, or
Supabase setup/access block rendering/upload/insert, the script reports the
failure explicitly and exits non-zero.  It never inserts rows with fabricated
audio, null placeholders, or local temporary paths.

Run from repository root (with backend runtime dependencies + the SoulX-Singer
sidecar running)::

    python -m backend.app.scripts.seed_premade_phrases

or from ``backend/``::

    python -m app.scripts.seed_premade_phrases
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from ..core.constants import (
    REFERENCE_OBJECT_PATH_TEMPLATE,
)
from ..services.intoned_synthesis.intoned_synthesis import (
    IntonedPhraseAudio,
    IntonedSynthesisService,
    SynthesisDependencyError,
    SynthesisError,
    upload_intoned_audio,
)
from ..services.create_sentence.syllable_stress import SyllableStressService
from ..services.soulx_singer.renderer import get_intoned_renderer
from ..supabase_client import get_supabase_client

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

REQUIRED_PHRASES: tuple[dict[str, str], ...] = (
    {
        "text": "I want water",
        "question_prompt": "You are thirsty. What do you say?",
    },
    {
        "text": "Sleepy",
        "question_prompt": "You are sleepy. What do you say?",
    },
)

_BPM: int = 55
_PHRASE_SELECT_COLUMNS = (
    "id,text,question_prompt,bpm,syllables,syllable_onsets_ms,reference_f0_hz,"
    "reference_audio_path,created_at,synthesis_engine,soulx_prompt_id"
)


@dataclass
class SeedResult:
    text: str
    status: str  # "seeded" | "skipped" | "failed"
    phrase_id: str | None = None
    error: str | None = None


def _normalize_text(value: str) -> str:
    return " ".join(value.strip().split())


def _find_existing_phrase_id(text: str) -> str | None:
    """Return an *uncalibrated* existing default phrase id, else None.

    Only default seeds match here; a user-calibrated phrase (``calibration_id``
    set) or one whose calibration was deleted (``ON DELETE SET NULL`` leaves
    ``target_low_hz``/``target_high_hz`` set) never blocks default seeding.
    """

    normalized_text = _normalize_text(text)
    client = get_supabase_client()
    response = (
        client.from_("phrases")
        .select("id")
        .eq("text", normalized_text)
        .is_("calibration_id", "null")
        .is_("target_low_hz", "null")
        .limit(1)
        .execute()
    )
    rows = response.data or []
    if not rows:
        return None
    if isinstance(rows, dict):
        return str(rows.get("id") or "") or None
    first = rows[0] if isinstance(rows, list) else None
    if not isinstance(first, dict):
        return None
    return str(first.get("id") or "") or None


def _insert_phrase(
    text: str,
    question_prompt: str,
    syllables: list[dict],
    onsets: list[float],
    f0s: list[float],
    object_path: str,
    phrase_id: str | None = None,
    created_at: str | None = None,
    synthesis_engine: str = "soulx",
    soulx_prompt_id: str | None = None,
) -> dict:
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
        "synthesis_engine": synthesis_engine,
        "soulx_prompt_id": soulx_prompt_id,
    }
    client = get_supabase_client()
    response = (
        client.from_("phrases")
        .insert(payload)
        .select(_PHRASE_SELECT_COLUMNS)
        .single()
        .execute()
    )
    data = response.data or {}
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
    try:
        client = get_supabase_client()
        object_path = REFERENCE_OBJECT_PATH_TEMPLATE.format(phrase_id=phrase_id)
        client.storage.from_("phrases").remove([object_path])
    except Exception:  # noqa: BLE001,S110 - cleanup must not mask original failure
        pass


def _remove_phrase_record(phrase_id: str) -> None:
    try:
        client = get_supabase_client()
        client.from_("phrases").delete().eq("id", phrase_id).execute()
    except Exception:  # noqa: BLE001,S110 - cleanup must not mask original failure
        pass


def seed_premade_phrase(
    text: str,
    question_prompt: str,
    synthesis_service: IntonedSynthesisService | None = None,
) -> SeedResult:
    """Synthesize + upload + insert one pre-seeded phrase; idempotent per text."""

    normalized_text = _normalize_text(text)
    normalized_question = _normalize_text(question_prompt) or "What would you like to say?"

    try:
        existing_id = _find_existing_phrase_id(normalized_text)
    except Exception as exc:  # noqa: BLE001 - explicit Supabase blocker
        return SeedResult(
            text=normalized_text,
            status="failed",
            error=f"SUPABASE_UNAVAILABLE: {type(exc).__name__}",
        )
    if existing_id:
        return SeedResult(text=normalized_text, status="skipped", phrase_id=existing_id)

    phrase_id = str(uuid4())
    object_path = REFERENCE_OBJECT_PATH_TEMPLATE.format(phrase_id=phrase_id)
    try:
        synthesis = synthesis_service or IntonedSynthesisService(
            stress_service=SyllableStressService(),
            renderer=get_intoned_renderer(),
        )
        audio: IntonedPhraseAudio = synthesis.synthesize(normalized_text, phrase_id)
        uploaded_object_path = upload_intoned_audio(phrase_id, audio.wav_bytes)
        if uploaded_object_path != object_path:
            raise RuntimeError("Upload returned an unexpected object path.")

        syllables = [
            {"text": segment.text, "stress": segment.stress, "onset_ms": float(segment.onset_ms)}
            for segment in audio.plan.syllables
        ]
        onsets = [float(value) for value in audio.syllable_onsets_ms]
        f0s = [float(value) for value in audio.reference_f0_hz]
        n = len(syllables)
        if not (n == len(onsets) == len(f0s)):
            raise SynthesisError("Rendered syllable metadata counts do not match.")
        if n == 0:
            raise SynthesisError("No syllables were rendered.")

        inserted = _insert_phrase(
            text=normalized_text,
            question_prompt=normalized_question,
            syllables=syllables,
            onsets=onsets,
            f0s=f0s,
            object_path=object_path,
            phrase_id=phrase_id,
            created_at=datetime.now(UTC).isoformat(),
            synthesis_engine="soulx",
            soulx_prompt_id=getattr(audio, "soulx_prompt_id", None),
        )
        returned_id = str(inserted.get("id") or phrase_id)
        return SeedResult(text=normalized_text, status="seeded", phrase_id=returned_id)
    except SynthesisDependencyError as exc:
        _cleanup_partial(phrase_id, db_row_may_exist=True)
        return SeedResult(text=normalized_text, status="failed", error=f"TTS_UNAVAILABLE: {exc}")
    except SynthesisError as exc:
        _cleanup_partial(phrase_id, db_row_may_exist=True)
        return SeedResult(text=normalized_text, status="failed", error=f"SYNTHESIS_FAILED: {exc}")
    except Exception as exc:  # noqa: BLE001 - explicit storage/db/synthesis blocker
        # Distinguish missing local TTS setup where possible while returning a
        # failed result (never a fabricated ready phrase).
        if _is_tts_configuration_blocker(exc):
            error = f"TTS_UNAVAILABLE: {type(exc).__name__}"
        else:
            error = f"STORAGE_OR_DB_FAILED: {type(exc).__name__}"
        _cleanup_partial(phrase_id, db_row_may_exist=True)
        return SeedResult(text=normalized_text, status="failed", error=error)


def _is_tts_configuration_blocker(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    return (
        name in {"synthesidependencyerror", "soulxdependencyerror"}
        or "soulx" in message
        or "sidecar" in message
        or "praat" in message
        or "parselmouth" in message
    )


def _cleanup_partial(phrase_id: str, *, db_row_may_exist: bool) -> None:
    _remove_storage_object(phrase_id)
    if db_row_may_exist:
        _remove_phrase_record(phrase_id)


def run_premade_phrase_seeds() -> list[SeedResult]:
    results: list[SeedResult] = []
    for seed in REQUIRED_PHRASES:
        results.append(seed_premade_phrase(seed["text"], seed["question_prompt"]))
    return results


def main(argv: list[str] | None = None) -> int:
    del argv  # no flags; deterministic required prototype seeds
    results = run_premade_phrase_seeds()
    failed = [result for result in results if result.status == "failed"]
    for result in results:
        print(f"seed {result.text}: {result.status}" + (f" ({result.error})" if result.error else ""))
    if failed:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
