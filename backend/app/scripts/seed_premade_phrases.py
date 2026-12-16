"""Pre-seed the required prototype phrases ("I want water" + "Sleepy").

With the OpenUTAU + DiffSinger external-render workflow, seeding generates the
OpenUTAU USTX project, inserts the phrase row (with no audio yet), and records a
synthesis job in ``awaiting_render`` state.  Audio is produced later by an
operator in OpenUTAU and imported via the synthesis-job import endpoint.

Idempotent per normalized phrase text: existing rows are checked first and are
never deleted, overwritten, or duplicated.  Blockers (missing voicebank config,
project generation failure, or Supabase setup/access) are reported explicitly
and the script exits non-zero.  It never inserts rows with fabricated audio.

Run from repository root:::

    python -m backend.app.scripts.seed_premade_phrases

or from ``backend/``:::

    python -m app.scripts.seed_premade_phrases
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from ..constants import REFERENCE_OBJECT_PATH_TEMPLATE
from ..services.openutau_project import (
    OpenUtauProjectError,
    OpenUtauProjectGenerator,
    load_voicebank_config,
)
from ..services.structured_phrase import (
    StructuredPhraseError,
    build_structured_phrase,
)
from ..services.synthesis_jobs import create_job
from ..services.syllable_stress import SyllableStressService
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
    "reference_audio_path,created_at"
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
    normalized_text = _normalize_text(text)
    client = get_supabase_client()
    response = client.from_("phrases").select("id").eq("text", normalized_text).limit(1).execute()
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
    phrase_id: str,
    created_at: str,
) -> dict:
    payload = {
        "id": phrase_id,
        "text": text,
        "question_prompt": question_prompt,
        "bpm": _BPM,
        "syllables": syllables,
        "syllable_onsets_ms": [float(value) for value in onsets],
        "reference_audio_path": None,
        "reference_f0_hz": [float(value) for value in f0s],
        "created_at": created_at,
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


def _cleanup_partial(phrase_id: str, *, db_row_may_exist: bool) -> None:
    _remove_storage_object(phrase_id)
    if db_row_may_exist:
        _remove_phrase_record(phrase_id)


def seed_premade_phrase(text: str, question_prompt: str) -> SeedResult:
    """Generate a project + phrase + job for one pre-seeded phrase; idempotent."""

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
    try:
        config = load_voicebank_config()
        if not config.configured:
            return SeedResult(
                text=normalized_text,
                status="failed",
                error="VOICEBANK_UNAVAILABLE: OPENUTAU_SINGER is not configured.",
            )

        structured = build_structured_phrase(
            normalized_text,
            stress_service=SyllableStressService(),
        )
        project_path = OpenUtauProjectGenerator(config).write(structured, phrase_id)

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
        if not (len(syllables) == len(onsets) == len(f0s) and syllables):
            raise StructuredPhraseError("Rendered syllable metadata counts do not match.")

        _insert_phrase(
            text=normalized_text,
            question_prompt=normalized_question,
            syllables=syllables,
            onsets=onsets,
            f0s=f0s,
            phrase_id=phrase_id,
            created_at=datetime.now(UTC).isoformat(),
        )
        create_job(phrase_id, status="awaiting_render", project_path=str(project_path))
        return SeedResult(text=normalized_text, status="seeded", phrase_id=phrase_id)
    except StructuredPhraseError as exc:
        _cleanup_partial(phrase_id, db_row_may_exist=True)
        return SeedResult(text=normalized_text, status="failed", error=f"SYNTHESIS_FAILED: {exc}")
    except OpenUtauProjectError as exc:
        _cleanup_partial(phrase_id, db_row_may_exist=True)
        return SeedResult(text=normalized_text, status="failed", error=f"SYNTHESIS_FAILED: {exc}")
    except Exception as exc:  # noqa: BLE001 - explicit storage/db/project blocker
        _cleanup_partial(phrase_id, db_row_may_exist=True)
        return SeedResult(
            text=normalized_text,
            status="failed",
            error=f"STORAGE_OR_DB_FAILED: {type(exc).__name__}",
        )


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
