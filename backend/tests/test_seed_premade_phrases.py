"""Tests for the pre-seeded prototype phrase seeding (FR-PHR-02)."""

from __future__ import annotations

import pytest

import backend.app.scripts.seed_premade_phrases as seed_module
from backend.app.core.constants import REFERENCE_OBJECT_PATH_TEMPLATE, T_BEAT_MS
from backend.app.services.intoned_synthesis.intoned_synthesis import (
    IntonedPhraseAudio,
    SynthesisDependencyError,
    SynthesisError,
)
from backend.app.services.create_sentence.syllable_stress import SyllablePlan, SyllableSegment


def test_required_seed_phrases_match_contract() -> None:
    texts = [entry["text"] for entry in seed_module.REQUIRED_PHRASES]
    assert texts == ["I want water", "Sleepy"]


def test_seed_question_prompts_are_set() -> None:
    thirsty_prompt = seed_module.REQUIRED_PHRASES[0]["question_prompt"]
    sleepy_prompt = seed_module.REQUIRED_PHRASES[1]["question_prompt"]
    assert thirsty_prompt == "You are thirsty. What do you say?"
    assert sleepy_prompt == "You are sleepy. What do you say?"
    assert seed_module.REQUIRED_PHRASES[2 - 2]["question_prompt"]


def test_seed_object_path_template_is_private_ref_path() -> None:
    assert REFERENCE_OBJECT_PATH_TEMPLATE == "{phrase_id}/ref_55bpm.wav"
    assert T_BEAT_MS == 1090.9


class _StubSynthesisService:
    def __init__(self, failure: BaseException | None = None) -> None:
        self.failure = failure
        self.calls: list[str] = []

    def synthesize(self, text: str, phrase_id: str):
        self.calls.append(text)
        if self.failure is not None:
            raise self.failure
        plan = SyllablePlan(
            text=text,
            words=(text,),
            syllables=(
                SyllableSegment(text=text, stress="high", onset_ms=0.0, word=text, is_function_word=False),
            ),
        )
        return IntonedPhraseAudio(
            phrase_id=phrase_id,
            wav_bytes=b"RIFFfake-wav-bytes",
            samples=None,
            sample_rate=16000,
            plan=plan,
            syllable_onsets_ms=[0.0],
            reference_f0_hz=[155.6],
            soulx_prompt_id="clinician_low",
        )


def test_seed_premade_phrase_is_idempotent_when_existing(
    monkeypatch: object,
) -> None:
    monkeypatch.setattr(seed_module, "_find_existing_phrase_id", lambda text: "existing-id" if text == "Sleepy" else None)  # type: ignore[attr-defined]
    synthesis = _StubSynthesisService()
    result = seed_module.seed_premade_phrase("Sleepy", seed_module.REQUIRED_PHRASES[1]["question_prompt"], synthesis_service=synthesis)  # type: ignore[attr-defined]
    assert result.status == "skipped"
    assert synthesis.calls == []


def test_seed_premade_phrase_synthesizes_uploads_and_inserts(
    monkeypatch: object,
) -> None:
    import backend.app.scripts.seed_premade_phrases as seed_module

    monkeypatch.setattr(seed_module, "_find_existing_phrase_id", lambda text: None)  # type: ignore[attr-defined]
    monkeypatch.setattr(seed_module, "upload_intoned_audio", lambda phrase_id, wav: f"{phrase_id}/ref_55bpm.wav")  # type: ignore[attr-defined]

    def _insert(*args: object, **kwargs: object) -> dict:
        return {"id": "new-phrase-id", "text": "Sleepy", "created_at": "2026-12-08T00:00:00Z"}

    monkeypatch.setattr(seed_module, "_insert_phrase", _insert)  # type: ignore[attr-defined]
    synthesis = _StubSynthesisService()
    result = seed_module.seed_premade_phrase("Sleepy", seed_module.REQUIRED_PHRASES[1]["question_prompt"], synthesis_service=synthesis)  # type: ignore[attr-defined]
    assert result.status == "seeded"
    assert result.phrase_id == "new-phrase-id"
    assert synthesis.calls == ["Sleepy"]


def test_seed_premade_phrase_reports_tts_unavailable(
    monkeypatch: object,
) -> None:
    monkeypatch.setattr(seed_module, "_find_existing_phrase_id", lambda text: None)  # type: ignore[attr-defined]
    synthesis = _StubSynthesisService(failure=SynthesisDependencyError("SoulX sidecar unavailable"))
    result = seed_module.seed_premade_phrase("Sleepy", seed_module.REQUIRED_PHRASES[1]["question_prompt"], synthesis_service=synthesis)  # type: ignore[attr-defined]
    assert result.status == "failed"
    assert result.error is not None
    assert "TTS_UNAVAILABLE" in result.error


def test_seed_premade_phrase_reports_synthesis_failure(
    monkeypatch: object,
) -> None:
    monkeypatch.setattr(seed_module, "_find_existing_phrase_id", lambda text: None)  # type: ignore[attr-defined]
    synthesis = _StubSynthesisService(failure=SynthesisError("render failed"))
    result = seed_module.seed_premade_phrase("Sleepy", seed_module.REQUIRED_PHRASES[1]["question_prompt"], synthesis_service=synthesis)  # type: ignore[attr-defined]
    assert result.status == "failed"
    assert result.error is not None
    assert "SYNTHESIS_FAILED" in result.error


def test_seed_premade_phrase_storage_failure_cleans_up_partial_upload(monkeypatch) -> None:
    monkeypatch.setattr(seed_module, "_find_existing_phrase_id", lambda text: None)
    removed_objects: list[str] = []
    removed_rows: list[str] = []
    monkeypatch.setattr(seed_module, "_remove_storage_object", lambda phrase_id: removed_objects.append(str(phrase_id)))
    monkeypatch.setattr(seed_module, "_remove_phrase_record", lambda phrase_id: removed_rows.append(str(phrase_id)))

    def _upload(*args: object, **kwargs: object) -> str:
        raise RuntimeError("upload failed")

    monkeypatch.setattr(seed_module, "upload_intoned_audio", _upload)
    result = seed_module.seed_premade_phrase("Sleepy", "You are sleepy. What do you say?", synthesis_service=_StubSynthesisService())  # type: ignore[arg-defined]
    assert result.status == "failed"
    assert removed_objects
    assert removed_objects == removed_rows


def test_seed_premade_phrase_db_failure_removes_upload_and_partial_row(monkeypatch) -> None:
    monkeypatch.setattr(seed_module, "_find_existing_phrase_id", lambda text: None)
    removed_objects: list[str] = []
    removed_rows: list[str] = []
    monkeypatch.setattr(seed_module, "_remove_storage_object", lambda phrase_id: removed_objects.append(str(phrase_id)))
    monkeypatch.setattr(seed_module, "_remove_phrase_record", lambda phrase_id: removed_rows.append(str(phrase_id)))
    monkeypatch.setattr(seed_module, "upload_intoned_audio", lambda phrase_id, wav: f"{phrase_id}/ref_55bpm.wav")

    def _insert(*args: object, **kwargs: object) -> dict:
        raise RuntimeError("db failed")

    monkeypatch.setattr(seed_module, "_insert_phrase", _insert)
    result = seed_module.seed_premade_phrase("Sleepy", "You are sleepy. What do you say?", synthesis_service=_StubSynthesisService())  # type: ignore[arg-defined]
    assert result.status == "failed"
    assert removed_objects == removed_rows
    assert removed_objects


def test_seed_premade_phrase_insert_payload_has_reserved_id_created_at_and_json_arrays(monkeypatch) -> None:
    import json

    monkeypatch.setattr(seed_module, "_find_existing_phrase_id", lambda text: None)
    uploaded_ids: list[str] = []

    def _upload(phrase_id: str, wav: bytes) -> str:
        uploaded_ids.append(phrase_id)
        return f"{phrase_id}/ref_55bpm.wav"

    monkeypatch.setattr(seed_module, "upload_intoned_audio", _upload)
    captured: dict[str, object] = {}

    def _insert(**kwargs: object) -> dict:
        captured.update(kwargs)
        return {"id": kwargs.get("phrase_id"), "created_at": kwargs.get("created_at")}

    monkeypatch.setattr(seed_module, "_insert_phrase", _insert)
    result = seed_module.seed_premade_phrase("Sleepy", "You are sleepy. What do you say?", synthesis_service=_StubSynthesisService())
    assert result.status == "seeded"
    assert result.phrase_id == uploaded_ids[0] == captured["phrase_id"]
    assert captured["object_path"] == f"{uploaded_ids[0]}/ref_55bpm.wav"
    assert captured["question_prompt"]
    assert captured["created_at"]
    assert isinstance(captured["syllables"], list)
    assert isinstance(captured["onsets"], list)
    assert isinstance(captured["f0s"], list)
    assert len(captured["syllables"]) == len(captured["onsets"]) == len(captured["f0s"])
    assert captured["synthesis_engine"] == "soulx"
    assert captured["soulx_prompt_id"] == "clinician_low"
    json.dumps(captured["syllables"], ensure_ascii=False)
    json.dumps(captured["onsets"])
    json.dumps(captured["f0s"])


def test_seed_premade_phrase_missing_supabase_reports_blocker(monkeypatch) -> None:
    def _boom(text: str) -> str | None:
        raise RuntimeError("missing Supabase configuration")

    monkeypatch.setattr(seed_module, "_find_existing_phrase_id", _boom)
    result = seed_module.seed_premade_phrase("Sleepy", "You are sleepy. What do you say?")
    assert result.status == "failed"
    assert result.error is not None
    assert "SUPABASE_UNAVAILABLE" in result.error
    assert result.phrase_id is None


def test_seed_existing_text_skips_without_render_or_delete(monkeypatch) -> None:
    monkeypatch.setattr(seed_module, "_find_existing_phrase_id", lambda text: "existing")
    monkeypatch.setattr(seed_module, "_remove_storage_object", lambda phrase_id: pytest.fail("must not delete"))
    monkeypatch.setattr(seed_module, "_remove_phrase_record", lambda phrase_id: pytest.fail("must not delete"))
    synthesis = _StubSynthesisService()
    result = seed_module.seed_premade_phrase("Sleepy", "x", synthesis_service=synthesis)
    assert result.status == "skipped"
    assert result.phrase_id == "existing"
    assert synthesis.calls == []


def test_run_premade_phrase_seeds_is_idempotent_and_does_not_duplicate(monkeypatch) -> None:
    seeded: set[str] = set()
    calls: list[str] = []

    def _fake(text: str, question_prompt: str) -> seed_module.SeedResult:
        calls.append(text)
        if text in seeded:
            return seed_module.SeedResult(text=text, status="skipped", phrase_id="existing")
        seeded.add(text)
        return seed_module.SeedResult(text=text, status="seeded", phrase_id="new")

    monkeypatch.setattr(seed_module, "seed_premade_phrase", _fake)
    first = seed_module.run_premade_phrase_seeds()
    second = seed_module.run_premade_phrase_seeds()
    assert [result.status for result in first] == ["seeded", "seeded"]
    assert [result.status for result in second] == ["skipped", "skipped"]
    assert [text for text in calls if text == "I want water"] == ["I want water", "I want water"]
    assert len(seeded) == 2


def test_seed_premade_phrase_reports_storage_or_db_failure(
    monkeypatch: object,
) -> None:
    monkeypatch.setattr(seed_module, "_find_existing_phrase_id", lambda text: None)  # type: ignore[attr-defined]
    synthesis = _StubSynthesisService()
    monkeypatch.setattr(seed_module, "upload_intoned_audio", lambda phrase_id, wav: (_ for _ in ()).throw(RuntimeError("boom")))  # type: ignore[attr-defined]
    result = seed_module.seed_premade_phrase("Sleepy", seed_module.REQUIRED_PHRASES[1]["question_prompt"], synthesis_service=synthesis)  # type: ignore[attr-defined]
    assert result.status == "failed"
    assert result.error is not None
    assert "STORAGE_OR_DB_FAILED" in result.error
