"""Tests for the phrase creation/list/audio API (FR-PHR-01/02/03)."""

from __future__ import annotations

import pytest

import backend.app.routers.phrases as phrases_module
from backend.app.core.constants import DEFAULT_QUESTION_PROMPT
from backend.app.services.vocal_calibration.repository import InMemoryCalibrationRepository


def _detail(response) -> dict:
    return response.json()["detail"]


def test_post_phrase_synthesizes_uploads_and_returns_phrase(client) -> None:
    response = client.post("/api/v1/phrases", json={"text": "  I    want water "})
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["text"] == "I want water"
    assert body["question_prompt"] == DEFAULT_QUESTION_PROMPT
    assert body["bpm"] == 55
    assert len(body["syllables"]) == 4
    assert body["syllable_onsets_ms"] == [0.0, 1090.9, 2181.8, 3272.7]
    assert body["reference_f0_hz"] == [130.8, 155.6, 155.6, 130.8]
    assert str(body["reference_audio_path"]).endswith("/ref_55bpm.wav")
    assert body["syllable_count"] == 4
    assert body["id"]


def test_post_phrase_uses_provided_question_prompt(client) -> None:
    response = client.post("/api/v1/phrases", json={"text": "Sleepy", "question_prompt": "  You are sleepy. What do you say?  "})
    assert response.status_code == 201, response.text
    data = response.json()
    assert data["question_prompt"] == "You are sleepy. What do you say?"
    assert data["text"] == "Sleepy"
    assert len(data["syllables"]) == 2


def test_post_phrase_rejects_empty_or_whitespace_text(client) -> None:
    assert client.post("/api/v1/phrases", json={"text": ""}).status_code == 422
    whitespace = client.post("/api/v1/phrases", json={"text": "   "})
    assert whitespace.status_code == 422
    assert _detail(whitespace)["code"] == "INVALID_PHRASE"
    assert _detail(whitespace)["message"] == "Phrase text must be a non-empty string."
    too_long = client.post("/api/v1/phrases", json={"text": "x" * 500})
    assert too_long.status_code == 422
    assert _detail(too_long)["code"] == "INVALID_PHRASE"
    assert _detail(too_long)["message"] == "Phrase text exceeds 200 characters."


def test_post_phrase_storage_failure_returns_500(client, monkeypatch) -> None:
    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("upload failed")

    monkeypatch.setattr(phrases_module, "upload_intoned_audio", _boom)
    response = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    assert response.status_code == 500
    assert _detail(response)["code"] == "STORAGE_UPLOAD_FAILED"
    assert _detail(response)["message"] == "Generated reference audio upload failed; no ready phrase was created."


def test_post_phrase_database_insert_failure_cleans_up_upload(client, monkeypatch) -> None:
    def _fail_insert(*args: object, **kwargs: object) -> dict:
        raise RuntimeError("insert failed")

    monkeypatch.setattr(phrases_module, "upload_intoned_audio", lambda phrase_id, wav: f"{phrase_id}/ref_55bpm.wav")
    monkeypatch.setattr(phrases_module, "_insert_phrase", _fail_insert)
    response = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    assert response.status_code == 500
    assert _detail(response)["code"] == "DATABASE_INSERT_FAILED"
    assert _detail(response)["message"] == "Generated phrase persistence failed; partial uploads were cleaned up."


def test_post_phrase_optional_question_prompt_omitted_null_blank_defaults_non_null(client) -> None:
    omitted = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    assert omitted.status_code == 201
    assert omitted.json()["question_prompt"] == DEFAULT_QUESTION_PROMPT
    assert omitted.json()["question_prompt"]

    explicit_null = client.post("/api/v1/phrases", json={"text": "Sleepy", "question_prompt": None})
    assert explicit_null.status_code == 201
    assert explicit_null.json()["question_prompt"] == DEFAULT_QUESTION_PROMPT

    blank = client.post("/api/v1/phrases", json={"text": "Sleepy", "question_prompt": "   "})
    assert blank.status_code == 201
    assert blank.json()["question_prompt"] == DEFAULT_QUESTION_PROMPT


def test_post_phrase_normalizes_whitespace_and_unicode_is_preserved_in_metadata(client, monkeypatch) -> None:
    captured: dict[str, object] = {}

    def _capture_insert(**kwargs: object) -> dict:
        captured.update(kwargs)
        phrase_id = str(kwargs["phrase_id"])
        created_at = str(kwargs["created_at"])
        return {
            "id": phrase_id,
            "text": kwargs["text"],
            "question_prompt": kwargs["question_prompt"],
            "bpm": 55,
            "syllables": kwargs["syllables"],
            "syllable_onsets_ms": kwargs["onsets"],
            "reference_f0_hz": kwargs["f0s"],
            "reference_audio_path": kwargs["object_path"],
            "created_at": created_at,
        }

    monkeypatch.setattr(phrases_module, "_insert_phrase", _capture_insert)
    response = client.post(
        "/api/v1/phrases",
        json={"text": "  Sleepy   éléphant\n", "question_prompt": "  You are sleepy.   What do you say?  "},
    )
    assert response.status_code == 201, response.text
    assert response.json()["text"] == "Sleepy éléphant"
    assert response.json()["question_prompt"] == "You are sleepy. What do you say?"
    assert captured["syllables"]
    assert captured["onsets"]
    assert captured["f0s"]
    assert isinstance(captured["syllables"], list)
    assert isinstance(captured["onsets"], list)
    assert isinstance(captured["f0s"], list)
    assert len(captured["syllables"]) == len(captured["onsets"]) == len(captured["f0s"])

    import json

    json.dumps(captured["syllables"], ensure_ascii=False)
    json.dumps(captured["onsets"])
    json.dumps(captured["f0s"])
    serialized = json.dumps(captured["syllables"], ensure_ascii=False)
    assert "é" in serialized or any("é" in item["text"] for item in captured["syllables"] if isinstance(item, dict))


def test_post_phrase_invalid_input_returns_422(client) -> None:
    invalid_bodies = [
        {},
        {"text": ""},
        {"text": "   "},
        {"text": "\n\t  "},
        {"text": "Sleepy", "question_prompt": 123},
        {"text": 123},
        {"text": None},
        {"text": "x" * 500},
        {"text": "Sleepy " * 30},  # syllable maximum, below hard char check either way
        {"text": "hello", "question_prompt": "x" * 1000},
    ]
    for body in invalid_bodies:
        response = client.post("/api/v1/phrases", json=body)
        assert response.status_code == 422, (body, response.text)


def test_post_phrase_syllable_limit_returns_422(client) -> None:
    # Keep character length below _MAX_PHRASE_LENGTH while exceeding syllables.
    text = " ".join(["Sleepy"] * 12)  # 24 syllables; make one more short valid case below
    response = client.post("/api/v1/phrases", json={"text": text})
    assert response.status_code == 201, response.text
    too_many = " ".join(["Sleepy"] * 18)  # 36 syllables, still under char cap
    if len(too_many) > 200:
        too_many = " ".join(["Sleepy"] * 12)
    response = client.post("/api/v1/phrases", json={"text": too_many})
    assert response.status_code == 422
    assert _detail(response)["code"] == "INVALID_PHRASE"
    assert _detail(response)["message"] == "Phrase has 36 syllables; prototype maximum is 32."


def test_storage_upload_failure_removes_partial_object(client, monkeypatch) -> None:
    removed: list[str] = []

    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("upload failed")

    monkeypatch.setattr(phrases_module, "upload_intoned_audio", _boom)
    monkeypatch.setattr(phrases_module, "_remove_storage_object", lambda phrase_id: removed.append(str(phrase_id)))
    response = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    assert response.status_code == 500
    assert _detail(response)["code"] == "STORAGE_UPLOAD_FAILED"
    assert _detail(response)["message"] == "Generated reference audio upload failed; no ready phrase was created."
    assert len(removed) == 1


def test_database_insert_failure_removes_uploaded_object_and_partial_db_row(client, monkeypatch) -> None:
    removed_objects: list[str] = []
    removed_rows: list[str] = []

    monkeypatch.setattr(
        phrases_module,
        "upload_intoned_audio",
        lambda phrase_id, wav: f"{phrase_id}/ref_55bpm.wav",
    )
    monkeypatch.setattr(phrases_module, "_remove_storage_object", lambda phrase_id: removed_objects.append(str(phrase_id)))
    monkeypatch.setattr(phrases_module, "_remove_phrase_record", lambda phrase_id: removed_rows.append(str(phrase_id)))

    def _fail_insert(*args: object, **kwargs: object) -> dict:
        raise RuntimeError("insert failed")

    monkeypatch.setattr(phrases_module, "_insert_phrase", _fail_insert)
    response = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    assert response.status_code == 500
    assert _detail(response)["code"] == "DATABASE_INSERT_FAILED"
    assert _detail(response)["message"] == "Generated phrase persistence failed; partial uploads were cleaned up."
    assert removed_objects
    assert removed_rows
    assert removed_objects == removed_rows


def test_synthesis_failure_returns_500_without_storage_or_db(client, monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(phrases_module, "upload_intoned_audio", lambda *args, **kwargs: calls.append("upload"))

    def _boom(self: object, text: str, phrase_id: str, **kwargs: object) -> object:
        raise phrases_module.SynthesisError("render failed")

    monkeypatch.setattr(phrases_module.IntonedSynthesisService, "synthesize", _boom)
    response = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    assert response.status_code == 500
    assert _detail(response)["code"] == "SYNTHESIS_FAILED"
    assert _detail(response)["message"] == "Intoned audio synthesis failed; no phrase was marked ready."
    assert calls == []


def test_missing_tts_dependency_returns_503(client, monkeypatch) -> None:
    monkeypatch.setattr(
        phrases_module.IntonedSynthesisService,
        "synthesize",
        lambda self, text, phrase_id, **kwargs: (_ for _ in ()).throw(phrases_module.SynthesisDependencyError("SoulX sidecar unavailable")),
    )
    response = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    assert response.status_code == 503
    assert _detail(response)["code"] == "SYNTHESIS_UNAVAILABLE"
    assert _detail(response)["message"] == "Local TTS, Praat, alignment, or another synthesis dependency is unavailable."


def test_generated_object_path_is_private_bucket_relative_and_upload_is_real_wav(client, monkeypatch) -> None:
    uploads: list[tuple[str, bytes]] = []
    inserted_paths: list[str] = []

    def _upload(phrase_id: str, wav: bytes) -> str:
        uploads.append((phrase_id, wav))
        return f"{phrase_id}/ref_55bpm.wav"

    real_insert = phrases_module._insert_phrase

    def _capture_insert(**kwargs: object) -> dict:
        inserted_paths.append(str(kwargs["object_path"]))
        return real_insert(**kwargs)  # type: ignore[arg-type]

    # Do not call real Supabase; use a minimal inserted-row return.
    def _insert(**kwargs: object) -> dict:
        inserted_paths.append(str(kwargs["object_path"]))
        return {
            "id": kwargs["phrase_id"],
            "text": kwargs["text"],
            "question_prompt": kwargs["question_prompt"],
            "bpm": 55,
            "syllables": kwargs["syllables"],
            "syllable_onsets_ms": kwargs["onsets"],
            "reference_f0_hz": kwargs["f0s"],
            "reference_audio_path": kwargs["object_path"],
            "created_at": kwargs["created_at"],
        }

    monkeypatch.setattr(phrases_module, "upload_intoned_audio", _upload)
    monkeypatch.setattr(phrases_module, "_insert_phrase", _insert)
    response = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    assert response.status_code == 201, response.text
    phrase_id, wav_bytes = uploads[0]
    expected_path = f"{phrase_id}/ref_55bpm.wav"
    assert inserted_paths == [expected_path]
    assert response.json()["reference_audio_path"] == expected_path
    assert response.json()["reference_audio_path"] == inserted_paths[0]
    assert not response.json()["reference_audio_path"].startswith(("http://", "https://", "/tmp", "C:\\"))
    assert wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE"
    assert real_insert  # silence lint about retained original helper


def test_get_phrases_lists_stored_phrases(client) -> None:
    response = client.get("/api/v1/phrases")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_get_reference_audio_unknown_phrase_returns_404(client) -> None:
    response = client.get("/api/v1/phrases/11111111-1111-4111-8111-111111111111/reference-audio")
    assert response.status_code == 404
    assert _detail(response)["code"] == "PHRASE_NOT_FOUND"
    assert _detail(response)["message"] == "No therapy phrase exists for the supplied phrase_id."


def test_get_reference_audio_ready_phrase_streams_wav(client) -> None:
    created = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    assert created.status_code == 201
    phrase_id = created.json()["id"]
    response = client.get(f"/api/v1/phrases/{phrase_id}/reference-audio")
    assert response.status_code == 200
    assert str(response.headers.get("content-type", "")).startswith("audio/wav")
    assert len(response.content) > 0


_CALIB_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"


def _seed_calibration(monkeypatch) -> InMemoryCalibrationRepository:
    repo = InMemoryCalibrationRepository()
    repo.insert_calibration(
        {
            "id": _CALIB_ID,
            "patient_id": "11111111-1111-4111-8111-111111111111",
            "vowel": "aah",
            "f0_hz": 98.0,
            "low_hz": 98.0,
            "high_hz": 98.0 * 2 ** (3 / 12),
            "interval_semitones": 3.0,
            "voiced_ratio": 0.9,
            "stability_semitones": 0.1,
            "voiced_frame_count": 100,
            "recording_path": f"{_CALIB_ID}/vowel.wav",
            "extractor_version": "pyin-median-iqr-v1",
            "created_at": "2026-12-19T00:00:00Z",
        }
    )
    monkeypatch.setattr(phrases_module, "get_calibration_repository", lambda: repo)
    return repo


def test_post_phrase_with_calibration_uses_calibrated_targets(client, monkeypatch) -> None:
    _seed_calibration(monkeypatch)
    low, high = 98.0, 98.0 * 2 ** (3 / 12)
    response = client.post(
        "/api/v1/phrases", json={"text": "I want water", "calibration_id": _CALIB_ID}
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["calibration_id"] == _CALIB_ID
    assert body["target_low_hz"] == pytest.approx(low)
    assert body["target_high_hz"] == pytest.approx(high)
    assert body["reference_f0_hz"] == pytest.approx([low, high, high, low])
    assert body["syllable_onsets_ms"] == [0.0, 1090.9, 2181.8, 3272.7]


def test_post_phrase_unknown_calibration_returns_404(client, monkeypatch) -> None:
    monkeypatch.setattr(
        phrases_module, "get_calibration_repository", lambda: InMemoryCalibrationRepository()
    )
    response = client.post(
        "/api/v1/phrases",
        json={"text": "Sleepy", "calibration_id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"},
    )
    assert response.status_code == 404
    assert _detail(response)["code"] == "CALIBRATION_NOT_FOUND"


def test_post_phrase_malformed_calibration_id_returns_404(client) -> None:
    response = client.post(
        "/api/v1/phrases", json={"text": "Sleepy", "calibration_id": "not-a-uuid"}
    )
    assert response.status_code == 404
    assert _detail(response)["code"] == "CALIBRATION_NOT_FOUND"


def test_post_phrase_without_calibration_has_null_calibration_fields(client) -> None:
    response = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["calibration_id"] is None
    assert body["target_low_hz"] is None
    assert body["target_high_hz"] is None
    assert body["reference_f0_hz"] == [155.6, 130.8]


# ---------------------------------------------------------------------------
# SoulX engine (CI-safe: fake renderer / stubbed sidecar; no GPU/network)
# ---------------------------------------------------------------------------


def _soulx_fake_renderer() -> object:
    from backend.app.services.soulx_singer.renderer import FakeSoulXRenderer

    return FakeSoulXRenderer()


def test_post_phrase_soulx_fake_renderer_stores_and_uploads_identically(client, monkeypatch) -> None:
    monkeypatch.setattr(phrases_module, "get_intoned_renderer", _soulx_fake_renderer)

    response = client.post("/api/v1/phrases", json={"text": "I want water"})
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["synthesis_engine"] == "soulx"
    assert body["soulx_prompt_id"]
    assert len(body["syllables"]) == 4
    assert body["syllable_onsets_ms"] == [0.0, 1090.9, 2181.8, 3272.7]
    assert body["reference_f0_hz"] == [130.8, 155.6, 155.6, 130.8]
    assert str(body["reference_audio_path"]).endswith("/ref_55bpm.wav")

    # Same persistence path: one DB row + one real WAV upload.
    fake_client = phrases_module.get_supabase_client()
    assert len(fake_client.store) == 1
    row = fake_client.store[0]
    assert row["synthesis_engine"] == "soulx"
    assert row["soulx_prompt_id"]
    assert row["text"] == "I want water"
    assert len(fake_client.storage.uploads) == 1
    upload_path = body["reference_audio_path"]
    wav_bytes = fake_client.storage.uploads[upload_path]
    assert wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE"


def test_post_phrase_soulx_sidecar_down_returns_503_and_no_db_row(client, monkeypatch) -> None:
    from backend.app.services.soulx_singer.renderer import SoulXDependencyError

    class DownRenderer:
        def render(self, metadata, *, prompt_id, control, seed, cfg):
            raise SoulXDependencyError("SoulX sidecar unreachable or timed out")

    monkeypatch.setattr(phrases_module, "get_intoned_renderer", lambda: DownRenderer())

    response = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    assert response.status_code == 503
    assert _detail(response)["code"] == "SYNTHESIS_UNAVAILABLE"

    fake_client = phrases_module.get_supabase_client()
    assert fake_client.store == []
    assert fake_client.storage.uploads == {}


def test_post_phrase_soulx_render_error_returns_500_without_storage_or_db(client, monkeypatch) -> None:
    from backend.app.services.soulx_singer.renderer import SoulXRenderError

    class FailingRenderer:
        def render(self, metadata, *, prompt_id, control, seed, cfg):
            raise SoulXRenderError("SoulX returned silence, not rendered speech.")

    monkeypatch.setattr(phrases_module, "get_intoned_renderer", lambda: FailingRenderer())

    response = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    assert response.status_code == 500
    assert _detail(response)["code"] == "SYNTHESIS_FAILED"
    assert _detail(response)["message"] == "Intoned audio synthesis failed; no phrase was marked ready."

    fake_client = phrases_module.get_supabase_client()
    assert fake_client.store == []
    assert fake_client.storage.uploads == {}


def test_soulx_request_does_not_reuse_kokoro_cached_render(client, monkeypatch) -> None:
    monkeypatch.setattr(phrases_module, "get_intoned_renderer", _soulx_fake_renderer)

    # Seed an already-cached legacy render for the same normalized text.
    legacy_id = "44444444-4444-4444-8444-444444444444"
    fake_client = phrases_module.get_supabase_client()
    fake_client.store.append(
        {
            "id": legacy_id,
            "text": "Sleepy",
            "question_prompt": DEFAULT_QUESTION_PROMPT,
            "bpm": 55,
            "syllables": [
                {"text": "Slee", "stress": "high", "onset_ms": 0.0},
                {"text": "py", "stress": "low", "onset_ms": 1090.9},
            ],
            "syllable_onsets_ms": [0.0, 1090.9],
            "reference_f0_hz": [155.6, 130.8],
            "reference_audio_path": f"{legacy_id}/ref_55bpm.wav",
            "created_at": "2026-12-21T00:00:00Z",
            "calibration_id": None,
            "target_low_hz": None,
            "target_high_hz": None,
            "synthesis_engine": "kokoro",
            "soulx_prompt_id": None,
        }
    )

    response = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    assert response.status_code == 201, response.text
    body = response.json()

    # The legacy render must NOT be reused for a SoulX request: a fresh SoulX
    # row is created instead.
    assert body["id"] != legacy_id
    assert body["synthesis_engine"] == "soulx"
    assert len(fake_client.store) == 2
    assert fake_client.store[1]["synthesis_engine"] == "soulx"
