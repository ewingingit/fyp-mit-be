"""Tests for transient phrase audio preview (POST /api/v1/phrases/preview)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import backend.app.routers.phrases as phrases_module
from backend.app.main import app as main_app
from backend.app.services.vocal_calibration.repository import (
    CalibrationRepositoryUnavailable,
    InMemoryCalibrationRepository,
)

_CALIB_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"


def _detail(response) -> dict:
    return response.json()["detail"]


@pytest.fixture(autouse=True)
def _clear_preview_cache() -> None:
    phrases_module._preview_cache.clear()
    yield
    phrases_module._preview_cache.clear()


def _seed_calibration(monkeypatch: pytest.MonkeyPatch) -> InMemoryCalibrationRepository:
    repo = InMemoryCalibrationRepository()
    repo.insert_calibration(
        {
            "id": _CALIB_ID,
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


def test_preview_returns_audio_headers_and_bytes(client) -> None:
    response = client.post("/api/v1/phrases/preview", json={"text": "I want water"})
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("audio/wav")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-bpm"] == "55"
    assert response.headers["x-syllable-count"] == "4"
    assert response.headers["x-preview-cache"] == "miss"
    preview_id = response.headers["x-preview-id"]
    assert len(preview_id) == 64
    int(preview_id, 16)  # valid SHA-256 hex
    assert len(response.content) > 0
    assert response.content[:4] == b"RIFF"
    assert response.content[8:12] == b"WAVE"


def test_preview_performs_no_phrase_persistence_or_cleanup(client, monkeypatch) -> None:
    calls: list[str] = []

    def _record(name: str):
        def _inner(*args: object, **kwargs: object) -> object:
            calls.append(name)
            raise AssertionError(f"{name} must not be called during preview")

        return _inner

    monkeypatch.setattr(phrases_module, "upload_intoned_audio", _record("upload"))
    monkeypatch.setattr(phrases_module, "_insert_phrase", _record("insert"))
    monkeypatch.setattr(phrases_module, "_remove_storage_object", _record("remove_storage"))
    monkeypatch.setattr(phrases_module, "_remove_phrase_record", _record("remove_record"))

    response = client.post(
        "/api/v1/phrases/preview", json={"text": "  I   want water ", "bpm": 55}
    )
    assert response.status_code == 200, response.text
    assert calls == []

    fake_client = phrases_module.get_supabase_client()
    assert fake_client.store == []
    assert fake_client.storage.uploads == {}
    assert fake_client.storage.removed == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("   ", "Phrase text must be a non-empty string."),
        ("x" * 201, "Phrase text exceeds 200 characters."),
        ("12345 !!!", "Phrase text must contain at least one syllable."),
        (
            " ".join(["Sleepy"] * 18),
            "Phrase has 36 syllables; prototype maximum is 32.",
        ),
        ("bad\x00text", "Phrase text contains an invalid NUL character."),
    ],
)
def test_preview_invalid_text_returns_422_invalid_phrase(client, text, message) -> None:
    response = client.post("/api/v1/phrases/preview", json={"text": text})
    assert response.status_code == 422, response.text
    assert _detail(response)["code"] == "INVALID_PHRASE"
    assert _detail(response)["message"] == message


def test_preview_bpm_bounds_and_default(client) -> None:
    below = client.post("/api/v1/phrases/preview", json={"text": "Sleepy", "bpm": 24})
    above = client.post("/api/v1/phrases/preview", json={"text": "Sleepy", "bpm": 71})
    assert below.status_code == 422
    assert above.status_code == 422

    for bpm in (25, 70):
        response = client.post(
            "/api/v1/phrases/preview", json={"text": "Sleepy", "bpm": bpm}
        )
        assert response.status_code == 200, response.text
        assert response.headers["x-bpm"] == str(bpm)

    omitted = client.post("/api/v1/phrases/preview", json={"text": "Sleepy"})
    assert omitted.status_code == 200, omitted.text
    assert omitted.headers["x-bpm"] == "55"


def test_preview_with_calibration_resolves_same_pitch_targets(client, monkeypatch) -> None:
    _seed_calibration(monkeypatch)
    captured: dict[str, object] = {}
    original = phrases_module.IntonedSynthesisService.synthesize

    def _spy(self: object, text: str, phrase_id: str, **kwargs: object):
        captured.update(kwargs)
        return original(self, text, phrase_id, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(phrases_module.IntonedSynthesisService, "synthesize", _spy)

    response = client.post(
        "/api/v1/phrases/preview",
        json={"text": "I want water", "calibration_id": _CALIB_ID, "bpm": 55},
    )
    assert response.status_code == 200, response.text
    targets = captured["pitch_targets"]
    assert targets.low_hz == pytest.approx(98.0)  # type: ignore[union-attr]
    assert targets.high_hz == pytest.approx(98.0 * 2 ** (3 / 12))  # type: ignore[union-attr]
    assert captured["calibration_id"] == _CALIB_ID

    uncalibrated = client.post(
        "/api/v1/phrases/preview", json={"text": "I want water", "bpm": 55}
    )
    assert uncalibrated.status_code == 200
    assert uncalibrated.headers["x-preview-id"] != response.headers["x-preview-id"]


def test_preview_malformed_and_unknown_calibration_match_create_errors(
    client, monkeypatch
) -> None:
    malformed_preview = client.post(
        "/api/v1/phrases/preview", json={"text": "Sleepy", "calibration_id": "not-a-uuid"}
    )
    malformed_create = client.post(
        "/api/v1/phrases", json={"text": "Sleepy", "calibration_id": "not-a-uuid"}
    )
    assert malformed_preview.status_code == malformed_create.status_code == 404
    assert _detail(malformed_preview)["code"] == _detail(malformed_create)["code"] == "CALIBRATION_NOT_FOUND"
    assert _detail(malformed_preview)["message"] == _detail(malformed_create)["message"]

    monkeypatch.setattr(
        phrases_module, "get_calibration_repository", lambda: InMemoryCalibrationRepository()
    )
    unknown_preview = client.post(
        "/api/v1/phrases/preview",
        json={"text": "Sleepy", "calibration_id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"},
    )
    unknown_create = client.post(
        "/api/v1/phrases",
        json={"text": "Sleepy", "calibration_id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"},
    )
    assert unknown_preview.status_code == unknown_create.status_code == 404
    assert _detail(unknown_preview)["code"] == _detail(unknown_create)["code"] == "CALIBRATION_NOT_FOUND"
    assert _detail(unknown_preview)["message"] == _detail(unknown_create)["message"]


def test_preview_calibration_store_unavailable_returns_503(client, monkeypatch) -> None:
    class _UnavailableRepo:
        def get_calibration(self, calibration_id: str):
            raise CalibrationRepositoryUnavailable("down")

    monkeypatch.setattr(phrases_module, "get_calibration_repository", lambda: _UnavailableRepo())
    response = client.post(
        "/api/v1/phrases/preview",
        json={"text": "Sleepy", "calibration_id": _CALIB_ID},
    )
    assert response.status_code == 503
    assert _detail(response)["code"] == "SUPABASE_UNAVAILABLE"
    assert _detail(response)["message"] == "Supabase persistence is unavailable."


def test_preview_synthesis_failures_match_phrase_creation(client, monkeypatch) -> None:
    monkeypatch.setattr(
        phrases_module.IntonedSynthesisService,
        "synthesize",
        lambda self, text, phrase_id, **kwargs: (_ for _ in ()).throw(
            phrases_module.SynthesisDependencyError("SoulX sidecar unavailable")
        ),
    )
    unavailable = client.post("/api/v1/phrases/preview", json={"text": "Sleepy"})
    assert unavailable.status_code == 503
    assert _detail(unavailable)["code"] == "SYNTHESIS_UNAVAILABLE"
    assert (
        _detail(unavailable)["message"]
        == "Local TTS, Praat, alignment, or another synthesis dependency is unavailable."
    )

    monkeypatch.setattr(
        phrases_module.IntonedSynthesisService,
        "synthesize",
        lambda self, text, phrase_id, **kwargs: (_ for _ in ()).throw(
            phrases_module.SynthesisError("render failed")
        ),
    )
    failed = client.post("/api/v1/phrases/preview", json={"text": "Sleepy"})
    assert failed.status_code == 500
    assert _detail(failed)["code"] == "SYNTHESIS_FAILED"
    assert (
        _detail(failed)["message"]
        == "Intoned audio synthesis failed; no phrase was marked ready."
    )


def test_preview_id_is_stable_and_cache_hits_single_synthesis(client, monkeypatch) -> None:
    calls: list[tuple[str, float | None]] = []
    original = phrases_module.IntonedSynthesisService.synthesize

    def _spy(self: object, text: str, phrase_id: str, **kwargs: object):
        calls.append((text, kwargs.get("bpm")))
        return original(self, text, phrase_id, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(phrases_module.IntonedSynthesisService, "synthesize", _spy)

    first = client.post("/api/v1/phrases/preview", json={"text": "  I   want water "})
    second = client.post(
        "/api/v1/phrases/preview", json={"text": "I want water", "bpm": 55}
    )
    assert first.status_code == second.status_code == 200
    assert first.headers["x-preview-id"] == second.headers["x-preview-id"]
    assert first.headers["x-preview-cache"] == "miss"
    assert second.headers["x-preview-cache"] == "hit"
    assert len(calls) == 1
    assert first.content == second.content

    different_bpm = client.post(
        "/api/v1/phrases/preview", json={"text": "I want water", "bpm": 60}
    )
    assert different_bpm.status_code == 200
    assert different_bpm.headers["x-preview-cache"] == "miss"
    assert different_bpm.headers["x-preview-id"] != first.headers["x-preview-id"]
    assert len(calls) == 2

    different_text = client.post(
        "/api/v1/phrases/preview", json={"text": "I want food", "bpm": 55}
    )
    assert different_text.status_code == 200
    assert different_text.headers["x-preview-id"] != first.headers["x-preview-id"]
    assert len(calls) == 3


def test_preview_error_uses_standard_envelope_on_app() -> None:
    client = TestClient(main_app)
    response = client.post("/api/v1/phrases/preview", json={"text": "   "})
    assert response.status_code == 422
    assert response.json() == {
        "code": 422,
        "message": "INVALID_PHRASE: Phrase text must be a non-empty string.",
        "data": None,
    }


def test_preview_cache_evicts_expired_and_bounded_entries() -> None:
    cache = phrases_module._PreviewCache()
    now = [1000.0]
    original_monotonic = phrases_module.time.monotonic
    phrases_module.time.monotonic = lambda: now[0]
    try:
        cache.put("a", b"x" * 10, 1)
        assert cache.get("a") is not None
        assert len(cache) == 1

        # Idle TTL expiry.
        now[0] += phrases_module._PREVIEW_CACHE_TTL_SECONDS + 1.0
        assert cache.get("a") is None
        assert len(cache) == 0

        # Entry-count bound (oldest evicted first).
        for index in range(phrases_module._PREVIEW_CACHE_MAX_ENTRIES + 2):
            cache.put(f"k{index}", b"x" * 10, 1)
        assert len(cache) == phrases_module._PREVIEW_CACHE_MAX_ENTRIES
        assert cache.get("k0") is None
        assert cache.get("k1") is None
        assert cache.get("k2") is not None
    finally:
        phrases_module.time.monotonic = original_monotonic


def test_create_phrase_bpm_min_loosened_to_25_additively(client) -> None:
    accepted = client.post("/api/v1/phrases", json={"text": "Sleepy", "bpm": 25})
    assert accepted.status_code == 201, accepted.text
    assert accepted.json()["bpm"] == 25
    rejected = client.post("/api/v1/phrases", json={"text": "Sleepy", "bpm": 24})
    assert rejected.status_code == 422
