"""Tests for application-level auth policy and operational routes."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app


def test_session_creation_cors_preflight_allows_expo_web_origin() -> None:
    client = TestClient(app)

    response = client.options(
        "/api/v1/sessions",
        headers={
            "Origin": "http://localhost:8081",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200, response.text
    assert response.headers["access-control-allow-origin"] == "http://localhost:8081"
    assert "POST" in response.headers["access-control-allow-methods"].split(", ")
    assert "Content-Type" in response.headers["access-control-allow-headers"].split(
        ", "
    )


def test_profile_patch_preflight_allows_expo_web_origin() -> None:
    client = TestClient(app)

    response = client.options(
        "/api/v1/profile",
        headers={
            "Origin": "http://localhost:8081",
            "Access-Control-Request-Method": "PATCH",
            "Access-Control-Request-Headers": "content-type, authorization",
        },
    )

    assert response.status_code == 200, response.text
    assert response.headers["access-control-allow-origin"] == "http://localhost:8081"
    assert "PATCH" in response.headers["access-control-allow-methods"].split(", ")
    allowed_headers = response.headers["access-control-allow-headers"].casefold()
    assert "content-type" in allowed_headers
    assert "authorization" in allowed_headers


def test_health_liveness_route() -> None:
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "code": 200,
        "message": "Service is healthy.",
        "data": {"status": "ok"},
    }


def test_persistent_patient_data_routes_require_authentication() -> None:
    client = TestClient(app)
    requests = (
        ("post", "/api/v1/phrases", {"json": {"text": "I want water"}}),
        ("post", "/api/v1/phrases/preview", {"json": {"text": "I want water", "calibration_id": "anything"}}),
        ("post", "/api/v1/calibrations", {}),
        ("get", "/api/v1/calibrations", {}),
        ("get", "/api/v1/calibrations/00000000-0000-4000-8000-000000000000", {}),
        ("post", "/api/v1/sessions", {"json": {"phrase_id": "not-checked"}}),
        ("get", "/api/v1/sessions/abc", {}),
        ("post", "/api/v1/sessions/abc/attempts", {}),
        ("get", "/api/v1/attempts/abc", {}),
        ("post", "/api/v1/attempts/abc/override", {}),
        ("post", "/api/v1/clinician-patient-requests", {"json": {"patient_id": "anything"}}),
        ("get", "/api/v1/clinician-patient-requests", {}),
        ("get", "/api/v1/patients", {}),
        ("get", "/api/v1/profile", {}),
        ("patch", "/api/v1/profile", {"json": {"display_name": "New Name"}}),
    )
    for method, path, kwargs in requests:
        response = getattr(client, method)(path, **kwargs)
        assert response.status_code == 401, (method, path, response.text)
        assert response.json()["code"] == 401
        assert response.json()["message"].startswith("UNAUTHORIZED:")
        assert response.json()["data"] is None


def test_auth_routes_are_registered_and_enveloped() -> None:
    client = TestClient(app)
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": "invalid", "password": "long-enough-password", "role": "patient"},
    )
    assert response.status_code == 422
    assert response.json()["message"].startswith("VALIDATION_ERROR:")

    response = client.get("/api/v1/auth/me")
    assert response.status_code == 401
    assert response.json()["message"].startswith("UNAUTHORIZED:")

    response = client.get("/api/v1/profile")
    assert response.status_code == 401
    assert response.json()["message"].startswith("UNAUTHORIZED:")


def test_public_phrase_routes_never_expose_calibration_specific_rows(monkeypatch) -> None:
    from backend.app.routers import phrases as phrases_module
    from backend.app.auth import get_optional_current_user
    from backend.app.models.dto import UserProfile
    from backend.tests.conftest import FakeSupabaseClient

    fake = FakeSupabaseClient()
    fake.store.extend(
        [
            {
                "id": "shared",
                "text": "Shared phrase",
                "question_prompt": "Prompt",
                "bpm": 55,
                "syllables": [],
                "syllable_onsets_ms": [],
                "reference_f0_hz": [],
                "reference_audio_path": "shared/ref.wav",
                "created_at": "2026-01-01T00:00:00Z",
            },
            {
                "id": "private-calibrated",
                "text": "Calibrated phrase",
                "question_prompt": "Prompt",
                "bpm": 55,
                "syllables": [],
                "syllable_onsets_ms": [],
                "reference_f0_hz": [],
                "reference_audio_path": "private/ref.wav",
                "calibration_id": "calibration-id",
                "target_low_hz": 90.0,
                "target_high_hz": 107.0,
                "created_at": "2026-01-02T00:00:00Z",
            },
        ]
    )
    fake.storage.uploads["private/ref.wav"] = b"private audio"
    monkeypatch.setattr(phrases_module, "get_supabase_client", lambda: fake)
    client = TestClient(app)

    listed = client.get("/api/v1/phrases")
    assert listed.status_code == 200
    assert [phrase["id"] for phrase in listed.json()] == ["shared"]

    audio = client.get("/api/v1/phrases/private-calibrated/reference-audio")
    assert audio.status_code == 404
    assert b"private audio" not in audio.content


def test_patient_owned_phrase_is_visible_only_to_its_owner(monkeypatch) -> None:
    from backend.app.routers import phrases as phrases_module
    from backend.app.auth import get_optional_current_user
    from backend.app.models.dto import UserProfile
    from backend.tests.conftest import FakeSupabaseClient

    owner_id = "11111111-1111-4111-8111-111111111111"
    other_id = "33333333-3333-4333-8333-333333333333"
    fake = FakeSupabaseClient()
    fake.store.append({
        "id": "owned-phrase",
        "text": "My private phrase",
        "question_prompt": "Prompt",
        "bpm": 55,
        "syllables": [],
        "syllable_onsets_ms": [],
        "reference_f0_hz": [],
        "reference_audio_path": "owner/ref.wav",
        "patient_id": owner_id,
        "created_at": "2026-01-01T00:00:00Z",
    })
    fake.storage.uploads["owner/ref.wav"] = b"owner audio"
    monkeypatch.setattr(phrases_module, "get_supabase_client", lambda: fake)
    client = TestClient(app)
    client.app.dependency_overrides[get_optional_current_user] = lambda: UserProfile(
        user_id=other_id,
        email="other@example.test",
        role="patient",
    )

    listed = client.get("/api/v1/phrases")
    audio = client.get("/api/v1/phrases/owned-phrase/reference-audio")
    assert listed.status_code == 200 and listed.json() == []
    assert audio.status_code == 404

    client.app.dependency_overrides[get_optional_current_user] = lambda: UserProfile(
        user_id=owner_id,
        email="owner@example.test",
        role="patient",
    )
    owner_audio = client.get("/api/v1/phrases/owned-phrase/reference-audio")
    assert owner_audio.status_code == 200
    assert owner_audio.content == b"owner audio"
