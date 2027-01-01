"""Tests for the authenticated profile read and update API."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.auth import get_current_user
from backend.app.main import app as production_app
from backend.app.models.dto import UserProfile
from backend.app.routers import profile as profile_router
from backend.app.services import auth_service

USER_ID = str(uuid4())
OTHER_USER_ID = str(uuid4())


class ProfileQuery:
    def __init__(self, client: "FakeProfileClient") -> None:
        self.client = client
        self.operation = "select"
        self.payload = None
        self.filters: list[tuple[str, object]] = []
        self.single_result = False

    def select(self, columns: str):
        self.client.selected_columns.append(columns)
        return self

    def update(self, payload):
        self.operation = "update"
        self.payload = payload
        self.client.payloads.append(payload)
        return self

    def eq(self, key, value):
        self.filters.append((key, value))
        return self

    def maybe_single(self):
        self.single_result = True
        return self

    def execute(self):
        if self.client.failure is not None:
            raise self.client.failure
        if self.operation == "update":
            for row in self.client.rows:
                if all(str(row.get(key)) == str(value) for key, value in self.filters):
                    row.update(self.payload)
                    row["updated_at"] = datetime.now(UTC).isoformat()
                    return SimpleNamespace(data=row if self.single_result else [row])
            return SimpleNamespace(data=None if self.single_result else [])
        return SimpleNamespace(data=[])


class FakeProfileClient:
    def __init__(self) -> None:
        timestamp = "2026-12-29T00:00:00+00:00"
        self.rows = [
            {
                "user_id": USER_ID,
                "role": "patient",
                "display_name": "Old Name",
                "created_at": timestamp,
                "updated_at": timestamp,
            },
            {
                "user_id": OTHER_USER_ID,
                "role": "patient",
                "display_name": "Other Person",
                "created_at": timestamp,
                "updated_at": timestamp,
            },
        ]
        self.payloads: list[dict] = []
        self.selected_columns: list[str] = []
        self.failure: Exception | None = None

    def from_(self, table: str):
        assert table == "user_profiles"
        return ProfileQuery(self)


@pytest.fixture
def profile_client(monkeypatch: pytest.MonkeyPatch):
    fake = FakeProfileClient()
    monkeypatch.setattr(auth_service, "get_supabase_client", lambda: fake)
    app = FastAPI(exception_handlers=production_app.exception_handlers)
    app.include_router(profile_router.router)
    current_user = [
        UserProfile(
            user_id=USER_ID,
            email="patient@example.test",
            role="patient",
            display_name="Old Name",
            created_at="2026-12-29T00:00:00+00:00",
            updated_at="2026-12-29T00:00:00+00:00",
        )
    ]
    app.dependency_overrides[get_current_user] = lambda: current_user[0]
    return TestClient(app), fake, current_user


def test_get_profile_returns_current_users_profile(profile_client):
    client, _fake, _current_user = profile_client

    response = client.get("/api/v1/profile")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["code"] == 200
    assert body["message"] == "Profile retrieved successfully."
    assert body["data"]["user_id"] == USER_ID
    assert body["data"]["email"] == "patient@example.test"
    assert body["data"]["role"] == "patient"
    assert body["data"]["display_name"] == "Old Name"
    assert "password" not in response.text.casefold()
    assert "token" not in response.text.casefold()


def test_patch_profile_normalizes_display_name_and_only_updates_caller_row(profile_client):
    client, fake, current_user = profile_client

    response = client.patch("/api/v1/profile", json={"display_name": "  Maya   Chen  "})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["message"] == "Profile updated successfully."
    assert body["data"]["user_id"] == USER_ID
    assert body["data"]["email"] == "patient@example.test"
    assert body["data"]["role"] == "patient"
    assert body["data"]["display_name"] == "Maya Chen"
    assert fake.payloads == [{"display_name": "Maya Chen"}]
    assert fake.rows[1]["display_name"] == "Other Person"
    assert fake.selected_columns and "display_name" in fake.selected_columns[-1]
    assert current_user[0].email == "patient@example.test"


def test_patch_profile_accepts_null_or_blank_to_clear_display_name(profile_client):
    client, fake, _current_user = profile_client

    cleared = client.patch("/api/v1/profile", json={"display_name": None})
    assert cleared.status_code == 200, cleared.text
    assert cleared.json()["data"]["display_name"] is None

    blank = client.patch("/api/v1/profile", json={"display_name": "   "})
    assert blank.status_code == 200, blank.text
    assert blank.json()["data"]["display_name"] is None
    assert fake.rows[0]["display_name"] is None


def test_patch_profile_rejects_immutable_or_unknown_fields_without_writing(profile_client):
    client, fake, _current_user = profile_client

    for payload in (
        {"display_name": "Name", "role": "clinician"},
        {"display_name": "Name", "email": "attacker@example.test"},
        {"display_name": "Name", "user_id": OTHER_USER_ID},
        {"display_name": "Name", "unexpected": True},
        {},
    ):
        response = client.patch("/api/v1/profile", json=payload)
        assert response.status_code == 422, (payload, response.text)
        assert response.json()["message"].startswith("VALIDATION_ERROR:")
    assert fake.payloads == []
    assert fake.rows[0]["role"] == "patient"
    assert fake.rows[0]["display_name"] == "Old Name"


def test_patch_profile_rejects_invalid_display_names(profile_client):
    client, fake, _current_user = profile_client

    for value in ("a" * 81, "Bad\x00Name", "Line\u200bBreak"):
        response = client.patch("/api/v1/profile", json={"display_name": value})
        assert response.status_code == 422, response.text
        assert response.json()["message"].startswith("VALIDATION_ERROR:")
    assert fake.payloads == []


def test_patch_profile_maps_storage_failure_and_missing_profile_to_503(profile_client):
    client, fake, current_user = profile_client

    fake.failure = RuntimeError("database offline")
    unavailable = client.patch("/api/v1/profile", json={"display_name": "Maya Chen"})
    assert unavailable.status_code == 503
    assert unavailable.json() == {
        "code": 503,
        "message": "PROFILE_UNAVAILABLE: Profile service is unavailable.",
        "data": None,
    }
    assert "database offline" not in unavailable.text

    fake.failure = None
    current_user[0] = UserProfile(
        user_id=str(uuid4()),
        email="missing@example.test",
        role="patient",
    )
    missing = client.patch("/api/v1/profile", json={"display_name": "Maya Chen"})
    assert missing.status_code == 503
    assert missing.json()["message"].startswith("PROFILE_UNAVAILABLE:")
