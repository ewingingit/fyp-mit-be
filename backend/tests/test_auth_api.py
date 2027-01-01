from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.core.config import config
from backend.app import auth as bearer_auth
from backend.app.main import app as production_app
from backend.app.routers import auth as auth_router
from backend.app.services import auth_service

USER_ID = str(uuid4())
ACCESS_TOKEN = "access-secret-test-value"
REFRESH_TOKEN = "refresh-secret-test-value"


def _profile(user_id: str = USER_ID, role: str = "patient"):
    return {
        "user_id": user_id,
        "role": role,
        "display_name": "Dr. Ada",
        "created_at": "2026-12-29T00:00:00+00:00",
        "updated_at": "2026-12-29T00:00:00+00:00",
    }


@pytest.fixture
def client() -> TestClient:
    isolated_app = FastAPI(exception_handlers=production_app.exception_handlers)
    isolated_app.include_router(auth_router.router)
    isolated_app.dependency_overrides[bearer_auth.get_current_user] = lambda: auth_service._profile_from_row(
        _profile(role="clinician"), email="clinician@example.test"
    )
    return TestClient(isolated_app)


def test_signup_validates_role_password_and_email_without_revealing_address(client, monkeypatch):
    seen: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        auth_router,
        "auth_signup",
        lambda email, password, role: seen.append((email, password, role)),
    )

    invalid_role = client.post(
        "/api/v1/auth/signup",
        json={"email": "person@example.test", "password": "a-long-enough-password", "role": "admin"},
    )
    short_password = client.post(
        "/api/v1/auth/signup",
        json={"email": "person@example.test", "password": "short", "role": "patient"},
    )
    invalid_email = client.post(
        "/api/v1/auth/signup",
        json={"email": "not-an-email", "password": "a-long-enough-password", "role": "patient"},
    )
    assert invalid_role.status_code == short_password.status_code == invalid_email.status_code == 422
    assert seen == []

    accepted = client.post(
        "/api/v1/auth/signup",
        json={"email": "Person@Example.test", "password": "a-long-enough-password", "role": "clinician"},
    )
    assert accepted.status_code == 202
    assert accepted.json()["data"] == {"accepted": True}
    assert "person@example.test" not in accepted.text.casefold()
    assert seen == [("person@example.test", "a-long-enough-password", "clinician")]


def test_login_refresh_me_and_logout_use_profile_role_from_server(client, monkeypatch):
    session = auth_service.AuthSession(
        access_token=ACCESS_TOKEN,
        refresh_token=REFRESH_TOKEN,
        token_type="bearer",
        expires_in=3600,
        expires_at=1_798_600_000,
        profile=auth_service._profile_from_row(_profile(role="clinician"), email="clinician@example.test"),
    )
    monkeypatch.setattr(auth_router, "auth_login", lambda email, password: session)
    monkeypatch.setattr(auth_router, "auth_refresh", lambda token: session)
    monkeypatch.setattr(auth_router, "auth_logout", lambda token: None)

    login = client.post("/api/v1/auth/login", json={"email": "clinician@example.test", "password": "secret"})
    assert login.status_code == 200
    assert login.json()["data"]["access_token"] == ACCESS_TOKEN
    assert login.json()["data"]["refresh_token"] == REFRESH_TOKEN
    assert login.json()["data"]["profile"]["role"] == "clinician"
    assert login.json()["data"]["profile"]["display_name"] == "Dr. Ada"

    refreshed = client.post("/api/v1/auth/refresh", json={"refresh_token": REFRESH_TOKEN})
    assert refreshed.status_code == 200
    assert refreshed.json()["data"]["expires_in"] == 3600

    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {ACCESS_TOKEN}"})
    assert me.status_code == 200, me.text
    assert me.json()["data"]["role"] == "clinician"
    assert me.json()["data"]["display_name"] == "Dr. Ada"

    logout = client.post("/api/v1/auth/logout", headers={"Authorization": f"Bearer {ACCESS_TOKEN}"})
    assert logout.status_code == 200
    assert ACCESS_TOKEN not in logout.text
    assert REFRESH_TOKEN not in logout.text


def test_bearer_validation_rejects_invalid_token_and_does_not_leak_it(client, monkeypatch):
    def reject(token):
        raise auth_service.InvalidCredentials("A valid bearer token is required.")

    client.app.dependency_overrides.pop(bearer_auth.get_current_user, None)
    monkeypatch.setattr(bearer_auth, "authenticate", reject)
    response = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {ACCESS_TOKEN}"})
    assert response.status_code == 401
    assert ACCESS_TOKEN not in response.text
    assert response.json()["data"] is None


def test_auth_service_verifies_token_with_supabase_and_loads_role(monkeypatch):
    class ProfileQuery:
        def select(self, columns):
            assert "role" in columns
            assert "display_name" in columns
            return self

        def eq(self, column, value):
            assert (column, value) == ("user_id", USER_ID)
            return self

        def maybe_single(self):
            return self

        def execute(self):
            return SimpleNamespace(data=_profile(role="clinician"))

    class ServiceClient:
        def from_(self, table):
            assert table == "user_profiles"
            return ProfileQuery()

    class AuthClient:
        def get_user(self, token):
            assert token == ACCESS_TOKEN
            return SimpleNamespace(user=SimpleNamespace(id=USER_ID, email="doctor@example.test"))

    monkeypatch.setattr(config, "supabase_url", "https://unit.test")
    monkeypatch.setattr(config, "supabase_anon_key", "public-key")
    monkeypatch.setattr(auth_service, "create_client", lambda url, key: SimpleNamespace(auth=AuthClient()))
    monkeypatch.setattr(auth_service, "get_supabase_client", lambda: ServiceClient())

    profile = auth_service.authenticate(ACCESS_TOKEN)
    assert profile.user_id == USER_ID
    assert profile.email == "doctor@example.test"
    assert profile.role == "clinician"
    assert profile.display_name == "Dr. Ada"


def test_signup_profile_failure_deletes_auth_user(monkeypatch):
    user = SimpleNamespace(id=USER_ID, email="patient@example.test", identities=[object()])
    auth_client = SimpleNamespace(auth=SimpleNamespace(sign_up=lambda credentials: SimpleNamespace(user=user)))
    calls: list[str] = []

    monkeypatch.setattr(auth_service, "_new_auth_client", lambda: auth_client)
    monkeypatch.setattr(
        auth_service,
        "_insert_profile",
        lambda payload, email: (_ for _ in ()).throw(auth_service.AuthUnavailable("failed")),
    )
    monkeypatch.setattr(auth_service, "_delete_auth_user", calls.append)

    with pytest.raises(auth_service.AuthUnavailable):
        auth_service.signup("patient@example.test", "a-long-enough-password", "patient")
    assert calls == [USER_ID]


def test_login_unconfirmed_email_returns_specific_error(client, monkeypatch):
    def unconfirmed(email, password):
        raise auth_service.EmailNotConfirmed("Confirm your email address before signing in.")

    monkeypatch.setattr(auth_router, "auth_login", unconfirmed)

    response = client.post(
        "/api/v1/auth/login",
        json={"email": "person@example.test", "password": "a-long-enough-password"},
    )
    assert response.status_code == 403
    assert response.json() == {
        "code": 403,
        "message": "EMAIL_NOT_CONFIRMED: Confirm your email address before signing in.",
        "data": None,
    }


def test_login_service_distinguishes_unconfirmed_email_from_bad_password(monkeypatch):
    class SupabaseAuthError(Exception):
        status = 400

    unconfirmed = SupabaseAuthError("Email not confirmed")
    unconfirmed.code = "email_not_confirmed"
    unconfirmed.message = "Email not confirmed"

    bad_password = SupabaseAuthError("Invalid login credentials")
    bad_password.code = "invalid_credentials"
    bad_password.message = "Invalid login credentials"

    def auth_client_for(error):
        auth = SimpleNamespace(
            sign_in_with_password=lambda credentials: (_ for _ in ()).throw(error)
        )
        return SimpleNamespace(auth=auth)

    monkeypatch.setattr(auth_service, "_new_auth_client", lambda: auth_client_for(unconfirmed))
    with pytest.raises(auth_service.EmailNotConfirmed):
        auth_service.login("person@example.test", "a-long-enough-password")

    monkeypatch.setattr(auth_service, "_new_auth_client", lambda: auth_client_for(bad_password))
    with pytest.raises(auth_service.InvalidCredentials):
        auth_service.login("person@example.test", "a-long-enough-password")


def test_demo_seed_refuses_production_before_auth_operations(monkeypatch):
    monkeypatch.setattr(config, "app_environment", "production")
    monkeypatch.setattr(auth_service, "get_supabase_client", lambda: pytest.fail("must not connect"))
    with pytest.raises(auth_service.AuthConfigurationError):
        auth_service.seed_demo_user("patient.demo@example.test", "a-long-enough-password", "patient")
