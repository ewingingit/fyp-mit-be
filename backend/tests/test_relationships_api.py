"""Tests for patient-controlled clinician access requests."""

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
from backend.app.routers.relationships import router
from backend.app.services import patient_access, relationship_service

CLINICIAN_ID = "22222222-2222-4222-8222-222222222222"
PATIENT_ID = "11111111-1111-4111-8111-111111111111"
OTHER_PATIENT_ID = "33333333-3333-4333-8333-333333333333"


class RelationshipQuery:
    def __init__(self, client: "FakeRelationshipClient", table: str) -> None:
        self.client = client
        self.table = table
        self.operation = "select"
        self.payload = None
        self.filters: list[tuple[str, str, object]] = []
        self.single_result = False

    def select(self, *_args, **_kwargs):
        return self

    def insert(self, payload):
        self.operation, self.payload = "insert", payload
        return self

    def update(self, payload):
        self.operation, self.payload = "update", payload
        return self

    def eq(self, key, value):
        self.filters.append(("eq", key, value))
        return self

    def in_(self, key, values):
        self.filters.append(("in", key, values))
        return self

    def limit(self, _count):
        return self

    def single(self):
        self.single_result = True
        return self

    def maybe_single(self):
        self.single_result = True
        return self

    def execute(self):
        if self.table == "user_profiles":
            rows = [
                {"user_id": user_id, **profile}
                for user_id, profile in self.client.profiles.items()
            ]
        else:
            rows = self.client.requests
        rows = [row for row in rows if self._matches(row)]

        if self.operation == "insert":
            row = {
                "id": str(uuid4()),
                **self.payload,
                "created_at": datetime.now(UTC).isoformat(),
                "updated_at": datetime.now(UTC).isoformat(),
                "responded_at": None,
            }
            if row["clinician_id"] == row["patient_id"]:
                raise RuntimeError("role check constraint")
            if any(
                existing["clinician_id"] == row["clinician_id"]
                and existing["patient_id"] == row["patient_id"]
                and existing["status"] in ("pending", "approved")
                for existing in self.client.requests
            ):
                exc = RuntimeError("duplicate key violates unique constraint")
                exc.code = "23505"
                raise exc
            self.client.requests.append(row)
            return SimpleNamespace(data=row)

        if self.operation == "update":
            for row in rows:
                row.update(self.payload)
                row["updated_at"] = datetime.now(UTC).isoformat()
            return SimpleNamespace(data=rows[0] if self.single_result and rows else rows)

        if self.single_result:
            return SimpleNamespace(data=rows[0] if rows else None)
        return SimpleNamespace(data=rows)

    def _matches(self, row):
        for operation, key, value in self.filters:
            if operation == "eq" and str(row.get(key)) != str(value):
                return False
            if operation == "in" and row.get(key) not in value:
                return False
        return True


class FakeRelationshipClient:
    def __init__(self):
        self.profiles = {
            CLINICIAN_ID: {
                "role": "clinician",
                "display_name": "Dr. Ada",
                "created_at": "now",
                "updated_at": "now",
            },
            PATIENT_ID: {
                "role": "patient",
                "display_name": "Maya Chen",
                "created_at": "now",
                "updated_at": "now",
            },
            OTHER_PATIENT_ID: {
                "role": "patient",
                "display_name": None,
                "created_at": "now",
                "updated_at": "now",
            },
        }
        self.requests: list[dict] = []

    def from_(self, table):
        return RelationshipQuery(self, table)


@pytest.fixture
def access_client(monkeypatch: pytest.MonkeyPatch):
    fake = FakeRelationshipClient()
    monkeypatch.setattr(relationship_service, "get_supabase_client", lambda: fake)
    monkeypatch.setattr(patient_access, "get_supabase_client", lambda: fake)
    app = FastAPI(exception_handlers=production_app.exception_handlers)
    app.include_router(router)
    current_user = [UserProfile(user_id=CLINICIAN_ID, email="clinician@example.test", role="clinician")]
    app.dependency_overrides[get_current_user] = lambda: current_user[0]
    return TestClient(app), fake, current_user


def test_pending_approval_grants_only_target_patient_and_revocation_removes_access(access_client):
    client, fake, current_user = access_client
    created = client.post("/api/v1/clinician-patient-requests", json={"patient_id": PATIENT_ID})
    assert created.status_code == 201
    request_id = created.json()["data"]["id"]
    assert not patient_access.has_approved_relationship(CLINICIAN_ID, PATIENT_ID)

    clinician_list = client.get("/api/v1/clinician-patient-requests")
    assert len(clinician_list.json()["data"]) == 1
    assert clinician_list.json()["data"][0]["patient_display_name"] == "Maya Chen"
    assert clinician_list.json()["data"][0]["clinician_display_name"] == "Dr. Ada"
    current_user[0] = UserProfile(user_id=PATIENT_ID, email="patient@example.test", role="patient")
    patient_list = client.get("/api/v1/clinician-patient-requests")
    assert patient_list.json()["data"][0]["clinician_id"] == CLINICIAN_ID
    assert patient_list.json()["data"][0]["clinician_display_name"] == "Dr. Ada"
    approved = client.post(f"/api/v1/clinician-patient-requests/{request_id}/approve")
    assert approved.status_code == 200
    assert patient_access.has_approved_relationship(CLINICIAN_ID, PATIENT_ID)
    assert not patient_access.has_approved_relationship(CLINICIAN_ID, OTHER_PATIENT_ID)

    current_user[0] = UserProfile(user_id=CLINICIAN_ID, email="clinician@example.test", role="clinician")
    assigned = client.get("/api/v1/patients")
    assert assigned.status_code == 200
    assert [profile["user_id"] for profile in assigned.json()["data"]] == [PATIENT_ID]
    assert assigned.json()["data"][0]["display_name"] == "Maya Chen"
    assert "email" not in assigned.json()["data"][0]

    current_user[0] = UserProfile(user_id=PATIENT_ID, email="patient@example.test", role="patient")
    revoked = client.delete(f"/api/v1/clinician-patient-relationships/{CLINICIAN_ID}")
    assert revoked.status_code == 200
    assert not patient_access.has_approved_relationship(CLINICIAN_ID, PATIENT_ID)
    assert fake.requests[0]["status"] == "revoked"


def test_reject_and_duplicate_request_do_not_grant_access(access_client):
    client, _fake, current_user = access_client
    created = client.post("/api/v1/clinician-patient-requests", json={"patient_id": PATIENT_ID})
    request_id = created.json()["data"]["id"]
    duplicate = client.post("/api/v1/clinician-patient-requests", json={"patient_id": PATIENT_ID})
    assert duplicate.status_code == 409

    current_user[0] = UserProfile(user_id=OTHER_PATIENT_ID, email="other@example.test", role="patient")
    unrelated_response = client.post(f"/api/v1/clinician-patient-requests/{request_id}/approve")
    assert unrelated_response.status_code == 404
    assert not patient_access.has_approved_relationship(CLINICIAN_ID, PATIENT_ID)

    current_user[0] = UserProfile(user_id=PATIENT_ID, email="patient@example.test", role="patient")
    rejected = client.post(f"/api/v1/clinician-patient-requests/{request_id}/reject")
    assert rejected.status_code == 200
    assert rejected.json()["data"]["status"] == "rejected"
    assert not patient_access.has_approved_relationship(CLINICIAN_ID, PATIENT_ID)


def test_non_clinician_cannot_request_and_invalid_patient_id_is_not_enumerated(access_client):
    client, _fake, current_user = access_client
    current_user[0] = UserProfile(user_id=PATIENT_ID, email="patient@example.test", role="patient")
    forbidden = client.post("/api/v1/clinician-patient-requests", json={"patient_id": OTHER_PATIENT_ID})
    assert forbidden.status_code == 403

    current_user[0] = UserProfile(user_id=CLINICIAN_ID, email="clinician@example.test", role="clinician")
    missing = client.post("/api/v1/clinician-patient-requests", json={"patient_id": str(uuid4())})
    malformed = client.post("/api/v1/clinician-patient-requests", json={"patient_id": "not-a-uuid"})
    assert missing.status_code == malformed.status_code == 404


def test_pending_request_is_not_visible_to_unrelated_patient(access_client):
    client, _fake, current_user = access_client
    created = client.post("/api/v1/clinician-patient-requests", json={"patient_id": PATIENT_ID})
    assert created.status_code == 201
    current_user[0] = UserProfile(user_id=OTHER_PATIENT_ID, email="other@example.test", role="patient")
    assert client.get("/api/v1/clinician-patient-requests").json()["data"] == []


def test_role_mismatch_during_relationship_approval_does_not_grant_access(access_client):
    client, fake, current_user = access_client
    created = client.post("/api/v1/clinician-patient-requests", json={"patient_id": PATIENT_ID})
    request_id = created.json()["data"]["id"]
    fake.profiles[PATIENT_ID]["role"] = "clinician"
    current_user[0] = UserProfile(user_id=PATIENT_ID, email="patient@example.test", role="patient")
    assert relationship_service._role(PATIENT_ID) == "clinician"

    response = client.post(f"/api/v1/clinician-patient-requests/{request_id}/approve")
    assert response.status_code == 409, response.text
    assert not patient_access.has_approved_relationship(CLINICIAN_ID, PATIENT_ID)


def test_patient_profile_role_must_be_verified_before_approving(access_client):
    client, _fake, current_user = access_client
    created = client.post("/api/v1/clinician-patient-requests", json={"patient_id": PATIENT_ID})
    request_id = created.json()["data"]["id"]
    current_user[0] = UserProfile(user_id=OTHER_PATIENT_ID, email="other@example.test", role="patient")

    response = client.post(f"/api/v1/clinician-patient-requests/{request_id}/approve")
    assert response.status_code == 404
