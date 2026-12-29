"""Tests for the vocal-calibration API (POST/GET /api/v1/calibrations).

Mirrors the fixture/mocking style of ``test_phrases_api.py`` and
``test_attempts.py``: the router under test is mounted on a fresh FastAPI app
with an :class:`InMemoryCalibrationRepository` injected via the module-level
``_repository`` global, so no Supabase/ffmpeg-network access is exercised.
The happy path *does* run real ffmpeg + librosa.pyin on a synthesized sustained
vowel, which are available in this repo.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import backend.app.routers.calibrations as cal_module
from backend.app.auth import get_current_user
from backend.app.models.dto import UserProfile
from backend.app.services import patient_access
from backend.app.services.create_sentence.audio_utils import encode_wav_bytes
from backend.app.services.vocal_calibration.repository import (
    CalibrationRepositoryUnavailable,
    InMemoryCalibrationRepository,
)

SR = 16_000


def harmonic_vowel(f0_hz: float, duration_s: float = 2.0, glide_hz_per_s: float = 0.0) -> np.ndarray:
    t = np.arange(int(duration_s * SR)) / SR
    f = (f0_hz + glide_hz_per_s * t) if glide_hz_per_s else np.full(t.size, f0_hz)
    sig = (
        np.sin(2 * np.pi * f * t)
        + 0.35 * np.sin(2 * np.pi * 2 * f * t)
        + 0.2 * np.sin(2 * np.pi * 3 * f * t)
    )
    env = np.minimum(1.0, np.arange(t.size) / max(1, int(0.1 * SR)))
    env *= np.minimum(1.0, np.arange(t.size)[::-1] / max(1, int(0.1 * SR)))
    return 0.3 * env * sig


def wav_bytes(f0_hz: float, duration_s: float = 2.0) -> bytes:
    return encode_wav_bytes(harmonic_vowel(f0_hz, duration_s), SR)


def _detail(response) -> dict:
    return response.json()["detail"]


@pytest.fixture
def repo() -> InMemoryCalibrationRepository:
    return InMemoryCalibrationRepository()


@pytest.fixture
def client(repo: InMemoryCalibrationRepository, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    app = FastAPI()
    app.include_router(cal_module.router)
    app.dependency_overrides[get_current_user] = lambda: UserProfile(
        user_id="11111111-1111-4111-8111-111111111111",
        email="patient@example.test",
        role="patient",
    )
    monkeypatch.setattr(cal_module, "_repository", repo)
    return TestClient(app)


def _post(
    client: TestClient,
    wav: bytes,
    metadata=None,
    filename: str = "vowel.wav",
    content_type: str = "audio/wav",
):
    data = {"metadata": json.dumps(metadata)} if metadata is not None else {}
    return client.post(
        "/api/v1/calibrations",
        data=data,
        files={"recording": (filename, wav, content_type)},
    )


def test_post_calibration_happy_path(client: TestClient, repo: InMemoryCalibrationRepository) -> None:
    resp = _post(client, wav_bytes(110.0), {"vowel": "aah"})
    assert resp.status_code == 201, resp.text
    data = resp.json()["data"]
    assert data["vowel"] == "aah"
    assert data["f0_hz"] == pytest.approx(110.0, abs=2.0)
    assert data["low_hz"] == pytest.approx(110.0, abs=2.0)
    assert data["high_hz"] == pytest.approx(data["low_hz"] * 2 ** (3 / 12), rel=1e-2)
    assert data["interval_semitones"] == pytest.approx(3.0)
    assert data["extractor_version"] == "pyin-median-iqr-v1"
    assert data["recording_path"] == f"{data['id']}/vowel.wav"

    assert data["id"] in repo.calibrations
    stored_recording = repo.recordings[data["recording_path"]]
    assert stored_recording
    assert stored_recording[:4] == b"RIFF"


def test_list_calibrations_scoped_to_current_patient(
    client: TestClient,
    repo: InMemoryCalibrationRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client.app.dependency_overrides[get_current_user] = lambda: UserProfile(
        user_id="11111111-1111-4111-8111-111111111111",
        email="patient@example.test",
        role="patient",
    )
    first = _post(client, wav_bytes(110.0)).json()["data"]
    second = _post(client, wav_bytes(120.0)).json()["data"]

    listed = client.get("/api/v1/calibrations")
    assert listed.status_code == 200
    ids = [item["id"] for item in listed.json()["data"]]
    assert ids == [second["id"], first["id"]]

    client.app.dependency_overrides[get_current_user] = lambda: UserProfile(
        user_id="33333333-3333-4333-8333-333333333333",
        email="other@example.test",
        role="patient",
    )
    other = client.get("/api/v1/calibrations")
    assert other.status_code == 200
    assert other.json()["data"] == []

    monkeypatch.setattr(cal_module, "patient_ids_for_clinician", lambda clinician_id: [])
    client.app.dependency_overrides[get_current_user] = lambda: UserProfile(
        user_id="22222222-2222-4222-8222-222222222222",
        email="clinician@example.test",
        role="clinician",
    )
    clinician = client.get("/api/v1/calibrations")
    assert clinician.status_code == 200
    assert clinician.json()["data"] == []


def test_list_calibrations_repository_failure_returns_503(
    client: TestClient, repo: InMemoryCalibrationRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail(patient_ids):
        raise CalibrationRepositoryUnavailable("list failed")

    monkeypatch.setattr(repo, "list_calibrations", _fail)
    response = client.get("/api/v1/calibrations")
    assert response.status_code == 503
    assert _detail(response)["code"] == "SUPABASE_UNAVAILABLE"


def test_list_calibrations_patient_id_query_requires_ownership(
    client: TestClient, repo: InMemoryCalibrationRepository
) -> None:
    created = _post(client, wav_bytes(110.0)).json()["data"]
    patient_id = "11111111-1111-4111-8111-111111111111"
    other_patient_id = "33333333-3333-4333-8333-333333333333"

    own = client.get(f"/api/v1/calibrations?patient_id={patient_id}")
    assert own.status_code == 200
    assert [item["id"] for item in own.json()["data"]] == [created["id"]]

    denied = client.get(f"/api/v1/calibrations?patient_id={other_patient_id}")
    assert denied.status_code == 404
    assert _detail(denied)["code"] == "RESOURCE_NOT_FOUND"

    malformed = client.get("/api/v1/calibrations?patient_id=not-a-uuid")
    assert malformed.status_code == 404
    assert _detail(malformed)["code"] == "RESOURCE_NOT_FOUND"


def test_list_calibrations_clinician_can_filter_to_approved_patient(
    client: TestClient, repo: InMemoryCalibrationRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = _post(client, wav_bytes(110.0)).json()["data"]
    patient_id = "11111111-1111-4111-8111-111111111111"
    other_patient_id = "33333333-3333-4333-8333-333333333333"
    clinician_id = "22222222-2222-4222-8222-222222222222"
    client.app.dependency_overrides[get_current_user] = lambda: UserProfile(
        user_id=clinician_id,
        email="clinician@example.test",
        role="clinician",
    )
    monkeypatch.setattr(
        patient_access,
        "has_approved_relationship",
        lambda c, p: c == clinician_id and p == patient_id,
    )

    allowed = client.get(f"/api/v1/calibrations?patient_id={patient_id}")
    assert allowed.status_code == 200
    assert [item["id"] for item in allowed.json()["data"]] == [created["id"]]

    monkeypatch.setattr(cal_module, "patient_ids_for_clinician", lambda _clinician_id: [patient_id])
    approved_patients = client.get("/api/v1/calibrations")
    assert approved_patients.status_code == 200
    assert [item["id"] for item in approved_patients.json()["data"]] == [created["id"]]

    denied = client.get(f"/api/v1/calibrations?patient_id={other_patient_id}")
    assert denied.status_code == 404
    assert _detail(denied)["code"] == "RESOURCE_NOT_FOUND"


def test_get_calibration_returns_200_and_404(client: TestClient) -> None:
    created = _post(client, wav_bytes(110.0), {"vowel": "aah"})
    assert created.status_code == 201, created.text
    calibration_id = created.json()["data"]["id"]

    fetched = client.get(f"/api/v1/calibrations/{calibration_id}")
    assert fetched.status_code == 200
    assert fetched.json()["data"]["id"] == calibration_id

    unknown = client.get("/api/v1/calibrations/00000000-0000-4000-8000-000000000000")
    assert unknown.status_code == 404
    assert _detail(unknown)["code"] == "CALIBRATION_NOT_FOUND"

    malformed = client.get("/api/v1/calibrations/not-a-uuid")
    assert malformed.status_code == 404
    assert _detail(malformed)["code"] == "CALIBRATION_NOT_FOUND"


def test_calibration_is_hidden_from_another_patient(client: TestClient) -> None:
    created = _post(client, wav_bytes(110.0), {"vowel": "aah"})
    assert created.status_code == 201, created.text
    calibration_id = created.json()["data"]["id"]
    assert "patient_id" not in created.json()["data"]
    client.app.dependency_overrides[get_current_user] = lambda: UserProfile(
        user_id="33333333-3333-4333-8333-333333333333",
        email="other@example.test",
        role="patient",
    )

    response = client.get(f"/api/v1/calibrations/{calibration_id}")
    assert response.status_code == 404


def test_post_empty_recording_returns_422(client: TestClient) -> None:
    resp = _post(client, b"")
    assert resp.status_code == 422
    assert _detail(resp)["code"] == "EMPTY_AUDIO"


def test_post_unsupported_suffix_returns_422(client: TestClient) -> None:
    resp = _post(client, wav_bytes(110.0), filename="vowel.mp3", content_type="audio/mpeg")
    assert resp.status_code == 422
    assert _detail(resp)["code"] == "UNSUPPORTED_RECORDING"


def test_post_invalid_metadata_returns_422(client: TestClient) -> None:
    bad_vowel = _post(client, wav_bytes(110.0), metadata={"vowel": "eee"})
    assert bad_vowel.status_code == 422
    assert _detail(bad_vowel)["code"] == "INVALID_METADATA"

    not_json = _post(client, wav_bytes(110.0), metadata="not-json")
    assert not_json.status_code == 422
    assert _detail(not_json)["code"] == "INVALID_METADATA"


def test_post_silence_returns_422_calibration_not_voiced(client: TestClient) -> None:
    silence_wav = encode_wav_bytes(np.zeros(SR * 2), SR)
    resp = _post(client, silence_wav)
    assert resp.status_code == 422
    assert _detail(resp)["code"] == "CALIBRATION_NOT_VOICED"


def test_post_unstable_returns_422(client: TestClient) -> None:
    unstable_wav = encode_wav_bytes(harmonic_vowel(100.0, glide_hz_per_s=50.0), SR)
    resp = _post(client, unstable_wav)
    assert resp.status_code == 422
    assert _detail(resp)["code"] == "CALIBRATION_UNSTABLE"


def test_post_too_short_returns_422(client: TestClient) -> None:
    short_wav = encode_wav_bytes(harmonic_vowel(110.0, duration_s=0.5), SR)
    resp = _post(client, short_wav)
    assert resp.status_code == 422
    assert _detail(resp)["code"] == "AUDIO_TOO_SHORT"


def test_post_too_long_returns_422(client: TestClient) -> None:
    long_wav = encode_wav_bytes(harmonic_vowel(110.0, duration_s=16.0), SR)
    resp = _post(client, long_wav)
    assert resp.status_code == 422
    assert _detail(resp)["code"] == "AUDIO_TOO_LONG"


def test_post_oversize_returns_422(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_too_large(recording):
        raise cal_module.invalid_audio("AUDIO_TOO_LARGE", "too large")

    monkeypatch.setattr(cal_module, "read_upload_limited", _raise_too_large)
    resp = _post(client, wav_bytes(110.0))
    assert resp.status_code == 422
    assert _detail(resp)["code"] == "AUDIO_TOO_LARGE"


def test_post_storage_failure_returns_500_and_cleans_temp(
    client: TestClient, repo: InMemoryCalibrationRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmpdir = tempfile.mkdtemp(prefix="calibration_test_")
    monkeypatch.setattr(
        cal_module, "new_attempt_temp_directory", lambda prefix="x": Path(tmpdir)
    )

    def _fail_upload(object_path: str, wav: bytes) -> None:
        raise CalibrationRepositoryUnavailable("upload failed")

    monkeypatch.setattr(repo, "upload_calibration_recording", _fail_upload)

    resp = _post(client, wav_bytes(110.0))
    assert resp.status_code == 500
    assert _detail(resp)["code"] == "STORAGE_UPLOAD_FAILED"
    assert not Path(tmpdir).exists()


def test_post_db_failure_returns_500_and_removes_upload(
    client: TestClient, repo: InMemoryCalibrationRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail_insert(payload) -> None:
        raise CalibrationRepositoryUnavailable("insert failed")

    monkeypatch.setattr(repo, "insert_calibration", _fail_insert)

    resp = _post(client, wav_bytes(110.0))
    assert resp.status_code == 500
    assert _detail(resp)["code"] == "DATABASE_INSERT_FAILED"
    assert repo.recordings == {}
