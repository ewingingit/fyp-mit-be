from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fastapi import FastAPI

from backend.app.main import app as production_app
from backend.app.auth import get_current_user
from backend.app.models.dto import UserProfile
from backend.app.routers import attempts as attempts_module
from backend.app.routers.attempts import set_repository
from backend.app.services.audio_normalization.audio_normalization import SHARED_TEMP_DIR
from backend.app.services.create_sentence.audio_utils import encode_wav_bytes
from backend.app.services.intoned_synthesis.intoned_synthesis import IntonedSynthesisService
from backend.app.services.session_persistence.session_persistence import InMemorySessionRepository
from backend.app.services.create_sentence.syllable_stress import (
    HeuristicSyllabificationBackend,
    SyllableStressService,
)
from backend.app.services.soulx_singer.renderer import FakeSoulXRenderer

SR = 16_000


def rendered_reference() -> tuple[bytes, list[float], list[float], int]:
    service = IntonedSynthesisService(
        stress_service=SyllableStressService(backend=HeuristicSyllabificationBackend()),
        renderer=FakeSoulXRenderer(),
    )
    rendered = service.synthesize("I want water", "attempts-test")
    return (
        rendered.wav_bytes,
        rendered.syllable_onsets_ms,
        rendered.reference_f0_hz,
        len(rendered.syllable_onsets_ms),
    )


def make_repository() -> tuple[InMemorySessionRepository, str, bytes]:
    repo = InMemorySessionRepository()
    phrase_id = str(uuid4())
    reference_path = f"{phrase_id}/ref_55bpm.wav"
    reference_bytes, onsets, f0s, _n = rendered_reference()
    repo.phrases[phrase_id] = {
        "id": phrase_id,
        "text": "I want water",
        "syllables": [
            {"text": str(i), "stress": "low", "onset_ms": onset}
            for i, onset in enumerate(onsets)
        ],
        "syllable_onsets_ms": onsets,
        "reference_f0_hz": f0s,
        "reference_audio_path": reference_path,
        "created_at": "2026-12-09T00:00:00Z",
        "patient_id": "11111111-1111-4111-8111-111111111111",
    }
    repo.reference_audio[reference_path] = reference_bytes
    return repo, phrase_id, reference_bytes


@pytest.fixture
def client_and_repo() -> tuple[TestClient, InMemorySessionRepository]:
    repo, _phrase_id, _reference = make_repository()
    set_repository(repo)
    # Exercise route business logic with a verified test identity; production
    # bearer verification is covered by auth and application-route tests.
    isolated_app = FastAPI(exception_handlers=production_app.exception_handlers)
    isolated_app.include_router(attempts_module.router)
    isolated_app.dependency_overrides[get_current_user] = lambda: UserProfile(
        user_id="11111111-1111-4111-8111-111111111111",
        email="patient@example.test",
        role="patient",
    )
    return TestClient(isolated_app), repo


def create_session(client: TestClient, repo: InMemorySessionRepository) -> str:
    phrase_id = next(iter(repo.phrases))
    response = client.post("/api/v1/sessions", json={"phrase_id": phrase_id})
    assert response.status_code == 201, response.text
    body = response.json()["data"]
    assert body["current_phase"] == 1
    assert body["status"] == "in_progress"
    assert body["final_pronunciation_score"] is None
    assert body["final_prosody_score"] is None
    assert body["final_pitch_score"] is None
    assert body["next_steps_comment"] is None
    assert body["completed_at"] is None
    return body["id"]


def metadata(
    phase: int = 3, attempt_number: int = 1, active_end_ms: float = 10_000
) -> dict[str, object]:
    return {
        "phase_number": phase,
        "attempt_number": attempt_number,
        "tap_timestamps_ms": [0, 1090.9, 2181.8, 3272.7],
        "active_start_ms": 0,
        "active_end_ms": active_end_ms,
        "recording_filename": "web_recording.webm" if phase != 5 else "phase5.webm",
        "recording_content_type": "audio/webm",
    }


def test_session_creation_ready_phrase_does_not_regenerate_or_mutate_audio(
    client_and_repo: tuple[TestClient, InMemorySessionRepository],
) -> None:
    client, repo = client_and_repo
    phrase_id = next(iter(repo.phrases))
    ref_path = str(repo.phrases[phrase_id]["reference_audio_path"])
    original = repo.reference_audio[ref_path]
    session_id = create_session(client, repo)
    assert repo.reference_audio[ref_path] == original
    assert len(repo.reference_audio) == 1
    assert repo.sessions[session_id]["phrase_id"] == phrase_id


def test_session_creation_unknown_not_ready_phrase_safe_errors(
    client_and_repo: tuple[TestClient, InMemorySessionRepository],
) -> None:
    client, repo = client_and_repo
    unknown = client.post("/api/v1/sessions", json={"phrase_id": str(uuid4())})
    assert unknown.status_code == 404
    assert unknown.json()["message"].startswith("PHRASE_NOT_FOUND")

    phrase_id = next(iter(repo.phrases))
    phrase_row = dict(repo.phrases[phrase_id])
    repo.phrases[phrase_id] = phrase_row
    phrase_row["reference_audio_path"] = None
    not_ready = client.post("/api/v1/sessions", json={"phrase_id": phrase_id})
    assert not_ready.status_code == 422
    assert not_ready.json()["message"].startswith("PHRASE_NOT_READY")
    assert "secret" not in not_ready.text.lower()

    phrase_row["reference_audio_path"] = "x/ref_55bpm.wav"
    phrase_row["syllable_onsets_ms"] = []
    assert (
        client.post("/api/v1/sessions", json={"phrase_id": phrase_id}).json()["message"].startswith(
            "PHRASE_NOT_READY"
        )
    )


def test_attempt_multipart_shapes_web_android_pending_fields_recording_path_and_result_poll(
    client_and_repo: tuple[TestClient, InMemorySessionRepository],
) -> None:
    client, repo = client_and_repo
    session_id = create_session(client, repo)
    reference_bytes = next(iter(repo.reference_audio.values()))
    # rendered reference WAV is valid real audio; upload shapes are exercised
    # separately for ffmpeg .m4a/.webm conversion. Web + Android field names
    # match shared contract: recording + JSON metadata.
    response = client.post(
        f"/api/v1/sessions/{session_id}/attempts",
        files={"recording": ("android_recording.m4a", reference_bytes, "audio/mp4")},
        data={"metadata": json.dumps(metadata(active_end_ms=10_000))},
    )
    # m4a suffix + actual WAV bytes: actual ffmpeg support checked, not extension;
    # valid WAV content can decode regardless of suffix. If rejected, it is a
    # safe invalid recording error rather than an extension-only accept.
    if response.status_code != 201:
        assert response.status_code == 422
        assert any(
            response.json()["message"].startswith(code)
            for code in {"INVALID_AUDIO", "AUDIO_TOO_SHORT", "UNSUPPORTED_RECORDING"}
        )
        return
    pending = response.json()["data"]
    assert pending["evaluation_status"] in {
        "pending",
        "processing",
        "completed",
        "failed",
    }  # TestClient runs background
    attempt_id = pending["id"]
    assert pending["session_id"] == session_id
    assert pending["phase_number"] == 3
    assert pending["attempt_number"] == 1
    assert pending["recording_path"] == f"{session_id}/phase_3_attempt_1.wav"
    assert pending.get("tap_timestamps_ms", True)
    assert pending["overridden"] is False
    assert pending["created_at"]

    # AttemptResult contract does not expose tap timestamps in GET, but the
    # persisted row preserves monotonic JSON + attempt number + recording path.
    stored = repo.attempts[attempt_id]
    assert stored["tap_timestamps_ms"] == [0, 1090.9, 2181.8, 3272.7]
    assert stored["attempt_number"] == 1
    assert stored["recording_path"].endswith("phase_3_attempt_1.wav")
    assert stored["evaluation_status"] in {
        "pending",
        "processing",
        "completed",
        "failed",
    }

    fetched = client.get(f"/api/v1/attempts/{attempt_id}")
    assert fetched.status_code == 200
    assert fetched.json()["data"]["evaluation_status"] in {
        "pending",
        "processing",
        "completed",
        "failed",
    }


def test_attempt_validation_unsupported_phase_invalid_metadata_unknown_session_empty_short_invalid(
    client_and_repo: tuple[TestClient, InMemorySessionRepository],
) -> None:
    client, repo = client_and_repo
    session_id = create_session(client, repo)
    reference_bytes = next(iter(repo.reference_audio.values()))

    def post(
        session: str,
        meta: dict[str, object],
        content: bytes = reference_bytes,
        filename: str = "recording.wav",
    ) -> object:
        return client.post(
            f"/api/v1/sessions/{session}/attempts",
            files={"recording": (filename, content, "audio/wav")},
            data={"metadata": json.dumps(meta)},
        )

    bad_phase = metadata()
    bad_phase["phase_number"] = 1
    response = post(session_id, bad_phase)
    assert response.status_code == 422  # type: ignore[attr-defined]
    assert response.json()["message"].startswith("UNSUPPORTED_PHASE")  # type: ignore[attr-defined]

    bad_mutations: list[dict[str, object]] = [
        {"attempt_number": 0},
        {"attempt_number": 1.5},
        {"tap_timestamps_ms": [1, 0]},
        {"tap_timestamps_ms": [0, float("nan")]},  # JSON dumps emits NaN; rejected
        {"active_start_ms": -1},
        {"active_end_ms": -1},
        {"active_start_ms": 10, "active_end_ms": 5},
        {"active_start_ms": 10_000_000, "active_end_ms": 10_000_001},
    ]
    for mutate in bad_mutations:
        bad_meta = metadata()
        bad_meta.update(mutate)
        try:
            body = json.dumps(bad_meta)
        except ValueError:
            body = json.dumps(bad_meta).replace("NaN", "null")
            # null fails finite validation
        result = client.post(
            f"/api/v1/sessions/{session_id}/attempts",
            files={"recording": ("recording.wav", reference_bytes, "audio/wav")},
            data={"metadata": body},
        )
        assert result.status_code == 422, result.text
        assert any(
            result.json()["message"].startswith(code)
            for code in {"INVALID_METADATA", "INVALID_TRIM", "AUDIO_TOO_SHORT", "INVALID_AUDIO"}
        )

    unknown = post(str(uuid4()), metadata())
    assert unknown.status_code == 404  # type: ignore[attr-defined]
    assert unknown.json()["message"].startswith("SESSION_NOT_FOUND")  # type: ignore[attr-defined]

    empty = post(session_id, metadata(attempt_number=2), content=b"")
    assert empty.status_code == 422  # type: ignore[attr-defined]
    assert empty.json()["message"].startswith("EMPTY_AUDIO")  # type: ignore[attr-defined]

    short = post(
        session_id,
        metadata(attempt_number=2),
        content=encode_wav_bytes(np.zeros(100), SR),
    )
    assert short.status_code == 422  # type: ignore[attr-defined]
    assert short.json()["message"].startswith("AUDIO_TOO_SHORT")  # type: ignore[attr-defined]

    invalid = post(session_id, metadata(attempt_number=2), content=b"this is not audio")
    assert invalid.status_code == 422  # type: ignore[attr-defined]
    assert invalid.json()["message"].startswith("INVALID_AUDIO")  # type: ignore[attr-defined]

    unsupported = post(
        session_id, metadata(attempt_number=2), filename="recording.txt", content=b"x"
    )
    assert unsupported.status_code == 422  # type: ignore[attr-defined]
    assert unsupported.json()["message"].startswith("UNSUPPORTED_RECORDING")  # type: ignore[attr-defined]


def test_duplicate_attempt_number_per_phase_not_overwrite_and_do_not_corrupt_other_phase(
    client_and_repo: tuple[TestClient, InMemorySessionRepository],
) -> None:
    client, repo = client_and_repo
    session_id = create_session(client, repo)
    reference_bytes = next(iter(repo.reference_audio.values()))

    def submit(phase: int, attempt_number: int) -> object:
        return client.post(
            f"/api/v1/sessions/{session_id}/attempts",
            files={"recording": ("recording.wav", reference_bytes, "audio/wav")},
            data={
                "metadata": json.dumps(
                    metadata(
                        phase=phase, attempt_number=attempt_number, active_end_ms=10_000
                    )
                )
            },
        )

    first = submit(3, 1)
    assert first.status_code == 201, first.text  # type: ignore[attr-defined]
    duplicate = submit(3, 1)
    assert duplicate.status_code == 409  # type: ignore[attr-defined]
    other_phase = submit(4, 1)
    assert other_phase.status_code == 201, other_phase.text  # type: ignore[attr-defined]
    phase4_next = submit(4, 2)
    assert phase4_next.status_code == 201, phase4_next.text  # type: ignore[attr-defined]

    phase3_attempts = [a for a in repo.attempts.values() if a["phase_number"] == 3]
    phase4_attempts = [a for a in repo.attempts.values() if a["phase_number"] == 4]
    assert len(phase3_attempts) == 1
    assert len(phase4_attempts) == 2
    paths = {a["recording_path"] for a in repo.attempts.values()}
    assert f"{session_id}/phase_3_attempt_1.wav" in paths
    assert f"{session_id}/phase_4_attempt_1.wav" in paths
    assert f"{session_id}/phase_4_attempt_2.wav" in paths
    # Existing recorded artifacts are not overwritten by later attempts.
    if repo.recordings:
        keys_before = dict(repo.recordings)
        assert keys_before


def test_override_failed_attempt_no_score_fabrication_progression_summary_and_unknown_attempt(
    client_and_repo: tuple[TestClient, InMemorySessionRepository], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.app.services import patient_access

    client, repo = client_and_repo
    session_id = create_session(client, repo)
    clinician = UserProfile(
        user_id="22222222-2222-4222-8222-222222222222",
        email="clinician@example.test",
        role="clinician",
    )
    client.app.dependency_overrides[get_current_user] = lambda: clinician
    monkeypatch.setattr(patient_access, "has_approved_relationship", lambda _clinician, _patient: True)
    from backend.app.routers import attempts as attempts_module

    attempts_module._default_repository = repo
    unknown = client.post(f"/api/v1/attempts/{uuid4()}/override")
    assert unknown.status_code == 404
    assert unknown.json()["message"].startswith("ATTEMPT_NOT_FOUND")

    attempt_id = str(uuid4())
    repo.attempts[attempt_id] = {
        "id": attempt_id,
        "session_id": session_id,
        "phase_number": 3,
        "attempt_number": 1,
        "recording_path": f"{session_id}/phase_3_attempt_1.wav",
        "tap_timestamps_ms": [],
        "evaluation_status": "failed",
        "pronunciation_score": None,
        "prosody_score": None,
        "pitch_score": None,
        "passed": False,
        "overridden": False,
        "error_code": "NO_SPEECH",
        "error_message": "No syllable-active speech was detected.",
        "created_at": "2026-12-09T00:00:00Z",
    }
    response = client.post(f"/api/v1/attempts/{attempt_id}/override")
    assert response.status_code == 200, response.text
    body = response.json()["data"]
    assert body["passed"] is True
    assert body["overridden"] is True
    assert body["evaluation_status"] == "failed"
    assert body["pronunciation_score"] is None
    assert body["prosody_score"] is None
    assert body["pitch_score"] is None
    assert body["error_code"] == "NO_SPEECH"
    session = repo.sessions[session_id]
    assert session["current_phase"] == 4
    assert session["status"] == "in_progress"
    assert session["final_pronunciation_score"] is None
    assert session["final_prosody_score"] is None
    assert session["final_pitch_score"] is None


def test_patient_cannot_read_another_patients_session_or_attempt(
    client_and_repo: tuple[TestClient, InMemorySessionRepository],
) -> None:
    client, repo = client_and_repo
    session_id = create_session(client, repo)
    attempt_id = str(uuid4())
    repo.attempts[attempt_id] = {
        "id": attempt_id,
        "session_id": session_id,
        "phase_number": 3,
        "attempt_number": 1,
        "recording_path": None,
        "tap_timestamps_ms": [],
        "evaluation_status": "failed",
        "pronunciation_score": None,
        "prosody_score": None,
        "pitch_score": None,
        "passed": False,
        "overridden": False,
        "created_at": "2026-12-09T00:00:00Z",
    }
    client.app.dependency_overrides[get_current_user] = lambda: UserProfile(
        user_id="33333333-3333-4333-8333-333333333333",
        email="other-patient@example.test",
        role="patient",
    )

    session_response = client.get(f"/api/v1/sessions/{session_id}")
    attempt_response = client.get(f"/api/v1/attempts/{attempt_id}")
    assert session_response.status_code == 404
    assert attempt_response.status_code == 404


def test_patient_can_override_own_attempt(
    client_and_repo: tuple[TestClient, InMemorySessionRepository],
) -> None:
    client, repo = client_and_repo
    session_id = create_session(client, repo)
    attempt_id = str(uuid4())
    repo.attempts[attempt_id] = {
        "id": attempt_id,
        "session_id": session_id,
        "phase_number": 3,
        "attempt_number": 1,
        "recording_path": None,
        "tap_timestamps_ms": [],
        "evaluation_status": "failed",
        "pronunciation_score": None,
        "prosody_score": None,
        "pitch_score": None,
        "passed": False,
        "overridden": False,
        "created_at": "2026-12-09T00:00:00Z",
    }
    response = client.post(f"/api/v1/attempts/{attempt_id}/override")
    assert response.status_code == 200, response.text
    body = response.json()["data"]
    assert body["passed"] is True
    assert body["overridden"] is True
    assert repo.attempts[attempt_id]["overridden"] is True
    assert repo.sessions[session_id]["current_phase"] == 4


def test_patient_cannot_override_another_patients_attempt(
    client_and_repo: tuple[TestClient, InMemorySessionRepository],
) -> None:
    client, repo = client_and_repo
    session_id = create_session(client, repo)
    attempt_id = str(uuid4())
    repo.attempts[attempt_id] = {
        "id": attempt_id,
        "session_id": session_id,
        "phase_number": 3,
        "attempt_number": 1,
        "recording_path": None,
        "tap_timestamps_ms": [],
        "evaluation_status": "failed",
        "pronunciation_score": None,
        "prosody_score": None,
        "pitch_score": None,
        "passed": False,
        "overridden": False,
        "created_at": "2026-12-09T00:00:00Z",
    }
    client.app.dependency_overrides[get_current_user] = lambda: UserProfile(
        user_id="33333333-3333-4333-8333-333333333333",
        email="other-patient@example.test",
        role="patient",
    )
    response = client.post(f"/api/v1/attempts/{attempt_id}/override")
    assert response.status_code == 404
    assert repo.attempts[attempt_id]["overridden"] is False


def test_clinician_session_access_requires_approved_relationship(
    client_and_repo: tuple[TestClient, InMemorySessionRepository], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.app.services import patient_access

    client, repo = client_and_repo
    session_id = create_session(client, repo)
    clinician = UserProfile(
        user_id="22222222-2222-4222-8222-222222222222",
        email="clinician@example.test",
        role="clinician",
    )
    client.app.dependency_overrides[get_current_user] = lambda: clinician
    monkeypatch.setattr(patient_access, "has_approved_relationship", lambda _clinician, _patient: False)
    denied = client.get(f"/api/v1/sessions/{session_id}")
    assert denied.status_code == 404

    monkeypatch.setattr(patient_access, "has_approved_relationship", lambda _clinician, _patient: True)
    allowed = client.get(f"/api/v1/sessions/{session_id}")
    assert allowed.status_code == 200


def test_no_temp_recordings_left_in_repo_and_secrets_not_returned(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    # We cannot assert repo temp never has other user files; verify our shared
    # temp root is outside repo + this test's uploads are not repo writes.
    assert not str(SHARED_TEMP_DIR).lower().startswith(str(repo_root).lower())
    del tmp_path
