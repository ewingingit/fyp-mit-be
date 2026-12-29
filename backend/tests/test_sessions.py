from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from fastapi import FastAPI

from backend.app.main import app as production_app
from backend.app.auth import get_current_user
from backend.app.models.dto import UserProfile
from backend.app.models import (
    AttemptResult,
    TherapySession,
    aggregate_session_summary,
)
from backend.app.routers import attempts as attempts_module
from backend.app.routers.attempts import set_repository
from backend.app.services.scoring.scoring import evaluate_phase
from backend.app.services.session_persistence.session_persistence import (
    InMemorySessionRepository,
    derive_session_update,
    refresh_session_summary,
)


def attempt(
    session_id: str,
    phase: int,
    *,
    attempt_number: int = 1,
    pronunciation: float | None = None,
    prosody: float | None = None,
    pitch: float | None = None,
    passed: bool = False,
    overridden: bool = False,
    evaluation_status: str = "completed",
    created_at: str | None = None,
    attempt_id: str | None = None,
) -> AttemptResult:
    return AttemptResult(
        id=attempt_id or f"phase{phase}-attempt{attempt_number}",
        session_id=session_id,
        phase_number=phase,
        attempt_number=attempt_number,
        recording_path=f"{session_id}/phase_{phase}_attempt_{attempt_number}.wav"
        if phase in (3, 4, 5)
        else None,
        evaluation_status=evaluation_status,  # type: ignore[arg-type]
        pronunciation_score=pronunciation,
        prosody_score=prosody,
        pitch_score=pitch if phase in (3, 4) else None,
        passed=passed,
        overridden=overridden,
        created_at=created_at or datetime.now(UTC).isoformat(),
    )


def session(phase: int = 1, session_id: str = "s") -> TherapySession:
    return TherapySession(
        id=session_id,
        phrase_id="p",
        current_phase=phase,  # type: ignore[arg-type]
        status="in_progress",
        started_at=datetime.now(UTC).isoformat(),
    )


def test_phase1_2_nulls_and_no_dsp_attempts_required() -> None:
    current = session(1)
    update = derive_session_update(current, [])
    assert update["final_pronunciation_score"] is None
    assert update["final_prosody_score"] is None
    assert update["final_pitch_score"] is None
    assert update["next_steps_comment"] is None
    assert evaluate_phase(1, {})
    assert evaluate_phase(2, {})


def test_phase3_4_5_per_phase_results_summary_latest_passed_retries_and_no_double_count() -> (
    None
):
    base = datetime.now(UTC)
    attempts = [
        attempt(
            "s",
            3,
            attempt_number=1,
            pronunciation=50,
            prosody=50,
            pitch=50,
            created_at=base.isoformat(),
        ),
        attempt(
            "s",
            3,
            attempt_number=2,
            pronunciation=90,
            prosody=90,
            pitch=90,
            passed=True,
            created_at=(base + timedelta(seconds=1)).isoformat(),
        ),
        attempt(
            "s",
            3,
            attempt_number=3,
            pronunciation=99,
            prosody=99,
            pitch=99,
            created_at=(base + timedelta(seconds=2)).isoformat(),
        ),
        attempt(
            "s",
            4,
            pronunciation=80,
            prosody=80,
            pitch=60,
            passed=True,
            created_at=(base + timedelta(seconds=3)).isoformat(),
        ),
        attempt(
            "s",
            5,
            pronunciation=80,
            prosody=80,
            passed=True,
            created_at=(base + timedelta(seconds=4)).isoformat(),
        ),
    ]
    originals = [a.model_copy(deep=True) for a in attempts]
    summary = aggregate_session_summary(attempts)
    assert summary.final_pronunciation_score == pytest.approx((90 + 80 + 80) / 3)
    assert summary.final_prosody_score == pytest.approx((90 + 80 + 80) / 3)
    assert summary.final_pitch_score == pytest.approx((90 + 60) / 2)  # Phase5 excluded
    assert attempts == originals  # retries don't mutate/erase history

    update = derive_session_update(session(3), attempts)
    assert update["status"] == "completed"
    assert update["current_phase"] == 5
    assert update["completed_at"]
    assert update["next_steps_comment"]
    assert update["final_pitch_score"] == pytest.approx(75)


def test_latest_attempted_when_none_passed_and_missing_scores_not_invented() -> None:
    attempts = [
        attempt("s", 3, attempt_number=1, pronunciation=90, prosody=90, pitch=90),
        attempt(
            "s",
            3,
            attempt_number=2,
            pronunciation=None,
            prosody=None,
            pitch=None,
            evaluation_status="failed",
        ),
    ]
    summary = aggregate_session_summary(attempts)
    # Latest attempted (failed + null) replaces earlier attempted; no passed
    # attempt exists. No score is invented for null fields.
    assert summary.final_pronunciation_score is None
    assert summary.final_prosody_score is None
    assert summary.final_pitch_score is None


def test_override_counts_as_passed_but_never_fills_scores() -> None:
    attempts = [
        attempt("s", 3, passed=True, overridden=True, evaluation_status="failed"),
        attempt("s", 4, passed=True, overridden=True, evaluation_status="failed"),
        attempt("s", 5, passed=True, overridden=True, evaluation_status="failed"),
    ]
    update = derive_session_update(session(3), attempts)
    assert update["status"] == "completed"
    assert update["current_phase"] == 5
    assert update["final_pronunciation_score"] is None
    assert update["final_prosody_score"] is None
    assert update["final_pitch_score"] is None
    assert isinstance(update["next_steps_comment"], str)
    assert update["next_steps_comment"]


def test_phase5_completion_requires_earlier_gates_and_pitch_exemption() -> None:
    phase5_only = [attempt("s", 5, pronunciation=100, prosody=100, passed=True)]
    update = derive_session_update(session(4), phase5_only)
    assert update["status"] == "in_progress"
    assert update["current_phase"] == 4  # don't skip/regress; don't complete

    phase5_with_null_pitch_elsewhere = [
        attempt("s", 3, passed=True, overridden=True),
        attempt("s", 4, passed=True, overridden=True),
        attempt("s", 5, pronunciation=80, prosody=80, passed=True),
    ]
    completed = derive_session_update(session(4), phase5_with_null_pitch_elsewhere)
    assert completed["status"] == "completed"


def test_session_transitions_concurrent_attempts_do_not_regress_or_corrupt_phase() -> (
    None
):
    repo = InMemorySessionRepository()
    session_row = repo.create_session("p")
    session_id = session_row.id
    repo.sessions[session_id]["patient_id"] = "11111111-1111-4111-8111-111111111111"

    # Simulate concurrent attempts already persisted for separate phases.
    for phase in (3, 4, 5):
        repo.insert_attempt(
            attempt(session_id, phase, passed=True, overridden=True).model_dump()
        )
    repo.sessions[session_id]["current_phase"] = 4
    refresh_session_summary(repo, session_id)
    assert repo.sessions[session_id]["current_phase"] == 5
    assert repo.sessions[session_id]["status"] == "completed"

    # Recompute again + add failed retry; completion + prior passed history are
    # not erased; current phase never moves backwards.
    repo.insert_attempt(
        attempt(
            session_id, 5, attempt_number=2, evaluation_status="failed"
        ).model_dump()
    )
    refresh_session_summary(repo, session_id)
    assert repo.sessions[session_id]["current_phase"] == 5
    assert repo.sessions[session_id]["status"] == "completed"
    assert any(a.evaluation_status == "failed" for a in repo.list_attempts(session_id))
    assert any(a.passed for a in repo.list_attempts(session_id))


def test_get_session_returns_session_per_phase_summary_unknown_and_failed_shape() -> (
    None
):
    repo = InMemorySessionRepository()
    session_row = repo.create_session("p")
    session_id = session_row.id
    repo.sessions[session_id]["patient_id"] = "11111111-1111-4111-8111-111111111111"
    repo.insert_attempt(attempt(session_id, 3, evaluation_status="failed").model_dump())
    set_repository(repo)
    isolated_app = FastAPI(exception_handlers=production_app.exception_handlers)
    isolated_app.include_router(attempts_module.router)
    isolated_app.dependency_overrides[get_current_user] = lambda: UserProfile(
        user_id="11111111-1111-4111-8111-111111111111",
        email="patient@example.test",
        role="patient",
    )
    client = TestClient(isolated_app)

    response = client.get(f"/api/v1/sessions/{session_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 200
    assert body["message"]
    data = body["data"]
    assert data["id"] == session_id
    assert data["current_phase"] in (1, 4)
    assert "final_pronunciation_score" in data
    assert "final_prosody_score" in data
    assert "final_pitch_score" in data
    assert "next_steps_comment" in data
    assert data["phase_results"][0]["evaluation_status"] == "failed"
    assert data["phase_results"][0]["pronunciation_score"] is None
    assert data["phase_results"][0]["passed"] is False

    missing = client.get(f"/api/v1/sessions/{session_id}x")
    assert missing.status_code == 404
    assert missing.json()["code"] == 404
    assert missing.json()["message"].startswith("SESSION_NOT_FOUND")

    unknown_attempt = client.get(f"/api/v1/attempts/{session_id}x")
    assert unknown_attempt.status_code == 404
    assert unknown_attempt.json()["code"] == 404
    assert unknown_attempt.json()["message"].startswith("ATTEMPT_NOT_FOUND")
