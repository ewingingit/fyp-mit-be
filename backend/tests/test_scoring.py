from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from backend.app.models import AttemptResult, aggregate_session_summary
from backend.app.services.scoring.scoring import (
    FALLBACK_MESSAGE,
    GREAT_MASTERY_MESSAGE,
    INCOMPLETE_MESSAGE,
    PITCH_MESSAGE,
    PRACTICE_MESSAGE,
    clamp_score,
    evaluate_phase,
    next_steps,
    session_can_advance,
)


def attempt(
    phase: int,
    *,
    pronunciation: float | None = None,
    prosody: float | None = None,
    pitch: float | None = None,
    passed: bool = False,
    overridden: bool = False,
    evaluation_status: str = "completed",
    attempt_number: int = 1,
    created_at: str | None = None,
    attempt_id: str = "a",
) -> AttemptResult:
    return AttemptResult(
        id=attempt_id,
        session_id="s",
        phase_number=phase,
        attempt_number=attempt_number,
        recording_path=None,
        evaluation_status=evaluation_status,  # type: ignore[arg-type]
        pronunciation_score=pronunciation,
        prosody_score=prosody,
        pitch_score=pitch if phase in (3, 4) else None,
        passed=passed,
        overridden=overridden,
        created_at=created_at or datetime.now(UTC).isoformat(),
    )


@pytest.mark.parametrize("phase", [3, 4])
def test_phase3_4_exact_boundaries_pass_and_79_99_fails(phase: int) -> None:
    assert evaluate_phase(phase, {"pronunciation": 80, "prosody": 80, "pitch": 60})
    assert session_can_advance(
        phase, [attempt(phase, pronunciation=80, prosody=80, pitch=60, passed=True)]
    )
    for scores in [
        {"pronunciation": 79.99, "prosody": 80, "pitch": 60},
        {"pronunciation": 80, "prosody": 79.99, "pitch": 60},
        {"pronunciation": 80, "prosody": 80, "pitch": 59.99},
    ]:
        assert not evaluate_phase(phase, scores)


def test_phase5_pitch_zero_or_null_does_not_affect_gate() -> None:
    assert evaluate_phase(5, {"pronunciation": 80, "prosody": 80, "pitch": 0})
    assert evaluate_phase(5, {"pronunciation": 80, "prosody": 80, "pitch": None})
    assert evaluate_phase(5, {"pronunciation": 80, "prosody": 80})
    assert not evaluate_phase(5, {"pronunciation": 79.99, "prosody": 80, "pitch": 100})
    assert not evaluate_phase(5, {"pronunciation": 80, "prosody": 79.99, "pitch": 100})


def test_missing_required_score_fails_unless_overridden_and_failed_cannot_pass() -> (
    None
):
    assert not evaluate_phase(3, {"pronunciation": 100, "prosody": 100, "pitch": None})
    assert evaluate_phase(
        3, {"pronunciation": None, "prosody": None, "pitch": None}, overridden=True
    )
    failed_unpassed = attempt(
        3, pronunciation=100, prosody=100, pitch=100, evaluation_status="failed"
    )
    assert not session_can_advance(3, [failed_unpassed])
    failed_passed_without_override = attempt(3, evaluation_status="failed", passed=True)
    assert not session_can_advance(3, [failed_passed_without_override])
    overridden_failed = attempt(
        3, evaluation_status="failed", overridden=True, passed=True
    )
    assert session_can_advance(3, [overridden_failed])


def test_phase1_2_have_no_dsp_requirements_or_fabricated_scores() -> None:
    assert evaluate_phase(1, {})
    assert evaluate_phase(2, {})
    assert session_can_advance(1, [])
    assert session_can_advance(2, [])
    row = attempt(1)
    assert row.pronunciation_score is None
    assert row.prosody_score is None
    assert row.pitch_score is None


def test_override_passes_without_score_fabrication() -> None:
    overridden = attempt(3, evaluation_status="failed", passed=True, overridden=True)
    assert overridden.pronunciation_score is None
    assert overridden.prosody_score is None
    assert overridden.pitch_score is None
    assert evaluate_phase(3, {}, overridden=True)
    assert session_can_advance(3, [overridden])


def test_retries_do_not_mutate_history_and_latest_passed_is_selected() -> None:
    base = datetime.now(UTC)
    earlier_failed = attempt(
        3,
        pronunciation=20,
        prosody=20,
        pitch=20,
        attempt_number=1,
        created_at=base.isoformat(),
        attempt_id="1",
    )
    later_failed = attempt(
        3,
        pronunciation=30,
        prosody=30,
        pitch=30,
        attempt_number=2,
        created_at=(base + timedelta(seconds=1)).isoformat(),
        attempt_id="2",
    )
    latest_passed = attempt(
        3,
        pronunciation=90,
        prosody=90,
        pitch=90,
        passed=True,
        attempt_number=3,
        created_at=(base + timedelta(seconds=2)).isoformat(),
        attempt_id="3",
    )
    attempts = [earlier_failed, later_failed, latest_passed]
    snapshot = [item.model_copy(deep=True) for item in attempts]
    assert session_can_advance(3, attempts)
    assert attempts == snapshot
    summary = aggregate_session_summary(attempts)
    assert summary.final_pronunciation_score == 90  # phase3 only; no invented phases
    assert attempts == snapshot


def test_next_steps_tier_order_exact_messages_fallback_and_examples() -> None:
    assert next_steps(90, 90, 90) == GREAT_MASTERY_MESSAGE
    assert next_steps(86, 88, 92) == GREAT_MASTERY_MESSAGE
    # Exactly 85 for all is tier 1; any relevant score below 85 prevents it.
    assert next_steps(85, 85, 85) == GREAT_MASTERY_MESSAGE
    assert next_steps(85, 85, 84) == FALLBACK_MESSAGE
    # Tier 2 precedes tier 3 in contract order.
    assert next_steps(90, 90, 69.99) == PITCH_MESSAGE
    assert next_steps(90, 90, 70) == FALLBACK_MESSAGE
    assert next_steps(79.99, 90, 80) == PRACTICE_MESSAGE
    assert next_steps(90, 79.99, 80) == PRACTICE_MESSAGE
    assert next_steps(79.99, 90, 69) == PITCH_MESSAGE  # listed tier order
    assert next_steps(82, 82, 75) == FALLBACK_MESSAGE
    assert next_steps(100, 100, 100) == GREAT_MASTERY_MESSAGE
    assert next_steps(None, 90, 90) == INCOMPLETE_MESSAGE
    assert next_steps(90, None, 90) == INCOMPLETE_MESSAGE
    assert next_steps(90, 90, None) == INCOMPLETE_MESSAGE


def test_score_clamp_and_percentage_not_fractions() -> None:
    assert clamp_score(-5) == 0
    assert clamp_score(0) == 0
    assert clamp_score(50) == 50
    assert clamp_score(100) == 100
    assert clamp_score(150) == 100
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            clamp_score(bad)
