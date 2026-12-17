"""Tests for the pre-seeded phrase seeding (FR-06 external-render flow).

Seeding generates the OpenUTAU project, inserts the phrase row (no audio), and
records a synthesis job in ``awaiting_render`` state.
"""

from __future__ import annotations

from pathlib import Path

import backend.app.scripts.seed_premade_phrases as seed_module


class _FakeGenerator:
    def __init__(self, config: object) -> None:
        self.config = config

    def write(self, phrase: object, phrase_id: str) -> Path:
        return Path(f"phrase-{phrase_id}.ustx")


def test_required_seed_phrases_match_contract() -> None:
    assert [entry["text"] for entry in seed_module.REQUIRED_PHRASES] == ["I want water", "Sleepy"]
    assert seed_module.REQUIRED_PHRASES[0]["question_prompt"] == "You are thirsty. What do you say?"
    assert seed_module.REQUIRED_PHRASES[1]["question_prompt"] == "You are sleepy. What do you say?"


def test_seed_skips_when_existing(monkeypatch) -> None:
    monkeypatch.setattr(seed_module, "_find_existing_phrase_id", lambda text: "existing-id")
    inserted: list[object] = []
    jobs: list[object] = []
    monkeypatch.setattr(seed_module, "_insert_phrase", lambda **kwargs: inserted.append(kwargs))
    monkeypatch.setattr(seed_module, "create_job", lambda *args, **kwargs: jobs.append(kwargs))

    result = seed_module.seed_premade_phrase("Sleepy", "You are sleepy. What do you say?")

    assert result.status == "skipped"
    assert result.phrase_id == "existing-id"
    assert inserted == []
    assert jobs == []


def test_seed_inserts_phrase_and_creates_job(monkeypatch) -> None:
    monkeypatch.setenv("OPENUTAU_SINGER", "test-voicebank")
    monkeypatch.setattr(seed_module, "_find_existing_phrase_id", lambda text: None)

    inserted: list[dict] = []

    def _insert(**kwargs: object) -> dict:
        inserted.append(dict(kwargs))
        return {"id": kwargs["phrase_id"]}

    jobs: list[tuple] = []

    def _create_job(phrase_id: str, **kwargs: object) -> None:
        jobs.append((phrase_id, kwargs))

    monkeypatch.setattr(seed_module, "_insert_phrase", _insert)
    monkeypatch.setattr(seed_module, "create_job", _create_job)
    monkeypatch.setattr(seed_module, "OpenUtauProjectGenerator", _FakeGenerator)

    result = seed_module.seed_premade_phrase("Sleepy", "You are sleepy. What do you say?")

    assert result.status == "seeded"
    assert result.phrase_id
    assert inserted
    assert jobs
    assert jobs[0][0] == result.phrase_id
    assert jobs[0][1]["status"] == "awaiting_render"
    assert jobs[0][1]["project_path"]


def test_seed_fails_when_voicebank_missing(monkeypatch) -> None:
    monkeypatch.delenv("OPENUTAU_SINGER", raising=False)
    monkeypatch.setattr(seed_module, "_find_existing_phrase_id", lambda text: None)

    result = seed_module.seed_premade_phrase("Sleepy", "You are sleepy. What do you say?")

    assert result.status == "failed"
    assert result.error is not None
    assert "VOICEBANK_UNAVAILABLE" in result.error
