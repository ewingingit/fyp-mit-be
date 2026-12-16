"""Tests for the async phrase + synthesis-job API (FR-06/07/08).

The external DiffSinger workflow returns a synthesis job in ``awaiting_render``
state from ``POST /phrases``; audio is imported later via the synthesis-job
import endpoint.
"""

from __future__ import annotations

import numpy as np

from backend.app.constants import DEFAULT_QUESTION_PROMPT
from backend.app.services.audio_utils import encode_wav_bytes


def _sine_tone(
    duration_s: float = 0.6,
    sample_rate: int = 16_000,
    freq: float = 220.0,
) -> np.ndarray:
    t = np.arange(int(duration_s * sample_rate)) / float(sample_rate)
    return (0.5 * np.sin(2.0 * np.pi * freq * t)).astype(np.float64)


def _valid_wav() -> bytes:
    return encode_wav_bytes(_sine_tone(), 16_000)


def test_post_phrase_returns_202_awaiting_render_job(client) -> None:
    response = client.post("/api/v1/phrases", json={"text": "  I    want water "})
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["phrase_id"]
    assert body["job_id"]
    assert body["status"] == "awaiting_render"
    assert body["project_path"]
    assert body["audio_url"] is None
    assert body["duration_ms"] is None
    assert body["syllables"] is None
    assert body["error_code"] is None
    assert body["error_message"] is None


def test_post_phrase_normalizes_text_and_honors_question_prompt(client) -> None:
    first = client.post("/api/v1/phrases", json={"text": "  I    want water "})
    assert first.status_code == 202, first.text
    second = client.post(
        "/api/v1/phrases",
        json={"text": "Sleepy", "question_prompt": "  You are sleepy. What do you say?  "},
    )
    assert second.status_code == 202, second.text

    phrases = client.get("/api/v1/phrases").json()
    by_text = {phrase["text"]: phrase for phrase in phrases}
    assert by_text["I want water"]["question_prompt"] == DEFAULT_QUESTION_PROMPT
    assert len(by_text["I want water"]["syllables"]) == 4
    assert by_text["Sleepy"]["question_prompt"] == "You are sleepy. What do you say?"


def test_post_phrase_rejects_empty_text_and_bad_interval(client) -> None:
    assert client.post("/api/v1/phrases", json={"text": ""}).status_code == 422
    assert client.post("/api/v1/phrases", json={"text": "   "}).status_code == 422
    response = client.post("/api/v1/phrases", json={"text": "Sleepy", "interval_semitones": 4})
    assert response.status_code == 422, response.text


def test_post_phrase_503_when_voicebank_missing(client, monkeypatch) -> None:
    monkeypatch.delenv("OPENUTAU_SINGER", raising=False)
    response = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "SYNTHESIS_UNAVAILABLE"


def test_get_phrases_lists_created_phrases(client) -> None:
    client.post("/api/v1/phrases", json={"text": "Sleepy"})
    response = client.get("/api/v1/phrases")
    assert response.status_code == 200
    phrases = response.json()
    assert isinstance(phrases, list)
    assert any(phrase["text"] == "Sleepy" for phrase in phrases)


def test_get_reference_audio_unknown_phrase_returns_404(client) -> None:
    response = client.get("/api/v1/phrases/11111111-1111-4111-8111-111111111111/reference-audio")
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "PHRASE_NOT_FOUND"


def test_import_flow_completes_job_and_streams_audio(client) -> None:
    created = client.post("/api/v1/phrases", json={"text": "I want water"})
    assert created.status_code == 202, created.text
    job_id = created.json()["job_id"]
    phrase_id = created.json()["phrase_id"]

    response = client.post(
        f"/api/v1/synthesis-jobs/{job_id}/import",
        files={"file": ("ref.wav", _valid_wav(), "audio/wav")},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "completed"
    assert body["audio_url"].endswith("/ref_55bpm.wav")
    assert isinstance(body["syllables"], list) and body["syllables"]
    assert set(body["syllables"][0]) == {"syllable", "stressed", "pitch_hz"}
    assert body["duration_ms"] > 0

    audio = client.get(f"/api/v1/phrases/{phrase_id}/reference-audio")
    assert audio.status_code == 200
    assert str(audio.headers.get("content-type", "")).startswith("audio/wav")


def test_import_without_file_returns_404_wav_not_found(client) -> None:
    created = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    job_id = created.json()["job_id"]
    response = client.post(f"/api/v1/synthesis-jobs/{job_id}/import")
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "WAV_NOT_FOUND"


def test_import_invalid_wav_returns_422(client) -> None:
    created = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    job_id = created.json()["job_id"]
    response = client.post(
        f"/api/v1/synthesis-jobs/{job_id}/import",
        files={"file": ("bad.txt", b"not a wav at all", "text/plain")},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "WAV_INVALID"
