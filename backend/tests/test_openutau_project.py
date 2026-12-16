"""Tests for OpenUTAU USTX project generation (FR-04)."""

from __future__ import annotations

from pathlib import Path

from backend.app.services.openutau_project import (
    OpenUtauProjectGenerator,
    VoicebankConfig,
)
from backend.app.services.structured_phrase import build_structured_phrase


def _config(tmp_path: Path) -> VoicebankConfig:
    return VoicebankConfig(
        singer="test",
        phonemizer="en",
        renderer="DIFFSINGER",
        track_name="MIT",
        track_color="Blue",
        project_dir=str(tmp_path),
        audio_import_dir=str(tmp_path),
    )


def test_build_document_shape(tmp_path: Path) -> None:
    phrase = build_structured_phrase("I want water")
    doc = OpenUtauProjectGenerator(_config(tmp_path)).build_document(phrase)

    assert doc["ustx_version"] == "0.6"
    assert doc["resolution"] == 480
    assert doc["tempos"] == [{"position": 0, "bpm": 55}]

    track = doc["tracks"][0]
    assert track["singer"] == "test"
    assert track["renderer_settings"] == {"renderer": "DIFFSINGER"}

    notes = doc["voice_parts"][0]["notes"]
    assert len(notes) == 4
    for index, (note, syllable) in enumerate(zip(notes, phrase.syllables)):
        assert note["tone"] == syllable.midi_note
        assert note["lyric"] == syllable.text
        assert note["duration"] == 480
        assert note["position"] == index * 480


def test_generate_contains_version_and_renderer(tmp_path: Path) -> None:
    text = OpenUtauProjectGenerator(_config(tmp_path)).generate(
        build_structured_phrase("I want water")
    )
    assert "ustx_version" in text
    assert "DIFFSINGER" in text


def test_write_creates_project_file(tmp_path: Path) -> None:
    path = OpenUtauProjectGenerator(_config(tmp_path)).write(
        build_structured_phrase("I want water"), "some-id", str(tmp_path)
    )
    assert path == tmp_path / "phrase-some-id.ustx"
    assert path.is_file()
    assert "name:" in path.read_text()
