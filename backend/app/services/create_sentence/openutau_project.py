"""OpenUTAU project (USTX) generation (FR-04) and voicebank config (FR-05).

Translates a :class:`.structured_phrase.StructuredSynthesisPhrase` into a
renderable OpenUTAU USTX project (YAML 1.2).  The project carries one track and
one voice part whose notes reproduce the MIT two-pitch sequence: each syllable
is one note, its ``tone`` is the assigned MIDI note, and its ``duration`` spans
one beat at the reference tempo.

Lyrics are the orthographic syllable text; OpenUTAU's configured phonemizer
performs G2P using the selected DiffSinger voicebank.  Phoneme fields in the
structured representation are intentionally *not* baked into the project by
default, because voicebank phoneme inventories are voicebank-specific (11.2).

Configuration is read from the environment (see :func:`load_voicebank_config`);
the project workspace and WAV import directories are separate so generated
projects and exported audio never get associated with the wrong phrase.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..constants import (
    DEFAULT_AUDIO_IMPORT_DIR,
    DEFAULT_PROJECT_DIR,
    PROJECT_FILENAME_TEMPLATE,
    USTX_TICKS_PER_QUARTER,
    USTX_VERSION,
)
from .structured_phrase import StructuredSynthesisPhrase

_DEFAULT_SINGER: str = ""
_DEFAULT_PHONEMIZER: str = ""
_DEFAULT_RENDERER: str = "DIFFSINGER"
_DEFAULT_TRACK_NAME: str = "MIT Phrase"
_DEFAULT_TRACK_COLOR: str = "Blue"


class OpenUtauProjectError(RuntimeError):
    """Raised when an OpenUTAU project cannot be generated."""


@dataclass(frozen=True)
class VoicebankConfig:
    """Configured DiffSinger voicebank + synthesis workspace (FR-05)."""

    singer: str
    phonemizer: str
    renderer: str
    track_name: str
    track_color: str
    project_dir: str
    audio_import_dir: str

    @property
    def configured(self) -> bool:
        return bool(self.singer.strip())


def _env(name: str, default: str = "") -> str:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip() or default


def load_voicebank_config() -> VoicebankConfig:
    """Load the voicebank/workstation configuration from the environment."""

    return VoicebankConfig(
        singer=_env("OPENUTAU_SINGER", _DEFAULT_SINGER),
        phonemizer=_env("OPENUTAU_PHONEMIZER", _DEFAULT_PHONEMIZER),
        renderer=_env("OPENUTAU_RENDERER", _DEFAULT_RENDERER),
        track_name=_env("OPENUTAU_TRACK_NAME", _DEFAULT_TRACK_NAME),
        track_color=_env("OPENUTAU_TRACK_COLOR", _DEFAULT_TRACK_COLOR),
        project_dir=_env("OPENUTAU_PROJECT_DIR", DEFAULT_PROJECT_DIR),
        audio_import_dir=_env("OPENUTAU_AUDIO_IMPORT_DIR", DEFAULT_AUDIO_IMPORT_DIR),
    )


class OpenUtauProjectGenerator:
    """Generate USTX projects from structured synthesis phrases."""

    def __init__(self, config: VoicebankConfig | None = None) -> None:
        self.config = config or load_voicebank_config()

    def build_document(self, phrase: StructuredSynthesisPhrase) -> dict[str, Any]:
        """Return the USTX document as an ordered mapping (FR-04)."""

        if phrase.syllable_count == 0:
            raise OpenUtauProjectError("Cannot generate a project with no syllables.")

        beats = phrase.syllable_count
        total_ticks = beats * USTX_TICKS_PER_QUARTER
        notes: list[dict[str, Any]] = []
        for index, syllable in enumerate(phrase.syllables):
            notes.append(
                {
                    "position": index * USTX_TICKS_PER_QUARTER,
                    "duration": USTX_TICKS_PER_QUARTER,
                    "tone": int(syllable.midi_note),
                    "lyric": syllable.text,
                }
            )

        track: dict[str, Any] = {
            "singer": self.config.singer,
            "phonemizer": self.config.phonemizer,
            "renderer_settings": {"renderer": self.config.renderer},
            "track_name": self.config.track_name,
            "track_color": self.config.track_color,
            "mute": False,
            "solo": False,
            "volume": 0.0,
            "pan": 0.0,
            "voice_color_names": [],
        }

        return {
            "name": phrase.text or "MIT Phrase",
            "ustx_version": USTX_VERSION,
            "resolution": USTX_TICKS_PER_QUARTER,
            "time_signatures": [
                {"bar_position": 0, "beat_per_bar": 4, "beat_unit": 4},
            ],
            "tempos": [
                {"position": 0, "bpm": phrase.reference_bpm},
            ],
            "tracks": [track],
            "voice_parts": [
                {
                    "name": "New Part",
                    "track_no": 0,
                    "position": 0,
                    "notes": notes,
                }
            ],
            "wave_parts": [],
        }

    def generate(self, phrase: StructuredSynthesisPhrase) -> str:
        """Serialize the project to USTX YAML 1.2 text."""

        document = self.build_document(phrase)
        try:
            from ruamel.yaml import YAML
        except Exception as exc:  # pragma: no cover - dependency guard
            raise OpenUtauProjectError(
                "ruamel.yaml is required to generate OpenUTAU USTX projects."
            ) from exc

        yaml = YAML(typ="safe")
        yaml.default_flow_style = False
        buffer = io.StringIO()
        yaml.dump(document, buffer)
        return buffer.getvalue()

    def write(
        self,
        phrase: StructuredSynthesisPhrase,
        phrase_id: str,
        project_dir: str | Path | None = None,
    ) -> Path:
        """Write ``phrase-{phrase_id}.ustx`` into ``project_dir``; return its path."""

        path = project_path_for(phrase_id, project_dir or self.config.project_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.generate(phrase), encoding="utf-8")
        return path


def project_path_for(phrase_id: str, project_dir: str | Path | None = None) -> Path:
    """Return the canonical project path for a phrase (FR-06 step 2)."""

    directory = Path(project_dir or _env("OPENUTAU_PROJECT_DIR", DEFAULT_PROJECT_DIR))
    return directory / PROJECT_FILENAME_TEMPLATE.format(phrase_id=phrase_id)


def audio_import_path_for(phrase_id: str, audio_import_dir: str | Path | None = None) -> Path:
    """Return the canonical exported-WAV import path for a phrase (FR-06 step 6)."""

    from ..constants import AUDIO_IMPORT_FILENAME_TEMPLATE

    directory = Path(audio_import_dir or _env("OPENUTAU_AUDIO_IMPORT_DIR", DEFAULT_AUDIO_IMPORT_DIR))
    return directory / AUDIO_IMPORT_FILENAME_TEMPLATE.format(phrase_id=phrase_id)
