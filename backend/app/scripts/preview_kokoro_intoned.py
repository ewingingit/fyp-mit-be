"""Manual Kokoro intoned-synthesis preview (writes WAVs, does nothing else).

Renders the FR-PHR-03 intoned reference audio for a handful of phrases so the
55 BPM two-note pitch contour can be auditioned locally.  The script only writes
WAV files into a temporary output directory: it never uploads to Supabase,
never inserts database rows, and never writes into the repository.

Real Kokoro inference is required, so this is a manual developer tool and not
part of the pytest suite.  Run from the repository root::

    python -m backend.app.scripts.preview_kokoro_intoned --text "I want water"

or from ``backend/``::

    python -m app.scripts.preview_kokoro_intoned
"""

from __future__ import annotations

import argparse
import re
import tempfile
from pathlib import Path

from ..services.intoned_synthesis.intoned_synthesis import IntonedSynthesisService
from ..services.create_sentence.syllable_stress import SyllableStressService
from ..services.tts_base.tts_base import KokoroTts
from ..services.vocal_calibration.comfortable_pitch import pitch_targets_from_f0

DEFAULT_TEXTS: tuple[str, ...] = ("I want water", "Sleepy", "I want some water")
PREVIEW_PHRASE_ID: str = "00000000-0000-4000-8000-000000000000"


def _sanitize_filename(text: str) -> str:
    """Convert phrase text into a filesystem-safe lowercase slug."""

    slug = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return slug or "phrase"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render Kokoro intoned preview WAVs into a temporary directory.",
    )
    parser.add_argument(
        "--text",
        action="append",
        metavar="TEXT",
        help=(
            "Phrase to render (repeatable). Defaults to: "
            + ", ".join(repr(text) for text in DEFAULT_TEXTS)
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "mit-kokoro-preview",
        help="Directory for the preview WAV files (default: %(default)s).",
    )
    parser.add_argument(
        "--comfortable-f0-hz",
        type=float,
        default=None,
        help=(
            "Optional comfortable F0 (Hz); when set, preview uses calibrated "
            "low=comfortable-F0 / high=+3 st targets instead of the 130.8/155.6 defaults."
        ),
    )
    parser.add_argument(
        "--bpm",
        type=float,
        action="append",
        metavar="BPM",
        help="Tempo(s) to render (repeatable). Default: 55. Try 45/55/75 for A/B.",
    )
    parser.add_argument(
        "--calibration-matrix",
        action="store_true",
        help=(
            "Render each text at low/mid/high calibrations (100/130.8/170/240 Hz) "
            "across the requested BPMs (default just 55)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    texts = list(args.text) if args.text else list(DEFAULT_TEXTS)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    service = IntonedSynthesisService(
        tts=KokoroTts(),
        stress_service=SyllableStressService(),
    )
    bpms: list[float] = list(args.bpm) if args.bpm else [55.0]
    f0_values: list[float | None] = (
        [100.0, 130.8, 170.0, 240.0] if args.calibration_matrix else [args.comfortable_f0_hz]
    )

    index = 0
    for bpm in bpms:
        for f0_hz in f0_values:
            pitch_targets = pitch_targets_from_f0(f0_hz) if f0_hz else None
            for text in texts:
                audio = service.synthesize(
                    text,
                    PREVIEW_PHRASE_ID,
                    pitch_targets=pitch_targets,
                    bpm=float(bpm),
                )
                suffix = f"_bpm{int(bpm)}" + (f"_f0{int(f0_hz)}" if f0_hz else "")
                output_path = output_dir / f"{index:02d}_{_sanitize_filename(text)}{suffix}.wav"
                output_path.write_bytes(audio.wav_bytes)
                index += 1

                syllables = [segment.text for segment in audio.plan.syllables]
                print(f"text: {text} bpm={bpm} f0={f0_hz} voice={audio.kokoro_voice}")
                print(f"  syllables: {syllables} ({len(syllables)})")
                print(f"  syllable_onsets_ms: {audio.syllable_onsets_ms}")
                print(f"  reference_f0_hz: {audio.reference_f0_hz}")
                print(f"  duration_seconds: {audio.duration_seconds:.3f}")
                print(f"  output: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
