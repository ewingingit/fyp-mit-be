"""Pure SoulX-Singer score / metadata builder.

Builds the single-segment SoulX metadata JSON (``docs/soul-singerX.md`` sections
3.1 and 5) from a :class:`SyllablePlan` plus :class:`PitchTargets`.  This module
is pure (stdlib only, no I/O, no torch, no GPU) and fully unit-testable without
a GPU.

Layout contract (non-negotiable):

- One syllable occupies one beat; syllable onsets sit on the ``bpm`` grid.
- Mid-word syllable transitions use ``fill_ratio = 1.0`` with **no** ``<SP>``
  unit between them (continuous legato).
- Word/phrase boundaries and the trailing pad use ``fill_ratio`` (0.92-0.95)
  followed by a ``<SP>`` gap of ``(1 - fill_ratio) * beat_s``, so the total
  duration stays exactly ``N * beat_s`` (``time == [0, N * beat_ms]``).
- ``duration`` / ``text`` / ``phoneme`` / ``note_pitch`` / ``note_type`` are
  parallel space-separated lists (one token per unit) and always have identical
  token counts; the parsed ``duration`` tokens sum exactly to ``N * beat_s``.
- ``<SP>``: ``note_pitch=0``, ``note_type=1``, ``f0=0.0``.
  Syllable (and optional onset pre-unit): ``note_type=2``.
- ``f0`` is a 50 fps contour (``SOULX_SAMPLE_RATE_HZ / SOULX_HOP_SIZE``): each
  voiced syllable keeps its middle >= 70% strictly flat at ``target_hz`` with a
  40-80 ms (2-4 frame) cosine/S-curve glide from the previous syllable's
  ``target_hz`` at the transition; ``<SP>`` and unvoiced onset pre-units emit
  ``0.0`` frames.

Per-syllable ``target_hz = f0_for_stress(segment.stress, low_hz, high_hz)``;
stress digits carried inside the phoneme tokens are pronunciation data only and
never drive pitch here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...core.constants import BPM, LEGATO_FILL_RATIO, T_BEAT_MS, beat_ms_for_bpm
from ..create_sentence.syllable_stress import f0_for_stress
from .phonemes import PhonemeError, group_plan_syllables, syllable_phoneme_units

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..create_sentence.syllable_stress import SyllablePlan
    from ..vocal_calibration.comfortable_pitch import PitchTargets

SOULX_SAMPLE_RATE_HZ: int = 24_000
"""SoulX-Singer emits mono WAV at 24 kHz."""

SOULX_HOP_SIZE: int = 480
"""20 ms hop -> 50 frames per second."""

FRAMES_PER_SECOND: float = float(SOULX_SAMPLE_RATE_HZ) / float(SOULX_HOP_SIZE)
"""F0 contour frame rate (50.0 fps)."""

_ONSET_UNIT_MS: float = 80.0
"""Default duration for an isolated onset-consonant pre-unit (ms)."""


@dataclass
class _Unit:
    """One metadata unit (a syllable part, an onset pre-unit, or a ``<SP>``)."""

    text: str
    phoneme: str
    duration_s: float
    note_pitch: int
    note_type: int
    target_hz: float | None  # None => unvoiced (<SP> or onset pre-unit)


def midi_from_hz(hz: float) -> int:
    """Nearest MIDI note number for ``hz``: ``round(69 + 12 * log2(hz / 440))``."""
    return int(round(69.0 + 12.0 * math.log2(float(hz) / 440.0)))


def _sp_unit(duration_s: float) -> _Unit:
    return _Unit("<SP>", "<SP>", duration_s, 0, 1, None)


def _onset_unit(text: str, phoneme: str, duration_s: float, midi: int) -> _Unit:
    return _Unit(text, phoneme, duration_s, midi, 2, None)


def _vowel_unit(
    text: str, phoneme: str, duration_s: float, midi: int, target_hz: float
) -> _Unit:
    return _Unit(text, phoneme, duration_s, midi, 2, target_hz)


def build_soulx_metadata(
    plan: "SyllablePlan",
    pitch_targets: "PitchTargets",
    bpm: float = BPM,
    *,
    fill_ratio: float = LEGATO_FILL_RATIO,
    control: str = "melody",
    glide_ms: float = 60.0,
    split_onset: bool = False,
) -> dict:
    """Return one SoulX metadata segment for ``plan`` at ``pitch_targets``.

    ``control`` is reserved for the sidecar (``"melody"`` / ``"score"``); the
    metadata shape is identical for both, so it does not alter the returned dict.
    """
    _ = control  # reserved; score mode reuses the identical metadata.

    beat_ms = T_BEAT_MS if float(bpm) == float(BPM) else beat_ms_for_bpm(bpm)
    beat_s = beat_ms / 1000.0

    segments = list(plan.syllables)
    n = len(segments)
    if n == 0:
        raise ValueError("cannot build SoulX metadata for an empty phrase")
    if not (0.0 < float(fill_ratio) <= 1.0):
        raise ValueError("fill_ratio must be in (0, 1]")

    low_hz = float(pitch_targets.low_hz)
    high_hz = float(pitch_targets.high_hz)

    per_syllable_units = syllable_phoneme_units(plan, split_onset=split_onset)
    if len(per_syllable_units) != n:
        raise PhonemeError(
            f"phoneme syllables {len(per_syllable_units)} != plan syllables {n}"
        )

    # Word-boundary map, using the SAME grouping phonemes.py uses, so phoneme
    # alignment and legato boundary detection can never disagree.
    last_index_of_group: dict[int, int] = {}
    index = 0
    for _word, group_segments in group_plan_syllables(plan):
        last = index + len(group_segments) - 1
        for _ in group_segments:
            last_index_of_group[index] = last
            index += 1

    glide_frames = int(round(float(glide_ms) / 20.0))
    glide_frames = max(2, min(4, glide_frames))

    # ``time[1]`` is exactly N * beat_ms (contract: [0, N * beat_ms]); no rounding
    # here so ``time[1] / 1000 == N * beat_s`` holds in float exactly.
    total_ms = float(n) * float(beat_ms)
    total_s = total_ms / 1000.0
    gap_s = (1.0 - float(fill_ratio)) * beat_s

    units: list[_Unit] = []
    for i, segment in enumerate(segments):
        target_hz = f0_for_stress(segment.stress, low_hz=low_hz, high_hz=high_hz)
        midi = midi_from_hz(target_hz)
        phonemes = per_syllable_units[i]
        boundary = i == last_index_of_group[i]
        fill = 1.0 if not boundary else float(fill_ratio)
        syllable_duration = fill * beat_s

        if len(phonemes) == 1:
            units.append(
                _vowel_unit(segment.text, phonemes[0], syllable_duration, midi, target_hz)
            )
        else:
            # Isolated unvoiced/plosive onset pre-unit, then the voiced nucleus.
            onset_s = min(_ONSET_UNIT_MS / 1000.0, syllable_duration * 0.5)
            vowel_s = syllable_duration - onset_s
            units.append(_onset_unit(segment.text, phonemes[0], onset_s, midi))
            units.append(_vowel_unit(segment.text, phonemes[1], vowel_s, midi, target_hz))

        if boundary and gap_s > 0.0:
            units.append(_sp_unit(gap_s))

    # F0 contour (50 fps).  <SP>/onset pre-units emit 0.0; voiced units glide
    # from the previous syllable's target into this one, then stay flat.
    f0: list[float] = []
    previous_target: float | None = None
    for unit in units:
        frames = max(1, round(unit.duration_s * FRAMES_PER_SECOND))
        if unit.target_hz is None:
            f0.extend([0.0] * frames)
            continue

        target = unit.target_hz
        # Keep at least 70% of frames strictly flat (verifier-safe steady core).
        flat_min = int(math.ceil(frames * 0.7))
        glide = min(glide_frames, max(0, frames - flat_min))
        if glide <= 0:
            f0.extend([target] * frames)
        else:
            start = previous_target if previous_target is not None else target
            for k in range(glide):
                frac = k / float(glide - 1) if glide > 1 else 1.0
                smooth = 0.5 - 0.5 * math.cos(math.pi * frac)
                f0.append(start + (target - start) * smooth)
            f0.extend([target] * (frames - glide))
        previous_target = target

    # Emit 4-decimal duration tokens (matching docs section 5.1) but force the
    # LAST token to carry the exact residual so the parsed sum equals total_s
    # (== time[1] / 1000) in float, for every BPM.  When a clean 4-decimal token
    # already sums exactly (55 / 75 BPM), it is kept; otherwise the residual is
    # emitted at full precision so the "durations sum to N * beat_s" invariant
    # holds exactly (45 BPM, etc.).
    unit_durations = [unit.duration_s for unit in units]
    duration_tokens: list[str] = []
    running = 0.0
    for j, value in enumerate(unit_durations):
        if j == len(unit_durations) - 1:
            residual = total_s - running
            clean = f"{residual:.4f}"
            duration_tokens.append(clean if running + float(clean) == total_s else repr(residual))
        else:
            token = f"{value:.4f}"
            duration_tokens.append(token)
            running += float(token)

    return {
        "index": f"mit_{n}syl_{int(bpm)}bpm",
        "language": "English",
        "time": [0, total_ms],
        "duration": " ".join(duration_tokens),
        "text": " ".join(unit.text for unit in units),
        "phoneme": " ".join(unit.phoneme for unit in units),
        "note_pitch": " ".join(str(unit.note_pitch) for unit in units),
        "note_type": " ".join(str(unit.note_type) for unit in units),
        "f0": " ".join(f"{value:.1f}" for value in f0),
    }


__all__ = [
    "FRAMES_PER_SECOND",
    "SOULX_HOP_SIZE",
    "SOULX_SAMPLE_RATE_HZ",
    "build_soulx_metadata",
    "midi_from_hz",
]
