"""SoulX-Singer metadata builders (pure, CPU-only, no GPU/torch).

This package builds the SoulX ``metadata`` JSON consumed by the GPU sidecar
(see ``docs/soul-singerX.md`` sections 3.1 and 5).  It lives safely in the
backend's Python 3.12 venv: no I/O, no torch, no GPU code.

Modules:

- :mod:`.phonemes` -- ARPAbet -> per-syllable ``en_`` phoneme strings.
- :mod:`.score` -- one-segment SoulX metadata dict (durations, pitch, F0).
- :mod:`.renderer` -- renderer seam / sidecar client (sibling worker).
"""

from __future__ import annotations

from .phonemes import (
    PhonemeError,
    build_syllable_phonemes,
    syllable_phoneme_units,
    word_phoneme_syllables,
)
from .score import (
    FRAMES_PER_SECOND,
    SOULX_HOP_SIZE,
    SOULX_SAMPLE_RATE_HZ,
    build_soulx_metadata,
    midi_from_hz,
)

__all__ = [
    "FRAMES_PER_SECOND",
    "PhonemeError",
    "SOULX_HOP_SIZE",
    "SOULX_SAMPLE_RATE_HZ",
    "build_soulx_metadata",
    "build_syllable_phonemes",
    "midi_from_hz",
    "syllable_phoneme_units",
    "word_phoneme_syllables",
]
