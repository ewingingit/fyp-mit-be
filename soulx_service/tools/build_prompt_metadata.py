#!/usr/bin/env python3
"""Build a SoulX ``prompt.json`` from a known-script dry clinician WAV.

Standalone tool for the sidecar Python 3.10 environment. It does **not** import
any backend app code and does **not** touch the GPU.

It turns a 24 kHz mono clinician clip plus its known script into a single
SoulX metadata segment (see docs/soul-singerX.md section 3.1 / 6.2):

  - ``phoneme``: CMU (preferred) / g2p-en fallback ARPAbet, split into syllables
    at vowel nuclei and formatted as ``en_`` + hyphen-joined tokens (keeping CMU
    stress digits).
  - ``duration``: word durations from energy/VAD segmentation of the WAV; gaps
    between words (and leading/trailing silence) become ``<SP>`` units so the
    durations sum to the WAV length.
  - ``f0``: per-frame contour from ``librosa.pyin`` at ``hop=480`` @ 24 kHz
    (50 fps), ``0.0`` on unvoiced frames.
  - ``note_pitch``: nearest-MIDI per word unit (median of voiced frames);
    ``0`` for ``<SP>``.
  - ``note_type``: ``2`` for word units, ``1`` for ``<SP>``.

Usage (from the sidecar env):

    python tools/build_prompt_metadata.py \\
        --wav prompts/clinician_mid/prompt.wav \\
        --text "I want water" \\
        --index clinician_mid \\
        --out prompts/clinician_mid/prompt.json

Dependencies: soundfile, numpy, librosa, cmudict, g2p-en.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SAMPLE_RATE = 24000
HOP = 480  # 20 ms frames -> 50 fps

# ARPAbet vowel phonemes (stress digits stripped before matching).
VOWELS = {
    "AA", "AE", "AH", "AO", "AW", "AY",
    "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
}


# --------------------------------------------------------------------------- #
# Phonemization (CMU preferred, g2p-en fallback), mirroring docs section 5.2
# --------------------------------------------------------------------------- #
def _is_vowel_token(token: str) -> bool:
    return token.rstrip("012") in VOWELS


def _split_syllables(tokens: List[str]) -> List[List[str]]:
    """Split an ARPAbet sequence into syllables at vowel nuclei (maximal onset)."""
    vowel_idx = [i for i, t in enumerate(tokens) if _is_vowel_token(t)]
    if not vowel_idx:
        return [tokens] if tokens else []

    syllables: List[List[str]] = []
    # First syllable: leading consonants + first vowel.
    first_v = vowel_idx[0]
    syllables.append(tokens[0 : first_v + 1])
    # Middle syllables: consonants since the previous vowel (onset) + this vowel.
    for k in range(1, len(vowel_idx)):
        prev_v = vowel_idx[k - 1]
        this_v = vowel_idx[k]
        syllables.append(tokens[prev_v + 1 : this_v + 1])
    # Trailing consonants close the final syllable.
    last_v = vowel_idx[-1]
    if last_v + 1 < len(tokens):
        syllables[-1].extend(tokens[last_v + 1 :])
    return syllables


def _pick_cmu_pron(word: str, cmu: Dict[str, List[List[str]]]) -> Optional[List[str]]:
    """Return the CMU pronunciation for a word, preferring a variant whose vowel
    count matches the letter syllable count (a coarse heuristic, mirroring the
    backend's variant-choice rule)."""
    word_key = word.lower()
    variants = cmu.get(word_key)
    if not variants:
        return None
    if len(variants) == 1:
        return list(variants[0])

    # Estimate letter syllable count from vowel *groups* in the grapheme.
    import re

    grapheme_groups = re.findall(r"[aeiouy]+", word_key)
    target = len(grapheme_groups) or 1

    def vowel_count(tokens: List[str]) -> int:
        return sum(1 for t in tokens if _is_vowel_token(t))

    best = min(variants, key=lambda v: abs(vowel_count(list(v)) - target))
    return list(best)


def phonemize(
    text: str,
    cmu: Dict[str, List[List[str]]],
    g2p,
) -> List[Dict[str, Any]]:
    """Return a list of word dicts: {word, tokens, syllables}.

    ``tokens`` is the full-word ARPAbet sequence; ``syllables`` is the list of
    syllable token groups (for the --split-syllables mode).
    """
    words: List[Dict[str, Any]] = []
    for raw_word in text.split():
        word = "".join(ch for ch in raw_word if ch.isalpha())
        if not word:
            continue

        tokens = _pick_cmu_pron(word, cmu)
        source = "cmu"
        if tokens is None:
            try:
                tokens = [p for p in g2p(word) if p not in (" ", "") or True]
                tokens = [p for p in g2p(word) if p.strip()]
                source = "g2p"
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"No pronunciation for word {word!r} (CMU miss + g2p-en failed: {exc})"
                ) from exc

        syllables = _split_syllables(tokens)
        words.append({"word": word, "tokens": tokens, "syllables": syllables, "source": source})
    return words


# --------------------------------------------------------------------------- #
# Duration estimation (energy/VAD segmentation)
# --------------------------------------------------------------------------- #
def _detect_word_intervals_ms(y: np.ndarray, top_db: float) -> List[Tuple[float, float]]:
    import librosa

    intervals = librosa.effects.split(
        y,
        top_db=top_db,
        hop_length=HOP,
        frame_length=int(SAMPLE_RATE * 0.04),
    )
    sr = SAMPLE_RATE
    return [(float(s) / sr * 1000.0, float(e) / sr * 1000.0) for s, e in intervals]


def _assign_word_times(
    y: np.ndarray,
    words: List[Dict[str, Any]],
    top_db: float,
) -> List[Tuple[float, float]]:
    """Map each word to a (start_ms, end_ms) span.

    When the VAD interval count matches the word count, each word takes one
    interval. Otherwise we fall back to distributing the total voiced duration
    proportionally to each word's phoneme length (with a warning).
    """
    intervals = _detect_word_intervals_ms(y, top_db)
    n_words = len(words)
    n_int = len(intervals)

    if n_words == 0:
        return []

    if n_int == n_words:
        return intervals

    warnings.warn(
        f"VAD found {n_int} voiced intervals for {n_words} words; "
        f"falling back to proportional duration split (top_db={top_db})."
    )

    if intervals:
        total_voiced_ms = sum(e - s for s, e in intervals)
    else:
        total_voiced_ms = len(y) / SAMPLE_RATE * 1000.0

    weights = np.array([max(1, len(w["tokens"])) for w in words], dtype=np.float64)
    weights /= weights.sum()

    start = intervals[0][0] if intervals else 0.0
    times: List[Tuple[float, float]] = []
    cursor = start
    for w, weight in zip(words, weights):
        dur = total_voiced_ms * weight
        times.append((cursor, cursor + dur))
        cursor += dur
    return times


# --------------------------------------------------------------------------- #
# F0 contour
# --------------------------------------------------------------------------- #
def _f0_contour(y: np.ndarray, total_frames: int) -> List[float]:
    import librosa

    fmin = librosa.note_to_hz("C2")  # ~65.4 Hz
    fmax = librosa.note_to_hz("C7")
    f0, voiced_flag, _ = librosa.pyin(
        y,
        fmin=fmin,
        fmax=fmax,
        sr=SAMPLE_RATE,
        frame_length=2048,
        hop_length=HOP,
    )
    f0 = np.nan_to_num(f0, nan=0.0)
    voiced_flag = voiced_flag.astype(bool)
    contour = [round(float(f), 1) if v else 0.0 for f, v in zip(f0, voiced_flag)]

    # Pad/truncate to the exact frame count of the segment.
    if len(contour) < total_frames:
        contour.extend([0.0] * (total_frames - len(contour)))
    return contour[:total_frames]


def _hz_to_midi(hz: float) -> int:
    return int(round(69 + 12 * math.log2(hz / 440.0)))


# --------------------------------------------------------------------------- #
# Segment builder
# --------------------------------------------------------------------------- #
def build_segment(
    y: np.ndarray,
    words: List[Dict[str, Any]],
    index: str,
    *,
    split_syllables: bool = False,
    top_db: float = 30.0,
) -> Dict[str, Any]:
    total_ms = round(len(y) / SAMPLE_RATE * 1000.0)
    total_frames = int(round(total_ms / 1000.0 * SAMPLE_RATE / HOP))

    contour = _f0_contour(y, total_frames)
    word_times = _assign_word_times(y, words, top_db)

    # Build the unit sequence, interleaving <SP> gaps so durations sum to total_ms.
    units: List[Dict[str, Any]] = []  # each: {text, phoneme, duration_ms, note_pitch, note_type}
    cursor = 0.0

    def add_sp(end_ms: float) -> None:
        nonlocal cursor
        if end_ms > cursor:
            units.append(
                {
                    "text": "<SP>",
                    "phoneme": "<SP>",
                    "duration_ms": end_ms - cursor,
                    "note_pitch": 0,
                    "note_type": 1,
                }
            )
            cursor = end_ms

    for word, (w_start, w_end) in zip(words, word_times):
        add_sp(w_start)
        span_frames = contour[int(w_start / 20.0) : int(w_end / 20.0) + 1]
        voiced = [f for f in span_frames if f > 0.0]
        median_hz = float(np.median(voiced)) if voiced else None
        midi = _hz_to_midi(median_hz) if median_hz else 0

        if split_syllables:
            for syll in word["syllables"]:
                units.append(
                    {
                        "text": word["word"],
                        "phoneme": "en_" + "-".join(syll),
                        "duration_ms": w_end - w_start,
                        "note_pitch": midi,
                        "note_type": 2,
                    }
                )
        else:
            units.append(
                {
                    "text": word["word"],
                    "phoneme": "en_" + "-".join(word["tokens"]),
                    "duration_ms": w_end - w_start,
                    "note_pitch": midi,
                    "note_type": 2,
                }
            )
        cursor = w_end

    # Trailing silence.
    add_sp(total_ms)

    # Force the durations to sum exactly to total_ms (rounding correction on the
    # last unit).
    current_sum = sum(u["duration_ms"] for u in units)
    if units and abs(current_sum - total_ms) > 1e-3:
        units[-1]["duration_ms"] += total_ms - current_sum

    # SoulX metadata durations are in seconds (upstream DataProcessor multiplies
    # them by sample_rate / hop_size to get the mel-frame count).
    duration = " ".join(f"{u['duration_ms'] / 1000.0:.4f}" for u in units)
    text = " ".join(u["text"] for u in units)
    phoneme = " ".join(u["phoneme"] for u in units)
    note_pitch = " ".join(str(u["note_pitch"]) for u in units)
    note_type = " ".join(str(u["note_type"]) for u in units)

    return {
        "index": index,
        "language": "English",
        "time": [0, total_ms],
        "duration": duration,
        "text": text,
        "phoneme": phoneme,
        "note_pitch": note_pitch,
        "note_type": note_type,
        "f0": " ".join(f"{f:.1f}" for f in contour),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", required=True, help="Path to a 24 kHz mono clinician WAV.")
    parser.add_argument("--text", required=True, help="Known script, e.g. 'I want water'.")
    parser.add_argument("--index", default="prompt", help="Segment index (prompt_id).")
    parser.add_argument("--out", required=True, help="Output prompt.json path.")
    parser.add_argument("--split-syllables", action="store_true",
                        help="Emit one unit per syllable instead of per word.")
    parser.add_argument("--top-db", type=float, default=30.0,
                        help="VAD threshold in dB below peak (default 30).")
    args = parser.parse_args(argv)

    import soundfile as sf
    import librosa

    # Load as 24 kHz mono.
    y, sr = librosa.load(args.wav, sr=SAMPLE_RATE, mono=True)
    if sr != SAMPLE_RATE:
        warnings.warn(f"Resampled {sr} -> {SAMPLE_RATE} Hz (expected a 24 kHz source).")
    y = y.astype(np.float32)

    try:
        import cmudict

        cmu = cmudict.dict()
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"cmudict unavailable: {exc}. Install: pip install cmudict") from exc

    try:
        from g2p_en import G2p

        g2p = G2p()
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"g2p-en unavailable: {exc}. Install: pip install g2p-en") from exc

    words = phonemize(args.text, cmu, g2p)
    if not words:
        raise SystemExit("No words parsed from --text.")

    segment = build_segment(
        y,
        words,
        args.index,
        split_syllables=args.split_syllables,
        top_db=args.top_db,
    )

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump([segment], fh, ensure_ascii=False, indent=2)

    print(f"Wrote {args.out}")
    print(f"  words: {len(words)}  units: {len(segment['duration'].split())}")
    print(f"  time:  {segment['time']}  f0 frames: {len(segment['f0'].split())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
