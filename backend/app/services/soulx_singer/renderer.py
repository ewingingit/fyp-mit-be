"""SoulX-Singer renderer seam: protocol, HTTP sidecar client, and fake.

This module owns the *renderer* half of the SoulX integration.  It deliberately
does NOT import :mod:`.intoned_synthesis` at module scope (that module wires this
renderer in, so importing it here would create a circular import).  Instead it
defines its own error types (:class:`SoulXRenderError`,
:class:`SoulXDependencyError`) that the caller maps onto its existing
``SynthesisError`` (500) / ``SynthesisDependencyError`` (503) surface.

Public surface
==============

- :data:`SOULX_SAMPLE_RATE_HZ` (24 kHz) — SoulX's native output rate.
- :class:`IntonedRenderer` — protocol for the renderer seam.
- :class:`HttpSoulXRenderer` — stdlib-``urllib`` client for the GPU sidecar.
- :class:`FakeSoulXRenderer` — deterministic, GPU-free 24 kHz synthetic renderer
  whose per-syllable F0 tracks the metadata targets closely enough to pass the
  existing ``verify_rendered_phrase()`` gate after 24k->16k resampling and
  ``fit_exact_beats``.
- :func:`select_soulx_prompt` — pitch-tiered clinician-prompt auto-selection.
- :func:`derive_deterministic_seed` — reproducible A/B render seeding.
- :func:`get_intoned_renderer` — env-driven factory (``SOULX_ENDPOINT``,
  ``SOULX_TIMEOUT_S``).

The HTTP client uses only stdlib (``urllib.request``); ``httpx``/``requests``
are not backend dependencies and must not be added here.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
import urllib.error
import urllib.request
from typing import Protocol

import numpy as np

from ..create_sentence.audio_utils import decode_wav_bytes
from ..vocal_calibration.comfortable_pitch import PitchTargets

logger = logging.getLogger(__name__)

SOULX_SAMPLE_RATE_HZ: int = 24_000
"""SoulX-Singer emits mono WAV at 24 kHz (hop_size 480 == 20 ms frames)."""

_SILENCE_ABS_FLOOR: float = 1e-4
"""Absolute floor below which audio is treated as silence."""

PROMPT_F0_TIERS: dict[str, float] = {
    "clinician_low": 90.8,
    "clinician_mid": 130.2,
    "clinician_high": 221.2,
}
"""Pitch-tiered clinician prompts: mean voiced-frame F0 per tier (Hz), measured
from each prompt's ``prompt.json`` ``f0`` contour."""

_DEFAULT_ENDPOINT: str = "http://127.0.0.1:8010"
_DEFAULT_TIMEOUT_S: float = 120.0


class SoulXRenderError(RuntimeError):
    """Bad SoulX audio/output; the caller maps this to a 500 synthesis failure."""


class SoulXDependencyError(SoulXRenderError):
    """SoulX sidecar unavailable/down; the caller maps this to a 503 dependency error."""


class IntonedRenderer(Protocol):
    """Renderer seam swapped in behind ``IntonedSynthesisService``."""

    def render(
        self,
        metadata: dict,
        *,
        prompt_id: str,
        control: str,
        seed: int,
        cfg: float,
    ) -> np.ndarray:
        """Render one phrase; returns 24 kHz mono float64 samples."""
        ...


def _midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


class HttpSoulXRenderer:
    """Talk to the local SoulX GPU sidecar over HTTP (stdlib ``urllib`` only)."""

    def __init__(self, endpoint: str | None = None, timeout_s: float | None = None) -> None:
        raw_endpoint = (endpoint or "").strip()
        self.endpoint = raw_endpoint.rstrip("/") or _DEFAULT_ENDPOINT
        self.timeout_s = float(timeout_s) if timeout_s is not None else _DEFAULT_TIMEOUT_S

    def render(
        self,
        metadata: dict,
        *,
        prompt_id: str,
        control: str,
        seed: int,
        cfg: float,
    ) -> np.ndarray:
        url = f"{self.endpoint}/v1/synthesize"
        payload = json.dumps(
            {
                "prompt_id": prompt_id,
                "control": control,
                "seed": int(seed),
                "cfg": float(cfg),
                "segments": [metadata],
            },
            separators=(",", ":"),
        ).encode("utf-8")

        request = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                wav_bytes = response.read()
        except urllib.error.HTTPError as exc:
            latency = time.perf_counter() - started
            logger.error(
                "soulx render HTTP %s prompt=%s control=%s cfg=%s seed=%s latency=%.3fs",
                exc.code,
                prompt_id,
                control,
                cfg,
                seed,
                latency,
            )
            if exc.code == 503:
                raise SoulXDependencyError(
                    f"SoulX sidecar returned {exc.code} (busy/model not ready)."
                ) from exc
            if exc.code == 404:
                raise SoulXRenderError(
                    f"SoulX sidecar rejected prompt_id {prompt_id!r} (404)."
                ) from exc
            raise SoulXRenderError(f"SoulX sidecar returned HTTP {exc.code}.") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            latency = time.perf_counter() - started
            logger.error(
                "soulx render unavailable prompt=%s control=%s cfg=%s seed=%s latency=%.3fs error=%s",
                prompt_id,
                control,
                cfg,
                seed,
                latency,
                exc,
            )
            raise SoulXDependencyError(
                "SoulX sidecar unreachable or timed out; is the GPU sidecar running?"
            ) from exc

        latency = time.perf_counter() - started

        samples, sample_rate = decode_wav_bytes(wav_bytes)
        if sample_rate != SOULX_SAMPLE_RATE_HZ:
            raise SoulXRenderError(
                f"SoulX returned {sample_rate} Hz audio; expected {SOULX_SAMPLE_RATE_HZ} Hz."
            )
        samples = np.asarray(samples, dtype=np.float64).reshape(-1)
        if samples.size == 0:
            raise SoulXRenderError("SoulX returned an empty WAV.")
        if not np.all(np.isfinite(samples)):
            raise SoulXRenderError("SoulX returned non-finite audio samples.")
        if float(np.max(np.abs(samples))) <= _SILENCE_ABS_FLOOR:
            raise SoulXRenderError("SoulX returned silence, not rendered speech.")

        logger.info(
            "soulx render ok engine=soulx prompt=%s control=%s cfg=%s seed=%s latency=%.3fs",
            prompt_id,
            control,
            cfg,
            seed,
            latency,
        )
        return samples


class FakeSoulXRenderer:
    """Deterministic 24 kHz synthetic renderer for tests and offline previews.

    Emits 24 kHz harmonic vowel-like syllables whose per-syllable F0 tracks
    the metadata's
    exact target frequencies (read from the ``f0`` contour's flat middle, falling
    back to ``note_pitch``), so the output passes ``verify_rendered_phrase()``
    after the normal 24k->16k resample + ``fit_exact_beats`` pipeline.
    """

    def render(
        self,
        metadata: dict,
        *,
        prompt_id: str,
        control: str,
        seed: int,
        cfg: float,
    ) -> np.ndarray:
        del prompt_id, control, cfg  # synthetic renderer ignores these

        durations, note_pitch, note_type, f0_contour = _parse_metadata(metadata)
        if not durations:
            raise SoulXRenderError("FakeSoulXRenderer received empty metadata.")

        sample_rate = SOULX_SAMPLE_RATE_HZ
        total_seconds = float(sum(durations))
        total_samples = max(1, round(total_seconds * sample_rate))
        output = np.zeros(total_samples, dtype=np.float64)

        rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)

        # Per-unit frame spans within the 50 fps ``f0`` contour, used to read the
        # exact target frequency from each syllable's flat middle.
        frame_offsets: list[int] = []
        cursor = 0
        for duration in durations:
            frame_offsets.append(cursor)
            cursor += max(1, round(duration * 50.0))
        total_frames = cursor

        t_cursor = 0.0
        for index, (duration, ntype, pitch) in enumerate(zip(durations, note_type, note_pitch)):
            start = round(t_cursor * sample_rate)
            end = round((t_cursor + duration) * sample_rate)
            t_cursor += duration
            if end <= start:
                continue
            if int(ntype) == 1:  # <SP> silence unit
                continue

            target_hz = _unit_target_hz(
                index,
                frame_offsets,
                total_frames,
                f0_contour,
                pitch,
            )
            if not math.isfinite(target_hz) or target_hz <= 0.0:
                continue

            output[start:end] = _synthesize_syllable(
                end - start, target_hz, sample_rate, rng
            )

        peak = float(np.max(np.abs(output))) if output.size else 0.0
        if peak <= _SILENCE_ABS_FLOOR:
            raise SoulXRenderError("FakeSoulXRenderer produced silence.")
        return output


def _parse_metadata(
    metadata: dict,
) -> tuple[list[float], list[int], list[int], list[float]]:
    durations = [float(token) for token in str(metadata["duration"]).split()]
    note_pitch = [int(float(token)) for token in str(metadata["note_pitch"]).split()]
    note_type = [int(float(token)) for token in str(metadata["note_type"]).split()]
    f0_tokens = str(metadata.get("f0", "") or "").split()
    f0_contour = [float(token) for token in f0_tokens] if f0_tokens else []
    return durations, note_pitch, note_type, f0_contour


def _unit_target_hz(
    index: int,
    frame_offsets: list[int],
    total_frames: int,
    f0_contour: list[float],
    note_pitch: int,
) -> float:
    """Exact target frequency for one syllable unit (flat-middle F0 or MIDI)."""
    if f0_contour and index < len(frame_offsets):
        frame_start = frame_offsets[index]
        frame_end = (
            frame_offsets[index + 1] if index + 1 < len(frame_offsets) else total_frames
        )
        if frame_end > frame_start:
            mid_frame = frame_start + (frame_end - frame_start) // 2
            if 0 <= mid_frame < len(f0_contour):
                value = f0_contour[mid_frame]
                if math.isfinite(value) and value > 0.0:
                    return value
    return _midi_to_hz(int(note_pitch))


def _synthesize_syllable(
    count: int, target_hz: float, sample_rate: int, rng: np.random.Generator
) -> np.ndarray:
    """One harmonic vowel-like syllable at ``target_hz`` with smooth edges."""
    time_axis = np.arange(count, dtype=np.float64) / float(sample_rate)
    phase = float(rng.uniform(0.0, 2.0 * math.pi))

    signal = np.sin(2.0 * math.pi * target_hz * time_axis + phase)
    signal += 0.35 * np.sin(2.0 * math.pi * 2.0 * target_hz * time_axis + phase)
    signal += 0.12 * np.sin(2.0 * math.pi * 3.0 * target_hz * time_axis + phase)

    # Raised-cosine fade in/out (10 ms) keeps edges click-free while the middle
    # stays flat for a clean Praat F0 measurement.
    fade = min(count // 2, max(1, round(0.010 * sample_rate)))
    envelope = np.ones(count, dtype=np.float64)
    if fade > 0:
        ramp = np.arange(1, fade + 1, dtype=np.float64) / float(fade + 1)
        envelope[:fade] = 0.5 - 0.5 * np.cos(math.pi * ramp)
        envelope[-fade:] = 0.5 + 0.5 * np.cos(math.pi * ramp)

    # Natural vowel decay: amplitude falls from full at the onset toward a lower
    # sustain level at the tail, giving the render the amplitude dynamics of real
    # speech (the evaluation VAD rejects flat/stationary tones).  Frequency is
    # untouched, so pitch verification is unaffected.
    if count > 2 * fade:
        position = np.arange(count, dtype=np.float64) / float(max(1, count - 1))
        envelope *= 1.0 - 0.55 * np.clip((position - 0.15) / 0.85, 0.0, 1.0)

    signal *= envelope
    peak = float(np.max(np.abs(signal))) if signal.size else 0.0
    if peak > 0.0:
        signal *= 0.30 / peak
    return signal


def select_soulx_prompt(targets: PitchTargets, prompt_id: str | None = None) -> str:
    """Return the clinician prompt ID to use for ``targets``.

    An explicit ``prompt_id`` (anything other than ``None``, ``""``, or
    ``"auto"``) is returned verbatim.  Otherwise the tier whose median F0 is
    closest to the patient's calibrated midpoint ``(low_hz + high_hz) / 2`` is
    selected.
    """
    if prompt_id is not None and prompt_id.strip() and prompt_id.strip().lower() != "auto":
        return prompt_id
    midpoint = (float(targets.low_hz) + float(targets.high_hz)) / 2.0
    return min(PROMPT_F0_TIERS, key=lambda name: abs(PROMPT_F0_TIERS[name] - midpoint))


def derive_deterministic_seed(text: str, bpm: float, targets: PitchTargets) -> int:
    """Stable integer seed in ``[0, 2**31)`` for reproducible A/B renders."""
    normalized = " ".join(str(text).strip().split())
    payload = "|".join(
        (
            normalized,
            f"{round(float(bpm), 2):.2f}",
            f"{round(float(targets.low_hz), 2):.2f}",
            f"{round(float(targets.high_hz), 2):.2f}",
        )
    )
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**31)


def get_intoned_renderer() -> IntonedRenderer:
    """Build the configured renderer from ``SOULX_ENDPOINT`` / ``SOULX_TIMEOUT_S``."""
    endpoint = os.environ.get("SOULX_ENDPOINT", "").strip() or _DEFAULT_ENDPOINT
    raw_timeout = os.environ.get("SOULX_TIMEOUT_S", "").strip()
    try:
        timeout_s = float(raw_timeout) if raw_timeout else _DEFAULT_TIMEOUT_S
    except ValueError:
        timeout_s = _DEFAULT_TIMEOUT_S
    return HttpSoulXRenderer(endpoint=endpoint, timeout_s=timeout_s)


__all__ = [
    "FakeSoulXRenderer",
    "HttpSoulXRenderer",
    "IntonedRenderer",
    "PROMPT_F0_TIERS",
    "SOULX_SAMPLE_RATE_HZ",
    "SoulXDependencyError",
    "SoulXRenderError",
    "derive_deterministic_seed",
    "get_intoned_renderer",
    "select_soulx_prompt",
]
