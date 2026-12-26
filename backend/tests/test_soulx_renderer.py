"""CI-safe unit tests for the SoulX renderer seam.

Exercises ``soulx_singer/renderer.py`` (``FakeSoulXRenderer``,
``HttpSoulXRenderer``, ``select_soulx_prompt``, ``derive_deterministic_seed``,
``get_intoned_renderer`` and the error types) plus the SoulX post-processing
helpers in ``intoned_synthesis.py`` (``fit_exact_beats``, ``normalize_loudness``).

No GPU, no network, no ``torch`` import: the HTTP client is exercised
against a stubbed ``urllib.request.urlopen``.
"""

from __future__ import annotations

import io
import urllib.error

import numpy as np
import pytest

from backend.app.core.constants import (
    AUDIO_SAMPLE_RATE_HZ,
    BPM,
    F_HIGH_HZ,
    F_LOW_HZ,
    T_BEAT_MS,
    beat_ms_for_bpm,
)
from backend.app.services.create_sentence import audio_utils
from backend.app.services.create_sentence.syllable_stress import (
    HeuristicSyllabificationBackend,
    SyllableStressService,
)
from backend.app.services.intoned_synthesis.intoned_synthesis import (
    IntonedSynthesisService,
    SynthesisDependencyError,
    SynthesisError,
    fit_exact_beats,
    normalize_loudness,
    verify_rendered_phrase,
)
from backend.app.services.soulx_singer import renderer as renderer_module
from backend.app.services.soulx_singer.renderer import (
    PROMPT_F0_TIERS,
    SOULX_SAMPLE_RATE_HZ,
    FakeSoulXRenderer,
    HttpSoulXRenderer,
    SoulXDependencyError,
    SoulXRenderError,
    derive_deterministic_seed,
    select_soulx_prompt,
)
from backend.app.services.vocal_calibration.comfortable_pitch import PitchTargets

SR = AUDIO_SAMPLE_RATE_HZ
PHRASE_ID = "33333333-3333-4333-8333-333333333333"
DEFAULT_TARGETS = PitchTargets(low_hz=F_LOW_HZ, high_hz=F_HIGH_HZ)


def _service(renderer):
    return IntonedSynthesisService(
        stress_service=SyllableStressService(backend=HeuristicSyllabificationBackend()),
        renderer=renderer,
    )


def _beat_seconds(bpm: float) -> float:
    beat_ms = T_BEAT_MS if float(bpm) == float(BPM) else beat_ms_for_bpm(bpm)
    return beat_ms / 1000.0


class _FakeResponse:
    """Minimal ``urllib`` response double for ``HttpSoulXRenderer``."""

    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *args) -> bool:
        return False

    def read(self) -> bytes:
        return self._body


def test_fake_renderer_tracks_metadata_targets() -> None:
    renderer = FakeSoulXRenderer()
    metadata = {
        "index": "mit_2syl_55bpm",
        "language": "English",
        "time": [0, 2 * 1090.9],
        "duration": "1.0036 0.0873 1.0036 0.0873",
        "text": "Slee <SP> py <SP>",
        "phoneme": "en_S-L-IY1 <SP> en_P-IY0 <SP>",
        "note_pitch": "51 0 48 0",
        "note_type": "2 1 2 1",
        "f0": " ".join(
            ["155.6"] * 50 + ["0.0"] * 4 + ["130.8"] * 50 + ["0.0"] * 4
        ),
    }
    samples = renderer.render(
        metadata, prompt_id="clinician_low", control="melody", seed=42, cfg=2.5
    )
    assert isinstance(samples, np.ndarray)
    assert samples.size > 0
    assert float(np.max(np.abs(samples))) > 0.01
    assert np.all(np.isfinite(samples))
    total_seconds = 1.0036 + 0.0873 + 1.0036 + 0.0873
    assert samples.size == pytest.approx(total_seconds * SOULX_SAMPLE_RATE_HZ, abs=2)


def test_fake_renderer_through_service_yields_exact_n_beat_wav_and_passes_verifier() -> None:
    audio = _service(FakeSoulXRenderer()).synthesize("I want water", PHRASE_ID)
    n = len(audio.plan.syllables)
    assert n == 4

    # Exact N-beat 16 kHz mono output.
    expected_duration = n * _beat_seconds(BPM)
    assert audio.sample_rate == SR
    assert audio.wav_bytes[:4] == b"RIFF"
    assert audio.wav_bytes[8:12] == b"WAVE"
    samples = np.asarray(audio.samples, dtype=np.float64)
    assert samples.size == round(expected_duration * SR)
    assert audio.duration_seconds == pytest.approx(expected_duration, abs=1.0 / SR)
    assert audio.soulx_prompt_id  # resolved from pitch-tiered selection

    # Passes the shared clinical gate.
    verify_rendered_phrase(
        samples=samples,
        sample_rate=SR,
        syllable_count=n,
        syllable_onsets_ms=audio.syllable_onsets_ms,
        reference_f0_hz=audio.reference_f0_hz,
        pitch_targets=DEFAULT_TARGETS,
        bpm=BPM,
    )


def test_fake_renderer_through_service_multiple_bpm() -> None:
    for bpm in (45, 55, 75):
        audio = _service(FakeSoulXRenderer()).synthesize(
            "Sleepy", PHRASE_ID, bpm=float(bpm)
        )
        n = len(audio.plan.syllables)
        samples = np.asarray(audio.samples, dtype=np.float64)
        assert samples.size == round(n * _beat_seconds(float(bpm)) * SR)
        verify_rendered_phrase(
            samples=samples,
            sample_rate=SR,
            syllable_count=n,
            syllable_onsets_ms=audio.syllable_onsets_ms,
            reference_f0_hz=audio.reference_f0_hz,
            pitch_targets=DEFAULT_TARGETS,
            bpm=float(bpm),
        )


def test_fit_exact_beats_trims_and_pads_to_n_beats() -> None:
    n = 4
    target_count = round(n * _beat_seconds(BPM) * SR)

    long_audio = np.linspace(-0.2, 0.2, target_count + 2000, dtype=np.float64)
    trimmed = fit_exact_beats(long_audio, n, BPM, fade_ms=10)
    assert trimmed.size == target_count

    short_audio = np.linspace(-0.2, 0.2, target_count - 2000, dtype=np.float64)
    padded = fit_exact_beats(short_audio, n, BPM, fade_ms=10)
    assert padded.size == target_count

    # Padding appends silence, never invents content.
    assert np.all(padded[short_audio.size :] == 0.0)


def test_fit_exact_beats_applies_micro_fade_on_trimmed_tail() -> None:
    n = 2
    target_count = round(n * _beat_seconds(BPM) * SR)
    # Constant non-zero tail that must be faded to zero on trim.
    audio = np.full(target_count + 500, 0.5, dtype=np.float64)
    trimmed = fit_exact_beats(audio, n, BPM, fade_ms=10)
    assert trimmed.size == target_count
    # The last sample is faded toward zero; the bulk is untouched.
    assert trimmed[-1] < 0.5
    assert trimmed[0] == pytest.approx(0.5)


def test_normalize_loudness_scales_to_reference_and_never_amplifies_silence() -> None:
    quiet = np.full(SR, 0.02, dtype=np.float64)
    normalized = normalize_loudness(quiet)
    rms_after = float(np.sqrt(np.mean(normalized * normalized)))
    assert rms_after == pytest.approx(0.18, abs=1e-3)
    assert float(np.max(np.abs(normalized))) <= 0.98

    silence = np.zeros(SR, dtype=np.float64)
    assert np.array_equal(normalize_loudness(silence), silence)


def test_select_soulx_prompt_pitch_tiered_and_explicit() -> None:
    # Midpoint ~98 Hz -> clinician_low (tier mean 90.8 Hz).
    low = PitchTargets(low_hz=98.0, high_hz=98.0 * 2 ** (3 / 12))
    assert select_soulx_prompt(low) == "clinician_low"

    # Midpoint ~175 Hz -> clinician_mid (tier mean 130.2 Hz, closer than 221.2).
    mid = PitchTargets(low_hz=160.0, high_hz=160.0 * 2 ** (3 / 12))
    assert select_soulx_prompt(mid) == "clinician_mid"

    # Midpoint ~254 Hz -> clinician_high (tier mean 221.2 Hz).
    high = PitchTargets(low_hz=230.0, high_hz=230.0 * 2 ** (3 / 12))
    assert select_soulx_prompt(high) == "clinician_high"

    # Explicit prompt id wins verbatim.
    assert select_soulx_prompt(low, prompt_id="custom_prompt") == "custom_prompt"
    # "auto" and empty both fall through to tiered selection.
    assert select_soulx_prompt(low, prompt_id="auto") == "clinician_low"
    assert select_soulx_prompt(low, prompt_id="") == "clinician_low"

    assert set(PROMPT_F0_TIERS) == {"clinician_low", "clinician_mid", "clinician_high"}


def test_derive_deterministic_seed_is_stable_and_bounded() -> None:
    targets = PitchTargets(low_hz=98.0, high_hz=98.0 * 2 ** (3 / 12))
    a = derive_deterministic_seed("I want water", 55.0, targets)
    b = derive_deterministic_seed("I want water", 55.0, targets)
    assert a == b
    assert 0 <= a < 2**31
    # Whitespace normalization does not change the seed.
    assert derive_deterministic_seed("  I   want water ", 55.0, targets) == a
    # Different text/bpm/targets produce different seeds.
    assert derive_deterministic_seed("Sleepy", 55.0, targets) != a
    assert derive_deterministic_seed("I want water", 75.0, targets) != a


def _http_503(url, timeout):
    raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, io.BytesIO())


def test_http_renderer_503_maps_to_dependency_error(monkeypatch) -> None:
    monkeypatch.setattr(renderer_module.urllib.request, "urlopen", _http_503)
    renderer = HttpSoulXRenderer(endpoint="http://127.0.0.1:8010", timeout_s=1.0)
    with pytest.raises(SoulXDependencyError):
        renderer.render(
            {"duration": "1.0", "note_pitch": "48", "note_type": "2", "f0": "130.8"},
            prompt_id="clinician_low",
            control="melody",
            seed=1,
            cfg=2.5,
        )


def test_http_renderer_wrong_sample_rate_maps_to_render_error(monkeypatch) -> None:
    # A valid WAV, but at the wrong sample rate -> SoulXRenderError.
    wav = audio_utils.encode_wav_bytes(
        np.full(24000, 0.1, dtype=np.float64), 16_000
    )
    monkeypatch.setattr(
        renderer_module.urllib.request,
        "urlopen",
        lambda url, timeout: _FakeResponse(wav),
    )
    renderer = HttpSoulXRenderer(endpoint="http://127.0.0.1:8010", timeout_s=1.0)
    with pytest.raises(SoulXRenderError):
        renderer.render(
            {"duration": "1.0", "note_pitch": "48", "note_type": "2", "f0": "130.8"},
            prompt_id="clinician_low",
            control="melody",
            seed=1,
            cfg=2.5,
        )


def test_http_renderer_silent_audio_maps_to_render_error(monkeypatch) -> None:
    # A valid 24 kHz WAV that is pure silence -> SoulXRenderError.
    wav = audio_utils.encode_wav_bytes(
        np.zeros(24000, dtype=np.float64), SOULX_SAMPLE_RATE_HZ
    )
    monkeypatch.setattr(
        renderer_module.urllib.request,
        "urlopen",
        lambda url, timeout: _FakeResponse(wav),
    )
    renderer = HttpSoulXRenderer(endpoint="http://127.0.0.1:8010", timeout_s=1.0)
    with pytest.raises(SoulXRenderError):
        renderer.render(
            {"duration": "1.0", "note_pitch": "48", "note_type": "2", "f0": "130.8"},
            prompt_id="clinician_low",
            control="melody",
            seed=1,
            cfg=2.5,
        )


def test_http_renderer_valid_24k_audio_returns_samples(monkeypatch) -> None:
    wav = audio_utils.encode_wav_bytes(
        np.full(24000, 0.1, dtype=np.float64), SOULX_SAMPLE_RATE_HZ
    )
    monkeypatch.setattr(
        renderer_module.urllib.request,
        "urlopen",
        lambda url, timeout: _FakeResponse(wav),
    )
    renderer = HttpSoulXRenderer(endpoint="http://127.0.0.1:8010", timeout_s=1.0)
    samples = renderer.render(
        {"duration": "1.0", "note_pitch": "48", "note_type": "2", "f0": "130.8"},
        prompt_id="clinician_low",
        control="melody",
        seed=1,
        cfg=2.5,
    )
    assert samples.size == 24000
    assert float(np.max(np.abs(samples))) > 0.01
