---
name: mit-intoned-speech-pipeline
description: Implement, configure, test, and operate the MIT intoned speech generation pipeline using SoulX-Singer (zero-shot SVS GPU sidecar) as the sole renderer.
---

# Skill: MIT Intoned Speech Generation Pipeline

## 1. When to Use This Skill
Use this skill whenever you are:
- Implementing or modifying the SoulX-Singer backend renderer (`backend/app/services/soulx_singer/`).
- Building or updating the GPU sidecar service (`soulx_service/`).
- Constructing MIT score metadata (`score.py`, `phonemes.py`) or clinician prompt assets (`build_prompt_metadata.py`).
- Wiring the renderer or cache isolation in `IntonedSynthesisService` and `backend/app/routers/phrases.py`.
- Running validation/preview matrices or troubleshooting VRAM/pitch/timing issues.

## 2. Non-Negotiable Architectural Rules
1. **Sole Renderer, No Chaining:** SoulX-Singer is the only intoned-synthesis renderer and is a full score-to-audio SVS model, not an intonation post-processor. Never introduce a second renderer, never feed synthetic TTS audio into SoulX's `prompt_wav`, and never add an automatic fallback path. (The former Kokoro+Praat path has been removed.)
2. **Correct Integration Seam:** All rendering goes through the `IntonedRenderer` protocol inside `IntonedSynthesisService.synthesize()`. Do not add a separate base-TTS/text-to-speech layer or a second synthesis seam; do not reintroduce Kokoro or Praat synthesis.
3. **Strict Environment Isolation:** Never add `torch==2.2.0`, `nemo_toolkit`, `funasr`, `sageattention`, or SoulX packages to `backend/requirements.txt`. The backend stays Python 3.12 CPU-only; SoulX runs in a separate Python 3.10 WSL2/Docker sidecar on `127.0.0.1:8010`.
4. **Melody Control & No Auto-Shift:** Production SoulX inference **must** use `control="melody"` (20¢ F0 binning) and hardcode `auto_shift=False, pitch_shift=0`.
5. **Single Clinical Gate:** Every rendered WAV must be 16 kHz mono 16-bit PCM, exact $N \times \text{beat}$ duration, and pass `verify_rendered_phrase()` ($\pm 35\text{¢}$ steady-state core median, $\ge 70\%$ core frames within $\pm 50\text{¢}$, $\ge 20\%$ voiced coverage) before upload or DB insertion.

---

## 3. Target Module Layout

| Location | Responsibility |
| :--- | :--- |
| `backend/app/services/soulx_singer/phonemes.py` | CMU/g2p ARPAbet → per-syllable `en_` hyphen-joined strings (keeping CMU stress digits); optional 60–90 ms onset-consonant pre-unit split; strict syllable-count validation. |
| `backend/app/services/soulx_singer/score.py` | Pure `build_soulx_metadata(plan, pitch_targets, bpm, ...)` builder: boundary-aware legato durations, nearest-MIDI `note_pitch`, `note_type`, and 50 fps `f0` contour with 40–80 ms S-curve glides. |
| `backend/app/services/soulx_singer/renderer.py` | `IntonedRenderer` protocol, `HttpSoulXRenderer`, `FakeSoulXRenderer` (CI-safe deterministic 24 kHz output), pitch-tiered prompt auto-selection, deterministic seed derivation, and env factory (`get_intoned_renderer`). |
| `backend/app/services/intoned_synthesis/intoned_synthesis.py` | SoulX render path: metadata build, renderer call, 24k→16k resampling, `fit_exact_beats(..., fade_ms=10)`, `normalize_loudness()`, shared `verify_rendered_phrase()`, and 503/500 error types. |
| `backend/app/routers/phrases.py` | Renderer wiring, 503/500 error mapping, and cache-key isolation (`synthesis_engine`, `soulx_prompt_id`). |
| `soulx_service/app.py` | FastAPI GPU sidecar (`GET /health`, `POST /v1/synthesize`), startup model load (FP16), single-flight `threading.Lock`, prompt caching, deterministic seeding. |
| `soulx_service/tools/build_prompt_metadata.py` | Generates `prompt.json` from dry clinician WAV + known script (`librosa.pyin` at hop 480 @ 24 kHz + energy/VAD segmentation). |
| `backend/app/scripts/preview_soulx_intoned.py` | Offline A/B matrix script (`--bpm`, `--calibration-matrix`, `--fake`); prints prompt id, onsets, F0 targets, and duration. |

---

## 4. Implementation Specifications

### 4.1 Score Metadata Invariants (`score.py` & `phonemes.py`)
- **Parallel Lists:** `duration`, `phoneme`, `note_pitch`, and `note_type` must be space-separated strings of identical token count.
- **Legato Beat Grid:**
  - Mid-word syllable transitions: `fill_ratio = 1.0`, **no `<SP>` unit** between syllables of the same word.
  - Word/phrase boundaries & trailing pad: `fill_ratio = 0.92–0.95` followed by `<SP>` of `(1 - fill_ratio) * beat_s`.
  - Total sum of `duration` tokens must equal $N \times \text{beat\_s}$ (`time = [0, N * beat_ms]`).
- **Pitch & F0 Contour (50 fps = `24000 / 480`):**
  - `<SP>`: `note_pitch = 0`, `note_type = 1`, `f0 = 0.0`.
  - Syllable unit: `note_pitch = round(69 + 12 * log2(target_hz / 440))`, `note_type = 2` (verify 1 vs 2 in Phase 0 S1).
  - Apply a **40–80 ms (2–4 frame) cosine/S-curve glide** between adjacent voiced syllables; keep the middle **70–80%** strictly flat at `target_hz`.
- **Phoneme Validation:**
  - Format: `en_` + hyphen-joined CMU tokens with stress digits (e.g., `en_T-ER0`).
  - If phoneme-syllable count $\neq$ `SyllablePlan` syllable count or OOV fails, **raise an error** (never emit `<UNK>`).

### 4.2 Post-Processing & Verification (`intoned_synthesis.py`)
1. Decode 24 kHz WAV from sidecar; assert 24 kHz, finite, non-silent.
2. Resample 24 kHz → 16 kHz (`resample_to_sample_rate`).
3. `fit_exact_beats(samples, syllable_count, bpm, fade_ms=10)`: trim/pad to exact $N$ beats with a 5–15 ms cosine micro-fade on trimmed boundaries to prevent clicks.
4. `normalize_loudness(samples)`: normalize RMS/LUFS so SoulX output has consistent volume across BPMs and pitch calibrations.
5. Run `verify_rendered_phrase()` unchanged (praat-parselmouth is used for verification/analysis only, never synthesis).

### 4.3 Sidecar Contract (`soulx_service/`)
- Bind **`127.0.0.1:8010` only** (loopback appliance, no auth).
- Load model **once at startup** via `cli/inference.build_model` with `use_fp16=True` on CUDA.
- `GET /health` → `{status, model_loaded, device, control, vram_used_mb}`.
- `POST /v1/synthesize` → accepts `{prompt_id, control, seed, cfg, segments}`.
  - Acquire single-flight `threading.Lock`.
  - Set deterministic `torch` / `numpy` seed.
  - Validate `prompt_id` against traversal; cache `DataProcessor.process(prompt_meta, prompt_wav)` per `prompt_id`.
  - Call `model.infer(..., auto_shift=False, pitch_shift=0, n_steps=32, cfg=cfg, use_fp16=True)`.
  - Return 24 kHz `audio/wav`.
- Error mapping: unknown `prompt_id` → 404; busy/not-loaded → 503 (`Retry-After`); inference failure → 500. Backend maps 503/unreachable → `SynthesisDependencyError` (503 `SYNTHESIS_UNAVAILABLE`), bad audio/pitch fail → `SynthesisError` (500 `SYNTHESIS_FAILED`).

### 4.4 Environment Variables (`backend/.env`)
```dotenv
SOULX_ENDPOINT=http://127.0.0.1:8010
SOULX_PROMPT_ID=auto                 # auto (pitch-tiered) or explicit prompt_id
SOULX_CONTROL=melody                 # melody (primary) | score (A/B only)
SOULX_CFG=2.5                        # test 1.5–2.5 for warm sing-speaking
SOULX_TIMEOUT_S=120
```

SoulX-Singer is the only renderer: there are no engine-selector or fallback env vars. When the sidecar is down or not loaded, the API returns `503 SYNTHESIS_UNAVAILABLE`.

---

## 5. Clinician Prompt Asset Guidelines
Store prompts in `soulx_service/prompts/<prompt_id>/{prompt.wav, prompt.json}` (24 kHz mono WAV).
- **Recording:** 5–10 s dry close-mic clip, **zero vibrato** (straight-tone warm sing-speaking), steady slow legato, clear consonants.
- **Pitch Tiers:** Prepare 2–3 prompts covering patient calibrations: `clinician_low` (~90.8 Hz), `clinician_mid` (~130.2 Hz), `clinician_high` (~221.2 Hz). When `SOULX_PROMPT_ID=auto`, pick the prompt whose median F0 is closest to `(low_hz + high_hz) / 2`.

---

## 6. Verification & Validation Gates

### Unit Tests (CI-Safe, No GPU)
- `test_soulx_score.py`: parallel list lengths, exact $N \times \text{beat}$ sums (45/55/75 BPM), no mid-word `<SP>`, MIDI bounds (65 Hz→36, 392.4 Hz→67), S-curve glide flat-core bounds, phoneme mismatch raises, onset-split durations.
- `test_soulx_renderer.py`: `FakeSoulXRenderer` through `IntonedSynthesisService` passes verifier, micro-fade + loudness norm applied, pitch-tiered prompt selection, HTTP 503/garbage-audio handling.
- `test_phrases_api.py`: a SoulX render stores/uploads normally; sidecar down → 503 `SYNTHESIS_UNAVAILABLE` and no DB row; cache is isolated by `synthesis_engine` and `soulx_prompt_id`.
- Regression: full existing `pytest` suite stays green with the fake SoulX renderer (no GPU, no sidecar, no `SOULX_*` env required).

### Validation Matrix Gate
Run `preview_soulx_intoned.py` (or throwaway script) across `65/100/130.8/170/240/330 Hz` $\times$ `45/55/75 BPM`:
- Median error $\le 35\text{¢}$ and $\ge 70\%$ frames $\le 50\text{¢}$.
- Smooth mid-word legato, intelligible consonants, onset drift $\le 50\text{ ms}$.
- If melody mode fails low-Hz targets even with `clinician_low`, **stop and reassess** before shipping changes.

### Operational Guardrails (16 GB VRAM / 16 GB RAM Host)
- Close GPU-heavy desktop apps before starting the sidecar (~12 GB VRAM needed; never run SoulX-Preprocess concurrently).
- Start order: WSL2 sidecar first (wait for `/health` `model_loaded: true`) → Windows FastAPI backend second.
- Sidecar downtime/restart: if the sidecar stops, is loading, or WSL/PC slept, restart the sidecar and wait for `/health` `model_loaded: true`. Phrase requests return `503 SYNTHESIS_UNAVAILABLE` in the meantime; there is no fallback renderer and no env flip.
