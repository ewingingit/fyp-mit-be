---
name: mit-intoned-speech-pipeline
description: Implement, configure, test, and operate the MIT intoned speech generation pipeline using SoulX-Singer (zero-shot SVS GPU sidecar) with Kokoro-82M + Praat as the CPU-only fallback.
---

# Skill: MIT Intoned Speech Generation Pipeline

## 1. When to Use This Skill
Use this skill whenever you are:
- Implementing or modifying the SoulX-Singer backend renderer (`backend/app/services/soulx_singer/`).
- Building or updating the GPU sidecar service (`soulx_service/`).
- Constructing MIT score metadata (`score.py`, `phonemes.py`) or clinician prompt assets (`build_prompt_metadata.py`).
- Integrating engine routing, cache invalidation, or fallback behavior in `IntonedSynthesisService` and `backend/app/routers/phrases.py`.
- Running Phase 0–3 validation, preview matrices, or troubleshooting VRAM/pitch/timing issues.

## 2. Non-Negotiable Architectural Rules
1. **No Kokoro → SoulX Chaining:** SoulX-Singer is a full score-to-audio SVS renderer, not a Praat replacement. Never feed Kokoro audio into SoulX's `prompt_wav`.
2. **Correct Integration Seam:** Swap engines inside `IntonedSynthesisService.synthesize()` via the `IntonedRenderer` protocol. Do **not** modify `BaseTts` (`tts_base.py`) or alter the existing Kokoro+Praat code path.
3. **Strict Environment Isolation:** Never add `torch==2.2.0`, `nemo_toolkit`, `funasr`, `sageattention`, or SoulX packages to `backend/requirements.txt`. The backend stays Python 3.12 CPU-only; SoulX runs in a separate Python 3.10 WSL2/Docker sidecar on `127.0.0.1:8010`.
4. **Melody Control & No Auto-Shift:** Production SoulX inference **must** use `control="melody"` (20¢ F0 binning) and hardcode `auto_shift=False, pitch_shift=0`.
5. **Single Clinical Gate:** Every rendered WAV (regardless of engine) must be 16 kHz mono 16-bit PCM, exact $N \times \text{beat}$ duration, and pass `verify_rendered_phrase()` ($\pm 35\text{¢}$ steady-state core median, $\ge 70\%$ core frames within $\pm 50\text{¢}$, $\ge 20\%$ voiced coverage) before upload or DB insertion.

---

## 3. Target Module Layout

| Location | Responsibility |
| :--- | :--- |
| `backend/app/services/soulx_singer/phonemes.py` | CMU/g2p ARPAbet → per-syllable `en_` hyphen-joined strings (keeping CMU stress digits); optional 60–90 ms onset-consonant pre-unit split; strict syllable-count validation. |
| `backend/app/services/soulx_singer/score.py` | Pure `build_soulx_metadata(plan, pitch_targets, bpm, ...)` builder: boundary-aware legato durations, nearest-MIDI `note_pitch`, `note_type`, and 50 fps `f0` contour with 40–80 ms S-curve glides. |
| `backend/app/services/soulx_singer/renderer.py` | `IntonedRenderer` protocol, `HttpSoulXRenderer`, `FakeSoulXRenderer` (CI-safe deterministic 24 kHz output), pitch-tiered prompt auto-selection, deterministic seed derivation, and env factory. |
| `backend/app/services/intoned_synthesis/intoned_synthesis.py` | Engine branch (`soulx` vs `kokoro`), 24k→16k resampling, `fit_exact_beats(..., fade_ms=10)`, `normalize_loudness()`, and fallback handling. |
| `backend/app/routers/phrases.py` | Engine-aware factory, 503/500 error mapping, and cache-key isolation (`synthesis_engine`, `soulx_prompt_id`). |
| `soulx_service/app.py` | FastAPI GPU sidecar (`GET /health`, `POST /v1/synthesize`), startup model load (FP16), single-flight `threading.Lock`, prompt caching, deterministic seeding. |
| `soulx_service/tools/build_prompt_metadata.py` | Generates `prompt.json` from dry clinician WAV + known script (`librosa.pyin` at hop 480 @ 24 kHz + energy/VAD segmentation). |
| `backend/app/scripts/preview_soulx_intoned.py` | Offline A/B matrix script (`--bpm`, `--calibration-matrix`); prints cents error, voiced %, onset drift, latency, and VRAM. |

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
4. `normalize_loudness(samples)`: normalize RMS/LUFS so SoulX and Kokoro outputs match in volume across BPMs.
5. Run `verify_rendered_phrase()` unchanged.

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
MIT_SYNTHESIS_ENGINE=kokoro          # kokoro | soulx (default kokoro until Phase 3)
SOULX_ENDPOINT=http://127.0.0.1:8010
SOULX_PROMPT_ID=auto                 # auto (pitch-tiered) or explicit prompt_id
SOULX_CONTROL=melody                 # melody (primary) | score (A/B only)
SOULX_CFG=2.5                        # test 1.5–2.5 for warm sing-speaking
SOULX_TIMEOUT_S=120
SOULX_FALLBACK_TO_KOKORO=false       # keep false in Phase 1–2; reconsider in Phase 3
```

---

## 5. Clinician Prompt Asset Guidelines
Store prompts in `soulx_service/prompts/<prompt_id>/{prompt.wav, prompt.json}` (24 kHz mono WAV).
- **Recording:** 5–10 s dry close-mic clip, **zero vibrato** (straight-tone warm sing-speaking), steady slow legato, clear consonants.
- **Pitch Tiers:** Prepare 2–3 prompts covering patient calibrations: `clinician_low` (~110 Hz), `clinician_mid` (~170 Hz), `clinician_high` (~240 Hz). When `SOULX_PROMPT_ID=auto`, pick the prompt whose median F0 is closest to `(low_hz + high_hz) / 2`.

---

## 6. Verification & Phased Rollout Gates

### Unit Tests (CI-Safe, No GPU)
- `test_soulx_score.py`: parallel list lengths, exact $N \times \text{beat}$ sums (45/55/75 BPM), no mid-word `<SP>`, MIDI bounds (65 Hz→36, 392.4 Hz→67), S-curve glide flat-core bounds, phoneme mismatch raises, onset-split durations.
- `test_soulx_renderer.py`: `FakeSoulXRenderer` through `IntonedSynthesisService` passes verifier, micro-fade + loudness norm applied, pitch-tiered prompt selection, HTTP 503/garbage-audio handling.
- `test_phrases_api.py`: `engine=soulx` stores/uploads identically; sidecar down → 503 and no DB row; cache does not return Kokoro renders for SoulX requests.
- Regression: full existing `pytest` suite stays green with `MIT_SYNTHESIS_ENGINE` unset.

### Phase 0 Exit Gate (Before Backend Code)
Run `preview_soulx_intoned.py` (or throwaway script) across `65/100/130.8/170/240/330 Hz` $\times$ `45/55/75 BPM`:
- Median error $\le 35\text{¢}$ and $\ge 70\%$ frames $\le 50\text{¢}$.
- Smooth mid-word legato, intelligible consonants, onset drift $\le 50\text{ ms}$.
- If melody mode fails low-Hz targets even with `clinician_low`, **stop and reassess** before writing backend code.

### Operational Guardrails (16 GB VRAM / 16 GB RAM Host)
- Close GPU-heavy desktop apps before starting the sidecar (~12 GB VRAM needed; never run SoulX-Preprocess concurrently).
- Start order: WSL2 sidecar first (wait for `/health` `model_loaded: true`) → Windows FastAPI backend second.
- Emergency revert: set `MIT_SYNTHESIS_ENGINE=kokoro` in `backend/.env` and restart backend.