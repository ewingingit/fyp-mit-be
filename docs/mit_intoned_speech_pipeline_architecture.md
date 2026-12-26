# MIT Intoned Speech Generation Pipeline: Analysis & Architecture

> **Status: implemented, SoulX-Singer only.** SoulX-Singer (localhost GPU sidecar) is the sole renderer for `POST /api/v1/phrases`. The former Kokoro-82M + Praat synthesis path has been removed; there is no automatic fallback. When the sidecar is unavailable, unreachable, busy, or its model is not loaded, the API returns **503 `SYNTHESIS_UNAVAILABLE`**. Bad sidecar output or verification failure returns **500 `SYNTHESIS_FAILED`** (no phrase row marked ready). `praat-parselmouth` remains only for verification/analysis, never synthesis.

## 1. Comparative Analysis: Former Kokoro+Praat vs. SoulX-Singer (Historical Rationale)

This comparison is retained as historical rationale for replacing the former pipeline. Both engines sat behind the same clinical contract (`POST /api/v1/phrases` → 16 kHz mono 16-bit PCM WAV, exactly $N$ beats at `bpm`, per-syllable F0 tracking calibrated `low_hz`/`high_hz` within $\pm 35\text{¢}$ median error), but solved the problem in fundamentally different ways.

| Dimension | Former: Kokoro-82M + Praat (legacy, removed) | Implemented: SoulX-Singer (Zero-Shot SVS, sole renderer) |
| :--- | :--- | :--- |
| **Core Paradigm** | **Two-stage TTS + DSP:** Generate plain speech, then slice, time-stretch, and pitch-shift it into melody. | **Single-stage Score-to-Audio SVS:** Synthesize phonemes, timing, and F0 contour jointly from score metadata. |
| **Input Seam** | Former `BaseTts.synthesize(text)` (text only) + downstream Praat DSP. | `IntonedRenderer.render(metadata, prompt_id, ...)` (per-syllable phonemes, durations, F0 contour). |
| **Voice / Timbre** | Former synthetic TTS voice packs (`am_adam` / `af_heart`). | Zero-shot voice cloning from dry, zero-vibrato clinician prompt clips (pitch-tiered). |
| **Legato & Naturalness** | Former stretched vowels (up to $4.0\times$) + spliced syllable boundaries; degraded at slow BPMs or $>6\text{ st}$ pitch shifts. | Native singing/sing-speaking synthesis; continuous mid-word voicing (`fill_ratio=1.0`) without DSP vocoder artifacts. |
| **Pitch Accuracy** | Former deterministic Praat `PitchTier` (exact F0 unless voicing failed). | Neural conditioning: **melody mode** (20¢ F0 binning) hits arbitrary Hz; **score mode** quantizes to integer MIDI ($\pm 50\text{¢}$ worst case). |
| **Compute & Runtime** | Former CPU-only, Python 3.12, in-process with FastAPI. | GPU required (~12 GB VRAM FP16), isolated Python 3.10 sidecar (`127.0.0.1:8010`), single-flight serialized inference. |
| **Failure Mode** | Former predictable DSP retries (3 fallback strategies in-process). | Sidecar unavailable/not loaded → `503 SYNTHESIS_UNAVAILABLE`; OOM/bad audio/verification failure → `500 SYNTHESIS_FAILED`; no fallback renderer. |

### Why Kokoro → SoulX Chaining Does Not Work (Historical Rationale)

SoulX-Singer is **not** an intonation post-processor (i.e., it is not "a better Praat"). It has no input path for re-intonating an existing spoken sentence. Its only audio input is `prompt_wav`, which is strictly a **timbre reference**. Feeding Kokoro audio into `prompt_wav` would clone Kokoro's synthetic timbre rather than a clinician's voice. Therefore, SoulX-Singer replaced the **entire** Kokoro+Praat rendering stage. The former Kokoro+Praat path has since been removed and there is **no automatic fallback**; if the sidecar is down, phrase requests return `503 SYNTHESIS_UNAVAILABLE`.

---

## 2. Current Pipeline Architecture (SoulX-Singer Only)

The implemented pipeline is a **single unified planning and verification spine** with a **single rendering layer** (`SoulX-Singer` sidecar) behind the `IntonedRenderer` protocol.

```text
POST /api/v1/phrases (text, question_prompt?, bpm, calibration_id?)
  │
  ▼
[1. Shared Linguistic & Musical Planner]
  ├── SyllableStressService.plan(text, bpm)  → syllables, stress, onsets_ms
  └── PitchTargets (130.8/155.6 Hz or calibration low_hz / +3 st)
  │
  ▼
[2. SoulX-Singer Score + Render Pipeline]  (sole path)
  ├── select_soulx_prompt(targets)   (SOULX_PROMPT_ID=auto → pitch-tiered)
  ├── derive_deterministic_seed(text, bpm, targets)
  ├── build_soulx_metadata(plan, targets, bpm)
  │     ├── CMU/g2p → en_ syllable phonemes
  │     ├── Boundary-aware legato (1.0 mid-word, 0.92–0.95 word boundaries)
  │     └── 50 fps F0 contour (40–80 ms S-curve, 70–80% flat core)
  ├── HttpSoulXRenderer → GPU Sidecar (127.0.0.1:8010)
  │     └── SoulX-Singer (control=melody, auto_shift=False, FP16)
  ├── Post-process: 24 kHz→16 kHz resample, fit_exact_beats + cosine micro-fade,
  │     normalize_loudness (RMS/LUFS)
  └── Errors: sidecar unavailable/not loaded → SynthesisDependencyError
        (503 SYNTHESIS_UNAVAILABLE); bad output/verification → SynthesisError
        (500 SYNTHESIS_FAILED). No fallback renderer.
  │
  ▼
[3. Shared Clinical Verification Gate]  (unchanged)
  └── verify_rendered_phrase()  (praat-parselmouth used for F0 analysis only)
        ├── Exact N × beat duration (16 kHz mono 16-bit PCM)
        ├── Steady-state core median within ±35¢
        ├── ≥70% of core frames within ±50¢
        └── ≥20% voiced coverage per syllable slot
  │
  ▼
[4. Persistence & Caching]
  ├── Upload WAV → Supabase `phrases` bucket
  └── Insert DB row (cache key includes `synthesis_engine` + `soulx_prompt_id`)
```

### Key Design Principles for This Pipeline

1. **Single Renderer Seam at `IntonedSynthesisService`:** Render through the `IntonedRenderer` protocol so the score-based renderer receives the full `SyllablePlan` and `PitchTargets`. Do not reintroduce `BaseTts`/Kokoro or Praat synthesis paths; `BaseTts` is not part of the SoulX render path.
2. **Isolate GPU Dependencies in a Localhost Sidecar:** Keep the FastAPI backend pure CPU (Python 3.12). Run SoulX-Singer in its own Python 3.10 + `torch==2.2.0` environment (WSL2 Ubuntu or Docker) bound to `127.0.0.1:8010` with the model loaded once at startup and guarded by a single-flight `threading.Lock`.
3. **Use Melody Mode with `auto_shift=False`:** Melody mode's 20¢ F0 binning preserves arbitrary patient calibrations across $[65, 330]\text{ Hz}$, whereas score mode's integer MIDI quantization can break the $\pm 35\text{¢}$ gate. Disabling `auto_shift` prevents the model from silently retuning to the prompt singer's pitch.
4. **Engineer the Score for Clinical Legato:**
   - Omit `<SP>` between syllables of the same word (`fill_ratio=1.0`) to prevent mid-word glottal stops.
   - Use 40–80 ms S-curve F0 glides between voiced syllables while keeping the middle 70–80% strictly flat so `verify_rendered_phrase()` passes reliably.
   - Support an optional 60–90 ms onset-consonant pre-unit split to prevent plosive/fricative smearing on slow ($\sim 1\text{ s}$) syllables.
5. **Match Prompt Timbre to Patient Pitch Range:** Maintain 2–3 dry, zero-vibrato clinician prompts (`clinician_low` ~90.8 Hz, `clinician_mid` ~130.2 Hz, `clinician_high` ~221.2 Hz) and auto-select the closest prompt to the patient's calibrated midpoint.
6. **Single Clinical Gate & Honest Failure:** Every SoulX render must pass the shared verifier ($\pm 35\text{¢}$ / $\ge 70\%$ frames across 65–330 Hz $\times$ 45/55/75 BPM) before storage. When the sidecar is down, do not fabricate audio or fall back — return `503 SYNTHESIS_UNAVAILABLE`.
