# MIT Intoned Speech Generation Pipeline: Analysis & Recommended Architecture

## 1. Comparative Analysis: Kokoro+Praat vs. SoulX-Singer

Both engines sit behind the same clinical contract (`POST /api/v1/phrases` → 16 kHz mono 16-bit PCM WAV, exactly $N$ beats at `bpm`, per-syllable F0 tracking calibrated `low_hz`/`high_hz` within $\pm 35\text{¢}$ median error). However, they solve the problem in fundamentally different ways.

| Dimension | Current: Kokoro-82M + Praat | Upcoming: SoulX-Singer (Zero-Shot SVS) |
| :--- | :--- | :--- |
| **Core Paradigm** | **Two-stage TTS + DSP:** Generate plain speech, then slice, time-stretch, and pitch-shift it into melody. | **Single-stage Score-to-Audio SVS:** Synthesize phonemes, timing, and F0 contour jointly from score metadata. |
| **Input Seam** | `BaseTts.synthesize(text)` (text only) + downstream Praat DSP. | `IntonedRenderer.render(metadata, prompt_id, ...)` (per-syllable phonemes, durations, F0 contour). |
| **Voice / Timbre** | Synthetic TTS voice packs (`am_adam` / `af_heart`). | Zero-shot voice cloning from dry, zero-vibrato clinician prompt clips (pitch-tiered). |
| **Legato & Naturalness** | Stretched vowels (up to $4.0\times$) + spliced syllable boundaries; degrades at slow BPMs or $>6\text{ st}$ pitch shifts. | Native singing/sing-speaking synthesis; continuous mid-word voicing (`fill_ratio=1.0`) without DSP vocoder artifacts. |
| **Pitch Accuracy** | Deterministic via Praat `PitchTier` (guaranteed exact F0 unless voicing fails). | Neural conditioning: **melody mode** (20¢ F0 binning) hits arbitrary Hz; **score mode** quantizes to integer MIDI ($\pm 50\text{¢}$ worst case). |
| **Compute & Runtime** | CPU-only, Python 3.12, in-process with FastAPI. | GPU required (~12 GB VRAM FP16), isolated Python 3.10 sidecar (`127.0.0.1:8010`), single-flight serialized inference. |
| **Failure Mode** | Predictable DSP retries (3 fallback strategies in-process). | Sidecar unavailable (503), OOM, phoneme/syllable mismatch, or neural pitch drift. |

### Why Kokoro → SoulX Chaining Does Not Work
SoulX-Singer is **not** an intonation post-processor (i.e., it is not "a better Praat"). It has no input path for re-intonating an existing spoken sentence. Its only audio input is `prompt_wav`, which is strictly a **timbre reference**. Feeding Kokoro audio into `prompt_wav` would clone Kokoro's synthetic timbre rather than a clinician's voice. Therefore, SoulX-Singer must replace the **entire** Kokoro+Praat rendering stage, while Kokoro+Praat remains untouched as the CPU-only default and fallback engine.

---

## 2. Recommended Target Pipeline Architecture

The pipeline should be structured as a **single unified planning and verification spine** with a **pluggable rendering layer** behind a clean `IntonedRenderer` protocol.

```text
POST /api/v1/phrases (text, bpm, calibration_id)
  │
  ▼
[1. Shared Linguistic & Musical Planner]  (unchanged)
  ├── SyllableStressService.plan(text, bpm)  → syllables, stress, onsets_ms
  └── PitchTargets (130.8/155.6 Hz or calibration low_hz / +3 st)
  │
  ▼
[2. Engine Router: MIT_SYNTHESIS_ENGINE]
  ├── engine == "soulx" ──────────────────────────────────────────┐
  │     ├── select_soulx_prompt(targets)  (pitch-tiered auto)     │
  │     ├── derive_deterministic_seed(text, bpm, targets)         │
  │     ├── build_soulx_metadata(plan, targets, bpm)              │
  │     │     ├── CMU/g2p → en_ syllable phonemes                 │
  │     │     ├── Boundary-aware legato (1.0 mid-word, 0.92 word) │
  │     │     └── 50 fps F0 contour (40–80ms S-curve, 75% flat)   │
  │     ├── HttpSoulXRenderer → GPU Sidecar (127.0.0.1:8010)      │
  │     │     └── SoulX-Singer (melody, auto_shift=False, FP16)   │
  │     └── Post-process: 24k→16k, fit_exact_beats + micro-fade,  │
  │         normalize_loudness (RMS/LUFS)                         │
  │         (On failure & SOULX_FALLBACK_TO_KOKORO=true → fallback)
  │                                                               │
  └── engine == "kokoro" (Default / Fallback) ────────────────────┤
        ├── KokoroTts.synthesize(text, voice, speed=0.7)          │
        └── Praat vowel-aware stretch + shaped PitchTier          │
  │                                                               │
  ▼◄──────────────────────────────────────────────────────────────┘
[3. Shared Clinical Verification Gate]  (unchanged)
  └── verify_rendered_phrase()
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

1. **Swap at `IntonedSynthesisService`, Never at `BaseTts`:** Keep `BaseTts` strictly for text-to-speech. Introduce `IntonedRenderer` at the synthesis-service boundary so score-based renderers receive the full `SyllablePlan` and `PitchTargets`.
2. **Isolate GPU Dependencies in a Localhost Sidecar:** Keep the FastAPI backend pure CPU (Python 3.12). Run SoulX-Singer in its own Python 3.10 + `torch==2.2.0` environment (WSL2 Ubuntu or Docker) bound to `127.0.0.1:8010` with the model loaded once at startup and guarded by a single-flight `threading.Lock`.
3. **Use Melody Mode with `auto_shift=False`:** Melody mode's 20¢ F0 binning preserves arbitrary patient calibrations across $[65, 330]\text{ Hz}$, whereas score mode's integer MIDI quantization breaks the $\pm 35\text{¢}$ gate. Disabling `auto_shift` prevents the model from silently retuning to the prompt singer's pitch.
4. **Engineer the Score for Clinical Legato:**
   - Omit `<SP>` between syllables of the same word (`fill_ratio=1.0`) to prevent mid-word glottal stops.
   - Use 40–80 ms S-curve F0 glides between voiced syllables while keeping the middle 70–80% strictly flat so `verify_rendered_phrase()` passes reliably.
   - Support an optional 60–90 ms onset-consonant pre-unit split to prevent plosive/fricative smearing on slow ($\sim 1\text{ s}$) syllables.
5. **Match Prompt Timbre to Patient Pitch Range:** Maintain 2–3 dry, zero-vibrato clinician prompts (`clinician_low` ~110 Hz, `clinician_mid` ~170 Hz, `clinician_high` ~240 Hz) and auto-select the closest prompt to the patient's calibrated midpoint.
6. **Gate Rollout with Objective Metrics:** Do not flip `MIT_SYNTHESIS_ENGINE=soulx` until the Phase 0 spike and Phase 3 bake-off pass both the automated verifier ($\pm 35\text{¢}$ / $\ge 70\%$ frames across 65–330 Hz $\times$ 45/55/75 BPM) and clinician listening checks.