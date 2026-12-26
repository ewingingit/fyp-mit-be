# SoulX-Singer Implementation — MIT Intoned Sentence Generation

> **Status: implemented.** **SoulX-Singer** (`Soul-AILab/SoulX-Singer`, Apache 2.0) is the **sole renderer** for MIT intoned phrases, per the "Candidate C (GPU, True Zero-Shot SVS)" row in [alternatives.md](alternatives.md). The former Kokoro-82M + Praat synthesis pipeline has been removed. When the GPU sidecar is unavailable, unreachable, busy, or its model is not loaded, `POST /api/v1/phrases` returns **503 `SYNTHESIS_UNAVAILABLE`** — there is no fallback renderer. §10 at the end lists how to host the model on your device.

## 1. Goal & Non-Goals

**Goal:** generate the same `POST /api/v1/phrases` reference WAV (16 kHz mono 16-bit PCM, exactly N beats, syllable onsets on the `bpm` grid, per-syllable F0 = calibrated `PitchTargets(low_hz, high_hz)`) with SoulX-Singer. It replaced the former Kokoro+Praat slicing/stretching pipeline, which has been removed.

**Non-goals:** changing the public API, the syllable/stress planner, calibration flow, Supabase schema contracts (beyond the additive synthesis-engine/prompt columns and the drop of the legacy `vocal_calibrations.kokoro_voice` column in §8), or the Phase 3–5 scoring pipeline. SoulX output must pass the existing `verify_rendered_phrase()` gate before anything is stored.

**Success criteria** (inherited from [alternatives.md](alternatives.md) §1, plus the existing verifier):

| # | Criterion | Existing gate / contract |
| :--- | :--- | :--- |
| 1 | Per-syllable F0 tracks arbitrary `low_hz/high_hz` in `[65, 330]` Hz (up to ~392 Hz) | `verify_rendered_phrase()`: steady-state core median within ±35¢, ≥70% of core frames within ±50¢ |
| 2 | Zero voice setup (no voicebank/fine-tuning) | Clean 5–10 s clinician prompt clips (zero vibrato, dry close-mic) + metadata (§6.2) |
| 3 | Strict legato, clear consonants, warm sing-speaking | Continuous mid-word voicing (`1.0` fill) + `0.92–0.95` fill at phrase/word boundaries |
| 4 | Adjustable tempo | `bpm` already threaded end-to-end (30–200, default 55) |
| 5 | Explicit per-syllable control | Score plan built from `SyllablePlan` + `PitchTargets`, never a text prompt |

## 2. What Changes, What Doesn't

Everything upstream of waveform rendering stays identical. Only the renderer behind a new protocol is swapped:

```text
SHARED PLANNER (unchanged)
POST /api/v1/phrases ─► SyllableStressService.plan(text, bpm)
                     ─► PitchTargets (default 130.8/155.6 Hz or calibration)
                     ─► per-syllable (text, stress, onset_ms, target_hz)

SOULX-SINGER RENDERER (sole path)
  Score-plan builder (§5): plan + targets
    ─► SoulX metadata JSON (phoneme units, note_pitch, durations, smoothed F0 contour)
    ─► GPU sidecar (§6) ─► 24 kHz WAV
    ─► resample 24k→16k, trim/pad + micro-fade
    ─► loudness normalize (RMS/LUFS)
    ─► verify_rendered_phrase() ─► encode_wav_bytes()
    ─► upload to Supabase `phrases` bucket ─► insert row
```

The former `BaseTts` seam (`backend/app/services/tts_base/tts_base.py`) is not the right abstraction for SoulX — its contract is `synthesize(text) -> speech`, but SoulX needs a **score** (per-syllable phonemes/pitch/durations), not just text. The renderer seam is at `IntonedSynthesisService.synthesize()` in `backend/app/services/intoned_synthesis/intoned_synthesis.py`, behind the `IntonedRenderer` protocol (§4). SoulX-Singer is the only renderer; the former Kokoro+Praat path is removed and there is no fallback.

## 3. Upstream Findings That Shape the Design

Verified against `Soul-AILab/SoulX-Singer@main` (inference code — pin and record the upstream commit you deploy; this repo moves fast):

1. **Input is metadata JSON, not text.** `cli/inference.py` takes `--prompt_wav_path`, `--prompt_metadata_path`, `--target_metadata_path`, `--phoneset_path`, `--control score|melody`, `--auto_shift`, `--pitch_shift`, `--fp16`, and writes `generated.wav` at **24 kHz** (`sample_rate: 24000`, `hop_size: 480` ⇒ 20 ms frames). Each segment is:
   ```json
   [{
     "index": "vocal_0_6900", "language": "English",
     "time": [0, 6900],
     "duration":   "0.16 0.24 0.32 ...",
     "text":       "<SP> Who says ... <SP>",
     "phoneme":    "<SP> en_HH-UW1 en_S-EH1-Z ... <SP>",
     "note_pitch": "0 68 67 65 ... 0",
     "note_type":  "1 2 2 2 ... 1",
     "f0":         "0.0 0.0 382.7 ..."
   }]
   ```
   `duration`, `phoneme`, `note_pitch`, `note_type` are parallel space-separated lists (one entry per **unit**); `f0` is a per-frame (20 ms) contour. `<SP>` = silence unit (`note_pitch 0`). English phonemes are `en_`-prefixed CMU-style tokens with stress digits, hyphen-joined per unit (`en_P-R-IH1-T-IY0` = "pretty"). Processed by `soulxsinger/utils/data_processor.py`.
2. **Score mode quantizes pitch to semitones — melody mode does not (use melody as primary).** In score mode, `note_pitch` is parsed with `int(x)` and embedded per integer MIDI note, so a calibrated 100 Hz becomes MIDI 43 (98.0 Hz, −35¢) — the worst case is ±50¢, which can fail our ±35¢ median gate for arbitrary patient calibrations. In **melody mode the model conditions on the frame-level `f0` contour** instead: F0 is binned at 20¢ resolution (`f0_to_coarse`, range C1 ≈ 32.7 Hz upward), so any Hz in `[65, 392]` lands within ~10¢. The metadata still must contain an integer `note_pitch` list (the processor parses it regardless; melody mode ignores it), so the builder emits nearest-MIDI ints anyway. **Implementation: `control=melody` is the production path; `control=score` is kept only for A/B** (it is exact for the default 130.8 Hz = C3 / 155.6 Hz ≈ Eb3 melody).
3. **`--auto_shift` must be OFF.** The upstream example script passes `--auto_shift`, which shifts the whole target contour so its median matches the *prompt singer's* median pitch (in 100¢ steps). That silently destroys calibrated targets. Our sidecar hardcodes `auto_shift=False, pitch_shift=0`.
4. **The prompt is a wav + metadata pair, not a wav alone.** `cli/inference.py` loads the *first* prompt segment's metadata (phonemes, durations, note pitches, frame F0) and truncates the prompt waveform to `min(mel_frames, len(f0)) × hop`. Upstream generates that metadata with its heavy preprocess pipeline (vocal separation + ASR + RMVPE F0 + ROSVOT note transcription). §6.2 describes building it by hand from a known script instead — Phase 0 must validate that hand-built prompt metadata sounds as good as upstream's `en_prompt.json`.
5. **Units are words in the examples, but MIT needs syllables.** A word like "pretty" is one unit/one note in `en_target.json`. MIT requires per-syllable pitch *within* a word ("wa-ter": high/low). The builder therefore splits words into syllable units (one `en_` phoneme string per syllable). The model's repeated-token patterns in the examples suggest this is supported, validated by the Phase 0 spike question S2 (§8), with a fallback (word-level units with pitch = first syllable, only acceptable if bake-off listening passes — it shouldn't).
6. **Dependencies are pinned old and heavy — separate environment, never the backend venv.** Upstream `requirements.txt`: Python 3.10 (per README), `torch==2.2.0`, `torchaudio==2.2.0`, `numpy<2.0.0`, `nemo_toolkit==2.6.1`, `funasr`, `sageattention`, `pyworld`, and other heavy pinned packages. Our backend runs Python 3.12 with unpinned `torch`. Installing SoulX into `backend/requirements.txt` would create a dependency fight, so SoulX runs as a **separate GPU sidecar process** (§6) that the CPU-only FastAPI backend calls over localhost HTTP.
7. **VRAM:** SVS inference only ≈ 12 GB (upstream issue #16, RTX 4090); running the transcription/preprocess models *on top* ≈ 22 GB. Your RTX 5060 Ti has 16 GB — SVS-only fits, SVS+preprocess simultaneously does not (see §10).

## 4. Backend Integration Design

### 4.1 New seam: `IntonedRenderer` protocol

New module `backend/app/services/soulx_singer/` (no torch, no GPU code — safe in the backend venv):

| File | Contents |
| :--- | :--- |
| `score.py` | Pure builder: `build_soulx_metadata(plan, pitch_targets, bpm, *, fill_ratio, control, glide_ms) -> dict` (§5). No I/O, fully unit-testable without a GPU. |
| `phonemes.py` | CMU/g2p phoneme-sequence → per-syllable `en_` strings, plus optional onset-consonant pre-unit splitting (§5.2). |
| `renderer.py` | `IntonedRenderer` Protocol, `HttpSoulXRenderer` (calls sidecar with deterministic seed and pitch-matched prompt selection), `FakeSoulXRenderer` (deterministic synthetic 24 kHz output for tests, mirroring `SyntheticTts` in `tts_base.py`), and `get_intoned_renderer()` factory reading env (§4.3). |

`IntonedSynthesisService.synthesize()` runs the SoulX path after the plan/targets computation:

```python
prompt_id = select_soulx_prompt(targets)                              # pitch-tiered auto-selection (§6.2)
seed = derive_deterministic_seed(text, bpm, targets)                  # reproducible A/B renders
metadata = build_soulx_metadata(plan, targets, bpm)
samples24k = renderer.render(
    metadata, prompt_id=prompt_id, control=..., seed=seed, cfg=...
)                                                                     # may raise SynthesisDependencyError / SynthesisError
samples = resample_to_sample_rate(samples24k, 24_000, AUDIO_SAMPLE_RATE_HZ)
samples = fit_exact_beats(samples, syllable_count, bpm, fade_ms=10)   # trim/pad to N×beat at 16 kHz + cosine micro-fade
samples = normalize_loudness(samples)                                 # consistent RMS/LUFS across BPMs & calibrations
verify_rendered_phrase(samples, ...)                                  # shared gate, unchanged
# common tail unchanged: encode_wav_bytes -> IntonedPhraseAudio
```

`fit_exact_beats` reuses the same duration math as the verifier (`T_BEAT_MS` at 55 BPM, else `beat_ms_for_bpm`) so output duration is exactly N beats before verification, and applies a **5–15 ms cosine fade-in/fade-out** on any trimmed boundary to eliminate audible clicks when a final syllable is still decaying. `normalize_loudness` ensures uniform volume across BPMs and pitch calibrations. SoulX-Singer is the sole renderer; the former Kokoro+Praat path has been removed and there is no fallback.

### 4.2 Router wiring (`backend/app/routers/phrases.py`)

- `IntonedSynthesisService(stress_service=SyllableStressService(), renderer=get_intoned_renderer())` is constructed for every phrase render; SoulX is the only renderer (there is no engine selector or base-TTS construction).
- Error mapping: sidecar unreachable/not-loaded/busy → `SynthesisDependencyError` → **503 `SYNTHESIS_UNAVAILABLE`**; bad output/pitch fail → `SynthesisError` → **500 `SYNTHESIS_FAILED`**, no phrase row marked ready (existing cleanup logic).
- Synthesis runs via `run_in_threadpool`, so a blocking HTTP call to the sidecar (timeout §4.3) does not stall the event loop. No asyncio plumbing changes.
- **Cache isolation:** the phrase-reuse check in `create_phrase_endpoint` keys on `(text, bpm, calibration_id, target_low/high, prompt, synthesis_engine, soulx_prompt_id)`; a SoulX cache hit also requires the same `soulx_prompt_id`. Migration `20261221000001_synthesis_engine.sql` adds nullable `phrases.synthesis_engine` and `phrases.soulx_prompt_id` (backfilling legacy rows to `kokoro`); migration `20261222000000_drop_kokoro_voice.sql` drops the deprecated `vocal_calibrations.kokoro_voice` column. Migrations live under `backend/app/db/supabase/migrations/`.

### 4.3 Configuration (SoulX-only backend env vars)

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `SOULX_ENDPOINT` | `http://127.0.0.1:8010` | GPU sidecar base URL (§6). Loopback only — see §10. |
| `SOULX_PROMPT_ID` | `auto` | `auto` selects the pitch-tiered clinician prompt closest to the patient's midpoint (`clinician_low` ~90.8 Hz, `clinician_mid` ~130.2 Hz, `clinician_high` ~221.2 Hz), or specify an explicit prompt ID (§6.2). |
| `SOULX_CONTROL` | `melody` | `melody` (primary, §3.2) or `score` (A/B). |
| `SOULX_CFG` | `2.5` | Classifier-free guidance scale (upstream default `3.0`; test `1.5–2.5` for warmer sing-speaking). |
| `SOULX_TIMEOUT_S` | `120` | Per-request HTTP timeout (includes sidecar queue wait). |

There is no engine-selector or fallback env var: SoulX-Singer is always used. If the sidecar is down or not loaded, `POST /api/v1/phrases` returns **503 `SYNTHESIS_UNAVAILABLE`**.

Sidecar-only vars (`SOULX_HOME`, `SOULX_MODEL_PATH`, `SOULX_PROMPTS_DIR`, `SOULX_DEVICE=cuda`, `SOULX_FP16=1`) live in the sidecar's own env (§6, §10) — not in `backend/.env.example`, and **nothing** SoulX-related is added to `backend/requirements.txt` (the backend HTTP client uses stdlib `urllib`, so no new dependency is needed).

### 4.4 Files touched (implemented summary)

| Action | Path |
| :--- | :--- |
| Create | `backend/app/services/soulx_singer/{__init__,score,phonemes,renderer}.py` |
| Create | `backend/app/scripts/preview_soulx_intoned.py` (supports `--bpm` / `--calibration-matrix` / `--comfortable-f0-hz` / `--fake`; writes WAVs to temp dir, never uploads) |
| Create | `soulx_service/` at repo root — sidecar app, its own `requirements.txt` (upstream pins), prompt-asset builder tool (§6). The upstream SoulX-Singer checkout itself lives **outside** this repo (§10). |
| Modify | `backend/app/services/intoned_synthesis/intoned_synthesis.py` (SoulX-only render path + micro-fade + loudness norm, §4.1), `backend/app/routers/phrases.py` (renderer wiring, cache key, §4.2), `backend/app/db/schemas.py` + Supabase migrations (`20261221000001_synthesis_engine.sql`, `20261222000000_drop_kokoro_voice.sql`), `backend/.env.example`, `README.md` tuning section |
| Untouched | `syllable_stress.py`, `comfortable_pitch.py`, DTOs, scoring/evaluation services, storage paths (`{phrase_id}/ref_55bpm.wav`) |

## 5. Score/Metadata Builder Spec (`score.py` + `phonemes.py`)

Pure function of `(SyllablePlan, PitchTargets, bpm, fill_ratio=LEGATO_FILL_RATIO, control, glide_ms=60)`. Output: a one-segment SoulX metadata dict (§3.1) plus the prompt-independent fields the sidecar needs.

### 5.1 Unit layout (boundary-aware legato beat grid)

To preserve true MIT legato phrasing without choppy mid-word glottal stops or breath resets, **do not insert `<SP>` gaps between syllables of the same word** (and optionally omit `<SP>` between tightly connected words within short phrases):

- **Mid-word syllable transitions:** `fill_ratio = 1.0` (full beat duration, e.g., `1.0909 s` at 55 BPM) with consecutive syllable units touching directly (no `<SP>`).
- **Word / phrase boundaries & trailing pad:** use `fill_ratio = 0.92–0.95` followed by a `<SP>` gap unit of `(1 − fill_ratio) × beat` so total duration remains exactly `N × beat_seconds` (`time = [0, N × beat_ms]`).
- For `<SP>`: `note_pitch = 0`, `note_type = 1`.
- For syllable units: `note_pitch = round(69 + 12·log2(target_hz/440))` (nearest MIDI int; required by the parser even in melody mode), `note_type = 2` — **to be confirmed by spike S1** (§8).

```json
// "I want water", default targets (I=low, want=high, wa=high, ter=low), 55 BPM, melody control
// Note: no <SP> between "wa" and "ter" for continuous mid-word legato
[{
  "index": "mit_4syl_55bpm", "language": "English", "time": [0, 4363],
  "duration":   "1.0036 0.0873 1.0036 0.0873 1.0909 1.0036 0.0873",
  "text":       "I <SP> want <SP> wa ter <SP>",
  "phoneme":    "en_AY1 <SP> en_W-AH1-N-T <SP> en_W-AO1 en_T-ER0 <SP>",
  "note_pitch": "48 0 51 0 51 48 0",
  "note_type":  "2 1 2 1 2 2 1",
  "f0":         "130.8 ×50frames 0.0 ×4frames 155.6 ×50frames 0.0 ×4frames 155.6 ×53frames [S-curve glide 3frames] 130.8 ×48frames 0.0 ×4frames"
}]
```

### 5.2 Phonemes per syllable (`phonemes.py`)

`SyllableStressService` returns letter syllables + stress booleans, **not** phonemes, so a small builder reuses the already-installed `cmudict`/`g2p_en` (same backends as `CmuDictSyllabificationBackend`):

1. Per word, get the ARPAbet sequence (CMU preferred; the existing variant-choice rule prefers the pronunciation whose vowel count matches the letter syllable count; `g2p_en` fallback for OOV).
2. Split the sequence into syllables at vowel nuclei (`CMU_VOWELS`): consonants before a vowel belong to that syllable (onset); consonants after the last vowel close the final syllable.
3. **Optional onset-consonant pre-unit split:** because SoulX spreads phonemes across the full unit duration (~1.0 s), include a configurable option to isolate unvoiced/plosive onset clusters (e.g., `P`, `T`, `K`, `S-T`) into short fixed pre-units (60–90 ms) so the sustained vowel carries the pitch cleanly without consonant smearing.
4. Format each syllable as `en_` + hyphen-joined phonemes **keeping CMU stress digits** (`en_T-ER0`). Function-word pitch forcing still comes from the plan's stress flags — phoneme stress digits are pronunciation data, not pitch.
5. **Hard validation:** phoneme-syllable count must equal the plan's syllable count for that word, and every token must match the upstream English phoneset shape. On any mismatch/OOV failure: raise `PhonemeError`; the backend maps it to **500 `SYNTHESIS_FAILED`** (no fallback renderer). Never emit `<UNK>` or invented phonemes.

### 5.3 F0 contour (melody control with S-curve glides)

Frame rate = `24000 / 480 = 50 fps`. Per unit, `frames = round(duration × 50)`:

- **Smoothed voiced transitions (default):** Instead of instantaneous step-function jumps between adjacent voiced syllables (which can trigger pitch artifacts or robotic attacks), apply a **40–80 ms (2–4 frame) cosine/S-curve pitch ramp** from the previous syllable's `target_hz` to the current `target_hz`.
- **Verifier-safe steady-state core:** Keep the middle **70–80%** of each syllable strictly flat at `target_hz` so the smoothed glides never jeopardize `verify_rendered_phrase()` (±35¢ steady-state core median, ≥70% frames within ±50¢).
- `<SP>` unit: `0.0` frames.
- Concatenated contour length ≈ `total_frames`; the processor truncates to `min(mel_frames, len(f0))`, and §4.1 pads/trims the decoded audio to the exact beat grid regardless.

Score control reuses the identical metadata (the sidecar just switches `control`; `f0` is ignored and `note_pitch` drives).

### 5.4 Known builder risks (all Phase-0 questions, §8)

- **Consonant smearing:** the processor spreads a unit's phonemes across its whole duration (cycling `<BOW>…<EOW>`), so a 1.0 s syllable may elongate plosives/fricatives. Singing-trained, so it may instead produce natural short consonants + sustained vowel — listening decides; mitigation: enable the onset-consonant pre-unit split (§5.2).
- **Attack timing & P-center alignment:** humans perceive the musical "beat" of sung speech at the **vowel onset (P-center)**, not the start of a leading consonant cluster (e.g., `S-T` in "stop"). Additionally, the model may add a small lead-in before the first phoneme. If Phase 0 measures systematic onset drift > ~50 ms or sluggish rhythmic feel at 55 BPM, add a measured fixed offset correction (leading `<SP>` adjustment) or let onset consonants slightly lead the beat grid so the vowel nucleus lands squarely on the beat — stored `syllable_onsets_ms` never changes.
- **Extreme pitch targets (65–100 Hz or 300+ Hz):** far outside a single prompt's natural range will degrade timbre and pitch accuracy (auto-shift is off by design). Mitigation: 2–3 pitch-tiered clinician prompts auto-selected by midpoint (§6.2).

## 6. GPU Sidecar Service (`soulx_service/`)

A small FastAPI app running in the **upstream SoulX Python 3.10 environment**, importing `soulxsinger` from a SoulX checkout (`SOULX_HOME`, added to `sys.path`). It loads the model **once at startup** (`cli/inference.build_model`, FP16 on CUDA) — never per-request subprocess (a 12 GB checkpoint reload per phrase is minutes of latency).

| Endpoint | Behaviour |
| :--- | :--- |
| `GET /health` | `{status, model_loaded, device, control, vram_used_mb}` — backend/preview scripts gate on `model_loaded`. |
| `POST /v1/synthesize` | Body: `{prompt_id, control, seed, cfg, segments:[metadata…]}`. Single-flight `threading.Lock` (one model, one inference at a time; others queue until timeout). Sets deterministic torch/numpy seed before inference. Per prompt: `DataProcessor.process(prompt_meta, prompt_wav)` (cached per `prompt_id`), then `model.infer(..., auto_shift=False, pitch_shift=0, n_steps=32, cfg=cfg, use_fp16=True)` per segment, merged by `time[]` like upstream `process()`. Returns `audio/wav` 24 kHz. |

Errors: unknown `prompt_id` → 404; busy/model-not-ready → 503 with `Retry-After`; inference exception → 500. The backend renderer maps these to `SynthesisDependencyError` (503) / `SynthesisError` as in §4.2. Bind **127.0.0.1 only** (no auth in MVP; it is a localhost appliance, §10).

### 6.1 Backend renderer (`HttpSoulXRenderer`)

`POST {SOULX_ENDPOINT}/v1/synthesize` with the §5 metadata, deterministic `seed`, and `cfg`; decode the returned WAV with the existing `decode_wav_bytes()` (`audio_utils.py`); assert sample rate 24 kHz, non-silent, finite — else `SynthesisError`. Log engine/prompt/control/cfg/seed/latency per render.

### 6.2 Prompt assets (MIT-optimized, pitch-tiered)

`soulx_service/prompts/<prompt_id>/{prompt.wav, prompt.json}` (24 kHz mono wav; JSON = one §3.1 segment whose durations sum to the wav length and whose `f0` is frame-aligned at 50 fps). `prompt_id` is resolved under this directory with traversal guarding.

- **Phase 0:** copy upstream `example/audio/en_prompt.mp3/.json` (converted to wav) as a baseline reference for the spike, alongside your first hand-built MIT clinician prompt.
- **Production recording guidelines:** zero-shot SVS transfers vibrato, breathiness, and phrasing directly from the prompt. Record your clinician (with consent) delivering a 5–10 s clip with:
  - **Zero vibrato** (straight-tone, warm sing-speaking — not pop singing).
  - **Steady slow legato** and clear consonant articulation.
  - **Dry, close-mic acoustics** (no room reverb or background noise).
  - Known script, e.g., two slow renditions of *"I want water / I want some water / I want to sleep"*.
- **Metadata builder:** build `prompt.json` with `soulx_service/tools/build_prompt_metadata.py`: phonemes from §5.2 over the known script, word/syllable durations from energy/VAD segmentation of the wav, frame F0 via `librosa.pyin` (same approach as `comfortable_pitch.py`, hop 480 @ 24 kHz), `note_pitch` = nearest MIDI per unit, `note_type=2`.
- **Pitch-tiered prompts (Phase 0/1):** prepare 2–3 prompts covering the full patient calibration range (e.g., `clinician_low` ~90.8 Hz male, `clinician_mid` ~130.2 Hz, `clinician_high` ~221.2 Hz female). When `SOULX_PROMPT_ID=auto`, the backend automatically selects whichever prompt's median F0 is closest to the patient's calibrated midpoint `(low_hz + high_hz) / 2`.

## 7. Testing

- **Unit (no GPU, CI-safe):** `test_soulx_score.py` — builder invariants: parallel-list lengths equal; durations sum to `N × beat` for 45/55/75 BPM; no `<SP>` between mid-word syllables; `note_pitch` ints incl. 65 Hz→36 and 392.4 Hz→67; F0 contour length/targets and S-curve glide bounds (middle 70–80% flat); phoneme syllable-count mismatch raises; `en_` format; onset-split pre-unit durations. `test_soulx_renderer.py` — `FakeSoulXRenderer` through `IntonedSynthesisService` (exact N-beat 16 kHz WAV, micro-fade applied, loudness normalized, verifier passes); pitch-tiered prompt auto-selection; HTTP renderer against a stub transport (503 mapping, garbage-audio rejection). Extend `test_phrases_api.py` — SoulX render with fake renderer stores/uploads with `synthesis_engine="soulx"` + `soulx_prompt_id`; sidecar down → 503 `SYNTHESIS_UNAVAILABLE` and no DB row; cache is isolated by `synthesis_engine`/`soulx_prompt_id`.
- **Manual/GPU (never in CI):** `preview_soulx_intoned.py` matrix (100/130.8/170/240 Hz × 45/55/75 BPM, `--calibration-matrix` or `--comfortable-f0-hz`), plus per-render measurements: median cents error per syllable, voiced coverage %, onset drift vs grid, end-to-end latency, sidecar peak VRAM.
- **Regression:** full existing suite must stay green using `FakeSoulXRenderer` (SoulX is the only render path; no real sidecar/GPU/env required in unit tests).

## 8. Implementation Status (Phased Checklist)

**Phase 0 — Upstream spike (completed during implementation; requires the GPU host, §10 steps 1–5).**
Run upstream `example/infer.sh` (en demo) in both `--control score` and `--control melody` (without `--auto_shift` for the latter) to smoke-test the install. MIT metadata for "I want water", "Sleepy", "I want some water" across 65/100/130.8/170/240/330 Hz and 45/55/75 BPM. Validation questions:
- **S1** `note_type` for a single-note syllable: 1 vs 2 — which sounds/A-Bs correctly?
- **S2** Syllable-split units without mid-word `<SP>` (§5.1/§5.2) vs word units: does mid-word pitch change work smoothly and stay intelligible?
- **S3** Melody (with 60 ms S-curve glide vs flat step) vs score mode at default and at an off-semitone calibration (e.g. 100 Hz): cents error vs the ±35¢ gate.
- **S4** Consonant clarity at ~1.0 s syllables (with and without onset-cluster pre-unit split); onset drift / P-center feel; leading/trailing silence.
- **S5** Hand-built zero-vibrato clinician prompt metadata (§6.2) vs upstream `en_prompt`, plus `cfg` sweep (`1.5 / 2.0 / 2.5 / 3.0`) for warmth vs intelligibility.
**Exit gate:** median error ≤35¢ and ≥70% frames ≤50¢ on the matrix (reuse `verify_rendered_phrase` logic via the preview script), intelligible consonants and smooth legato on listening, onset drift ≤50 ms.

**Phase 1 — Backend renderer (implemented).**
`score.py`, `phonemes.py`, `renderer.py` (with `FakeSoulXRenderer`, deterministic seeding, pitch-tiered prompt auto-selection), the SoulX render path in `intoned_synthesis.py` with exact-beat micro-fade + loudness normalization, `preview_soulx_intoned.py`, cache isolation (§4.2), and unit tests (§7). The renderer calls the §6 sidecar HTTP API (upstream webui is **not** an API).

**Phase 2 — Sidecar + prompts + persistence (implemented).**
`POST /v1/synthesize` + `/health` with model-loaded-once, deterministic seeding, and single-flight lock; production pitch-tiered clinician prompts via `build_prompt_metadata.py`; DB migrations for `synthesis_engine`/`soulx_prompt_id` + cache-key update, plus `20261222000000_drop_kokoro_voice.sql` dropping the legacy `vocal_calibrations.kokoro_voice` column; seeded starter phrases ("I want water", "Sleepy") rendered under SoulX.

**Phase 3 — Adoption (implemented, SoulX-only).**
SoulX-Singer is the **sole renderer**; the former Kokoro+Praat pipeline was removed and there is no engine selector or fallback flag. `POST /api/v1/phrases` uses SoulX always; sidecar downtime returns **503 `SYNTHESIS_UNAVAILABLE`**. `README.md` §"Tuning the generated sentence" documents the SoulX path.

**Phase 4 — Hardening (ongoing).**
Timeout/queue surfacing, structured logs (engine, prompt, control, cfg, seed, latency), pre-render cache for premade phrases (existing Supabase storage already gives zero-latency repeat playback), pin upstream commit, revisit `n_steps/cfg` for latency vs quality.

## 9. Risks & Open Questions

| Risk | Mitigation / where resolved |
| :--- | :--- |
| Score-mode semitone quantization breaks ±35¢ for arbitrary calibrations | Melody mode primary (§3.2); S3 in Phase 0 |
| `auto_shift` silently retunes to prompt pitch | Sidecar hardcodes off (§3.3); unit-test the request payload |
| Mid-word `<SP>` gaps cause choppy phrasing / glottal stops | Omit mid-word `<SP>` (`fill_ratio=1.0`, §5.1); S2 in Phase 0 |
| Hard F0 step jumps cause robotic attacks | 40–80 ms S-curve glides with 70–80% flat core (§5.3); S3 in Phase 0 |
| Long (1 s) syllables smear consonants | Optional onset-cluster pre-unit split (§5.2); S4 in Phase 0 |
| Prompt vibrato or range mismatch degrades MIT output | Zero-vibrato dry clinician prompts in 2–3 pitch tiers (§6.2); S5 in Phase 0 |
| Hard beat trims cause clicks or volume shifts | 5–15 ms cosine micro-fades + RMS/LUFS normalization (§4.1) |
| Windows install of pinned deps (`sageattention`, torch 2.2, NeMo) | WSL2 Ubuntu (§10); Docker fallback |
| Missing Linux compiler breaks `pyworld`/`webrtcvad` source builds (`Errno 13: 'g++'`) | `build-essential` in Step 3; conda-forge binaries as fallback (§10 Step 3.1) |
| Unbounded `pip install -U huggingface_hub` breaks pinned `transformers`/`tokenizers`/`gradio` | Keep `huggingface_hub<1.0`; verify with `pip check` (§10 Step 3) |
| `torch==2.2.0` (cu121) has no kernels for the RTX 5060 Ti (Blackwell, `sm_120`) | Verify at Step 5; if `no kernel image is available`, override to a cu128 torch build and re-validate. Sidecar downtime returns 503 `SYNTHESIS_UNAVAILABLE` (no fallback renderer). |
| 16 GB VRAM total leaves little headroom over ~12 GB SVS | FP16 on; close GPU apps; never run preprocess concurrently (§10) |
| Single-GPU sidecar = single concurrent render; latency under load | Lock + HTTP timeout; phrase caching (§8 Phase 4); acceptable for prototype |
| Upstream research code churn | Pin commit + model revision in Phase 0; sidecar isolates backend from upstream API |
| Voice-clone consent/ethics for clinician prompt | Recorded with consent, localhost-only serving, Apache-2.0 model terms |

---

## 10. Hosting the Model on Your Device — Your Steps

Tailored to this machine (checked 2026-12-21): **RTX 5060 Ti, 16,311 MiB VRAM**, driver/CUDA 13.4 (Windows side), 16 GB system RAM, Docker Desktop + WSL2 (default distro `docker-desktop`) already present, backend on Python 3.12. SVS-only inference (~12 GB VRAM) fits; the full transcription pipeline (~22 GB) does not run alongside SVS on this card — you don't need it (§6.2 builds prompt metadata by hand).

**Do not install SoulX into the backend venv.** It needs Python 3.10 + `torch==2.2.0` + `numpy<2` + NeMo/FunASR/SageAttention, which fight the backend's Python 3.12 stack. It runs in its own environment, ideally WSL2 Ubuntu (upstream scripts are `bash`, and SageAttention is painful on native Windows).

### Step 1 — Preflight (Windows PowerShell)

```powershell
nvidia-smi                                   # expect RTX 5060 Ti, ~16 GB total
Get-PSDrive C                                # ensure ≥20 GB free (env + weights)
```

Close GPU-heavy apps before sessions (Discord, Steam, Spotify, browsers were using ~2.3 GB of VRAM when checked) so ≥14 GB is free.

### Step 2 — Install WSL2 Ubuntu

```powershell
# PowerShell (Admin): installs Ubuntu; set a username/password when it asks
wsl --install -d Ubuntu-24.04
```

Reboot if prompted, then open **Ubuntu** and verify the GPU is visible inside WSL (Windows driver already installed — do **not** install a Linux display driver):

```bash
nvidia-smi    # should show the RTX 5060 Ti
```

### Step 3 — SoulX environment + code (inside Ubuntu, outside this repo)

```bash
# build-essential is REQUIRED: pyworld and webrtcvad compile from source.
# Do NOT install python3.10-dev — Ubuntu 24.04 has no such package; the conda
# env already provides the headers (-I$CONDA_PREFIX/include/python3.10).
sudo apt update && sudo apt install -y git ffmpeg build-essential
# Miniforge (conda) if not present:
curl -L https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -o /tmp/miniforge.sh
bash /tmp/miniforge.sh -b -p ~/miniforge3 && ~/miniforge3/bin/conda init bash && source ~/.bashrc

conda create -n soulxsinger -y python=3.10
conda activate soulxsinger
which python && python -V                 # must be .../envs/soulxsinger/bin/python, 3.10.x
git clone https://github.com/Soul-AILab/SoulX-Singer.git ~/SoulX-Singer
cd ~/SoulX-Singer && git rev-parse HEAD   # record this commit in docs/soul-singerX.md notes
python -m pip install -r requirements.txt 2>&1 | tee ~/soulx-install.log   # long (NeMo, FunASR, ...)
# Do NOT run `pip install -U huggingface_hub`: hub 2.x breaks the pinned
# transformers 4.41.2 / tokenizers 0.19.1 / gradio 6.3.0. Keep whatever version
# requirements.txt resolved (it is <1.0 by transformers' own constraint):
python -m pip show huggingface_hub | head -2   # Version must be 0.x, not 2.x
python -m pip check                       # should report "No broken requirements found."
```

If `sageattention` fails to build, note the exact error — that's the known Windows/WSL friction point; try Docker (Step 9) before patching upstream.

#### Step 3.1 — Install gotchas (observed on 2026-12-21)

| Symptom | Root cause | Fix |
| :--- | :--- | :--- |
| `ModuleNotFoundError: No module named 'torch'` when running `bash example/infer.sh` | `infer.sh` activates nothing; the shell was still in conda `base`, which has no SoulX deps | `conda activate soulxsinger`, then check `which python` prints `.../envs/soulxsinger/bin/python` |
| `pip show torch` → "Package(s) not found" **after** activating `soulxsinger` | the `pip install -r requirements.txt` run never completed (it aborted on the compiler error below) | re-run the install after installing `build-essential`; always use `python -m pip`, not bare `pip` |
| `Building wheel for pyworld / webrtcvad … error: [Errno 13] Permission denied: 'g++'` (or `'gcc'`) | no Linux compiler in WSL (`build-essential` was missing), or a Windows-side `gcc`/`g++` is shadowing it via WSL interop | `sudo apt install -y build-essential`; `which -a gcc g++` must list `/usr/bin/gcc` first — if `/mnt/c/...` wins, run `export PATH=$(echo "$PATH" \| tr ':' '\n' \| grep -v '/mnt/' \| paste -sd:)`; conda-forge fallback: `conda install -c conda-forge pyworld webrtcvad -y` |
| `Unable to locate package python3.10-dev` | Ubuntu 24.04 ships Python 3.12; `python3.10-dev` does not exist there. `apt` aborts the whole transaction on an unknown package, so `build-essential` is **not** installed either | drop `python3.10-dev`; the conda env's Python 3.10 headers are what the builds use |
| `gradio … requires huggingface-hub<2.0`, `tokenizers … requires huggingface-hub<1.0`, `transformers … requires huggingface-hub<1.0` (after `pip install -U huggingface_hub` installed 2.8.0) | unbounded `-U` upgrade of a shared dependency past the pins of `transformers 4.41.2` / `tokenizers 0.19.1` | `python -m pip install "huggingface_hub<1.0"`, then `python -m pip check`; if `transformers` then fails to import, `python -m pip install --force-reinstall -r requirements.txt` to restore pip's original resolution |

After any of these fixes, continue the install with `python -m pip install -r requirements.txt 2>&1 | tee -a ~/soulx-install.log | tail -40` and re-check the tail before moving on.

### Step 4 — Download weights (SVS only; skip the Preprocess models for now)

```bash
cd ~/SoulX-Singer
hf download Soul-AILab/SoulX-Singer --local-dir pretrained_models/SoulX-Singer
# older huggingface_hub (<0.34) has no `hf` command; equivalent:
#   huggingface-cli download Soul-AILab/SoulX-Singer --local-dir pretrained_models/SoulX-Singer
# gives pretrained_models/SoulX-Singer/model.pt (+ svc weights you can ignore)
# NOT needed yet: SoulX-Singer-Preprocess (only for upstream auto-transcription of prompts)
```

### Step 5 — Smoke-test upstream (Phase 0 entry)

```bash
conda activate soulxsinger
cd ~/SoulX-Singer
# 1. Environment gate — the #1 cause of "No module named 'torch'" is running in conda base.
which python && python -V
python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_capability())"
# 2. GPU kernel gate — see the Blackwell note below before trusting step 1's output.
python -c "import torch;print(torch.zeros(8,device='cuda')+1)"
# 3. Smoke test
bash example/infer.sh        # score-mode English demo → example/generated/music/generated.wav
python webui.py              # optional: browser UI to hear prompt/target behaviour
nvidia-smi                   # note peak VRAM (~12 GB expected) and generation time
```

Play the WAVs. This validates GPU + weights before any MIT code exists. (The example's `--auto_shift` is fine for a demo; our service never uses it, §3.3.)

> **Blackwell (`sm_120`) checkpoint — unverified until this step passes.** The RTX 5060 Ti is Blackwell, and upstream pins `torch==2.2.0`, whose default Linux wheels are CUDA 12.1 builds supporting up to `sm_90`. They can install cleanly and then fail at first kernel launch with `no kernel image is available for execution on the device`. If step 1 prints capability `(12, 0)` and step 2 raises, the cause is the torch pin, **not** the weights or the sidecar: install a CUDA 12.8 build (`python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128`), then re-run steps 1–2 and the smoke test. Record the working versions in this doc's notes and pin them in a local constraints file so a later `pip install -r requirements.txt` cannot silently downgrade them back to the cu121 build; upstream `sageattention` may need a rebuild against the newer torch. Docker (Step 9) does **not** avoid this — it installs the same `torch==2.2.0` pin.

### Step 6 — Run the sidecar (WSL Ubuntu terminal)

`SoulX-Singer` is the sole renderer, so this sidecar must be running (and `/health` must report `model_loaded:true`) before `POST /api/v1/phrases` can synthesize. It loads the model once at startup (~1–2 min, ~12 GB VRAM); keep the terminal alive (`tmux` / `nohup … &`), and place prompt assets under `soulx_service/prompts/<prompt_id>/`.

1. Enter WSL + right env.
```bash
conda activate soulxsinger
```
Check env real: `which python && python -V` must show `.../envs/soulxsinger/...`, Python 3.10.

2. Go repo `soulx_service/` dir.
- Repo on Windows drive: use WSL path, e.g. `cd /mnt/c/Users/User/Coding\ Projects/MITApp-be/soulx_service`
- Or copy/sync folder into WSL home if you want pure-Linux path. Either fine, same files.

3. Point sidecar at upstream model + prompt folder.
```bash
export SOULX_HOME=~/SoulX-Singer
export SOULX_MODEL_PATH=~/SoulX-Singer/pretrained_models/SoulX-Singer/model.pt
export SOULX_PROMPTS_DIR=$PWD/prompts
```
`SOULX_HOME` = upstream clone (code import source). `SOULX_MODEL_PATH` = downloaded `model.pt`. `SOULX_PROMPTS_DIR` = your prompt assets.

4. Start sidecar (model load once).
```bash
uvicorn app:app --host 127.0.0.1 --port 8010
```
Wait ~1-2 min. GPU eat ~12 GB VRAM. Keep this terminal alive (or run in `tmux` / `nohup ... &`).

5. Health check, second terminal.
```bash
curl http://127.0.0.1:8010/health
```
Want JSON like `{"status":"ok","model_loaded":true,...,"control":"melody"}`. `model_loaded:true` = ready.

**Meaning**
- Sidecar = small FastAPI GPU service. Load model once at startup, serve `/v1/synthesize`.
- Backend (Windows) later call `http://127.0.0.1:8010` (Step 7). WSL localhost forward make that work.
- If PC sleep / WSL die / terminal close -> sidecar gone. Restart it (steps 1–5 above) and wait for `model_loaded:true`; phrase requests return 503 `SYNTHESIS_UNAVAILABLE` until then.

**Quick fail checks**
- `No module named torch/soulxsinger` -> wrong env or bad `SOULX_HOME`.
- Health not ready long time -> watch load logs; check `nvidia-smi` VRAM/free.
- Port clash -> change port, but then match `SOULX_ENDPOINT` in backend `.env`.

### Step 7 — Point the backend at it (Windows PowerShell)

In `backend/.env` add (defaults shown; SoulX is the only renderer, with no engine-selector or fallback flag):

```dotenv
SOULX_ENDPOINT=http://127.0.0.1:8010
SOULX_PROMPT_ID=auto
SOULX_CONTROL=melody
SOULX_CFG=2.5
SOULX_TIMEOUT_S=120
```

WSL2 forwards `localhost` to Windows by default, so the Windows FastAPI backend can reach the WSL sidecar at `127.0.0.1:8010` — verify with `curl http://127.0.0.1:8010/health` in PowerShell; restart the backend (`uvicorn app.main:app --port 8000` from `backend/`) after changing `.env`. Then `POST /api/v1/phrases` renders via SoulX (sidecar down/not loaded ⇒ 503 `SYNTHESIS_UNAVAILABLE`, no half-written phrases and no fallback).

### Step 8 — Day-to-day operations

1. **Start order:** WSL sidecar first (wait for `/health` `model_loaded:true`), then the backend. If the PC slept or WSL shut down, the sidecar is gone — restart it and wait for `/health` to report `model_loaded:true`; the backend returns 503 `SYNTHESIS_UNAVAILABLE` in the meantime rather than fabricate audio or fall back.
2. **One render at a time** — the sidecar serializes GPU inference; a phrase takes seconds once the model is warm, queueing behind an in-flight render. Repeat phrases are served from Supabase cache, so steady-state latency is ~0.
3. **Watch VRAM:** `nvidia-smi` in WSL/Windows during a render; if you OOM, close the apps from Step 1, confirm FP16 is on, and don't run anything else CUDA. Never run the upstream preprocess/transcription models while the sidecar holds the GPU (~22 GB combined > 16 GB).
4. **RAM is 16 GB total** — model loading is the peak; close heavy Windows apps if loading stalls, and let the checkpoint finish loading before the first request.
5. **Bind loopback only** (`127.0.0.1`, as above). The sidecar has no auth; don't port-forward it or bind `0.0.0.0` on a shared network. The clinician prompt wav stays on your disk — the backend only sends its `prompt_id` string.
6. **Updating:** record the upstream commit (Step 3); upgrades = re-clone in the WSL env + re-run Step 5 smoke test before restarting the sidecar.
7. **Sidecar downtime / restart:** there is no emergency fallback renderer. If the sidecar stops, is loading, or WSL/PC slept, restart the sidecar (steps 1–5) and wait for `/health` `model_loaded:true`; `POST /api/v1/phrases` returns 503 `SYNTHESIS_UNAVAILABLE` until then.

### Step 9 — Optional alternative: Docker instead of conda-in-WSL

Docker Desktop is already installed with the `docker-desktop` WSL distro. If the conda env fights you (SageAttention/NeMo builds), containerize instead: build an image `FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04` (torch 2.2.0 wheels expect the CUDA 12.1 era; your 13.4 driver is forward-compatible), `pip install -r requirements.txt`, mount `~/SoulX-Singer/pretrained_models` and `soulx_service/prompts` as volumes, and run with `--gpus all -p 127.0.0.1:8010:8010`. Same env vars, same `/health` check. Only pursue this if Step 3 fails — conda-in-WSL is the simpler path for a single dev machine.