# Kokoro + Praat Intoned Synthesis Improvements (Historical / Superseded)

> **Historical document — superseded.** This document describes the former **Kokoro-82M + `praat-parselmouth`** intoned-synthesis pipeline, which has been removed from this codebase. **SoulX-Singer (GPU sidecar) is now the sole renderer**; see [soul-singerX.md](soul-singerX.md) for the implemented pipeline and [mit_intoned_speech_pipeline_architecture.md](mit_intoned_speech_pipeline_architecture.md) for the current architecture. The analysis and P0/P1/P2 recommendations below are retained for historical context only and are **not active work** on this codebase. When the SoulX sidecar is down, the API returns `503 SYNTHESIS_UNAVAILABLE` (no fallback renderer).

Alternative synthesis engines, cost comparisons, and migration research live in [alternatives.md](alternatives.md).

## 1. Historical Constraints

At the time, every proposed improvement to the former Kokoro+Praat pipeline had to preserve:

1. **Dynamic F0 calibration flexibility**: Intoned phrases must continue to adapt to any user's calibrated `PitchTargets(low_hz, high_hz)` across `[65, 330]` Hz (with `high_hz` up to ~`392.4` Hz under the `500.0` Hz analysis ceiling).
2. **Clear pronunciation**: Consonant bursts, fricatives, and vowel identity must remain crisp and intelligible for aphasia rehabilitation.
3. **Adjustable tempo / BPM**: Originally anchored at `BPM = 55` (`T_BEAT_MS = 1090.9`), but timing, stretching, gaps, and verification had to be parameterized by `bpm` rather than hardcoded constants.
4. **Target singing-speech feel**: Strict legato (~90–95% of each beat continuously voiced/filled, minimal breathing gap between syllables), resembling a real MIT clinician singing slowly rather than choppy clipped spoken words separated by silence.

---

## 2. Historical Diagnosis: Why the Former Kokoro+Praat Output Sounded Robotic, Short & Inconsistent

The table below records the issues observed in the former pipeline. It is not a description of the current SoulX-only renderer.

| Symptom | Root Cause in Former Codebase | Location at the time |
| :--- | :--- | :--- |
| **Syllables were far too short with long dead gaps** | Short syllables were never time-stretched to fill the beat slot. `render_retargeted_syllable()` only compressed segments longer than `max_duration_seconds`; shorter ones stayed at spoken length (~150–350 ms inside a `1090.9` ms beat) with trailing silence. | `intoned_synthesis.py` (former Praat synthesis path) |
| **Robotic, flat "auto-tuned" timbre** | `_praat_retarget_constant_f0()` replaced every `PitchTier` point with two identical constant Hz points, destroying natural micro-intonation, onset glide, vibrato, and phrase release. | `intoned_synthesis.py` (former Praat synthesis path) |
| **Inconsistent voice quality across calibrations** | Kokoro defaulted to `KOKORO_VOICE = "af_heart"` (female voice, native F0 ~200–240 Hz); Praat shifted it down to `F_LOW_HZ = 130.8` Hz (C3) or anywhere in `[65, 330]` Hz. Large downward TD-PSOLA shifts introduced buzziness, metallic artifacts, and inconsistent formants. | `tts_base.py`, `constants.py` (removed/legacy) |
| **Harsh, abrupt beat boundaries (fake "cross-fade")** | Sequential 20.0 ms linear fade-out before `onsets[i+1]` and fade-in starting at `onsets[i+1]`; silent padding often meant fading silence while clipping the next syllable's attack. | `intoned_synthesis.py` (former Praat synthesis path) |
| **High-frequency aliasing before Praat** | `resample_to_sample_rate()` downsampled Kokoro output from `24_000` Hz to `16_000` Hz using bare `np.interp` linear interpolation with no anti-aliasing low-pass filter. | `audio_utils.py` |
| **Coarticulation & slicing artifacts** | Connected speech was synthesized once and sliced at vowel midpoints or RMS envelope valleys, cutting consonants/glides/diphthongs mid-transition. | `intoned_synthesis.py` (former Praat synthesis path) |
| **Unreliable calibration & weak verification** | `MIN_VOICED_FRAMES = 3` (~30 ms of voiced audio) accepted noisy/short calibrations; `verify_rendered_phrase()` passed if even 1 voiced frame in a slot was within ±50.0 cents. | `comfortable_pitch.py`, `intoned_synthesis.py` (former verifier) |
| **Redundant retry & event-loop blocking** | Retry `attempt == 2` was identical to `attempt == 0`; `POST /api/v1/phrases` ran Kokoro + Praat synchronously inside `async def`, blocking FastAPI's event loop. | `intoned_synthesis.py`, `phrases.py` |

---

## 3. Historical Improvement Proposals (Kokoro + Praat — Superseded)

> These proposals were written for the former Kokoro+Praat pipeline and are **not active guidance**. The codebase no longer contains that synthesis path; do not implement these on this codebase.

### P0 — Highest Impact on Legato Singing & Naturalness (Historical)

#### 1. Legato Vowel-Aware Time Stretching (Fill 90–95% of Each Beat) — historical proposal
- **Observed then**: `render_retargeted_syllable()` only compressed syllables longer than `max_duration_seconds`, reserving `END_OF_SYLLABLE_GAP_SECONDS = 0.04` s; short syllables stayed short with dead silence.
- **Proposed behavior**: Parameterize `beat_duration = 60.0 / bpm` and target a 90–95% active duration (at 55 BPM: ~`0.98–1.04` s per beat; tiny ~`50–100` ms legato gap/transition).
- **Vowel nucleus idea**: Use phoneme alignments to split each syllable into `(onset_consonants, vowel_nucleus, coda_consonants)`; keep consonants near natural speed (capped ~`1.0–1.25×`) and stretch only the vowel nucleus via Praat `DurationTier` to fill `target_fill_ratio * beat_duration`, with base speech rendered at a slower native rate (`KOKORO_SPEED = 0.65–0.75`).
- **Edge cases**: Cap single-vowel stretch (~`4.0×`) and fall back to proportional stretching when alignments were missing; at faster BPMs the same formula would compress when `beat_duration` shrinks below spoken duration.
- **Outcome on this codebase**: Not maintained. SoulX-Singer renders the full score-to-audio waveform natively; see [soul-singerX.md](soul-singerX.md).

#### 2. Auto-Select Kokoro Voice by Calibrated F0 Range — historical proposal
- **Observed then**: A single hardcoded `KOKORO_VOICE = "af_heart"` was pitch-shifted across `[65, 330]` Hz.
- **Proposed mapping**: Choose a Kokoro voice whose native F0 was closest to the target range (e.g. `low_hz < 165.0` Hz → `am_adam`/`am_michael`; `>= 165.0` Hz → `af_heart`/`af_bella`), with a logged `shift_semitones` warning above 6 semitones.
- **Outcome on this codebase**: Not maintained. SoulX uses pitch-tiered clinician prompts (`clinician_low`/`clinician_mid`/`clinician_high`) selected closest to the calibrated midpoint.

#### 3. Replace Flat Two-Point PitchTier with Musical, Legato Contours — historical proposal
- **Observed then**: `_praat_retarget_constant_f0()` wrote two identical points across the whole syllable.
- **Proposed contour**: A shaped `PitchTier` per syllable keeping the steady-state vowel median on `target_f0_hz`: 40–80 ms onset glide from the previous pitch, subtle organic micro-variation (`±5–12` cents) while staying inside `_F0_TOLERANCE_CENTS = 50.0`, and unvoiced consonants untouched.
- **Outcome on this codebase**: Not maintained. The SoulX score builder emits a 50 fps `f0` contour with 40–80 ms S-curve glides and a flat steady-state core.

#### 4. Fix Audio Processing Quality: Anti-Aliased Resampling & True Boundary Cross-Fade — historical proposal
- **Anti-aliasing resampling**: Replace `np.interp` with `scipy.signal.resample_poly` for `24_000` → `16_000` Hz (`up=2, down=3`), or process at 24 kHz and downsample at final WAV encoding. (The current SoulX path already resamples sidecar 24 kHz output with `resample_poly`.)
- **True legato overlap / cross-fade**: Place a raised-cosine cross-fade at the actual active syllable boundary without attenuating plosive attacks, keeping stored `syllable_onsets_ms` intact for evaluation/tapping.

---

### P1 — Consistency, Calibration Reliability & Parameterized BPM (Historical)

#### 5. Tighten Vocal Calibration Consistency — historical proposal
- File at the time: `comfortable_pitch.py`.
- Increase `MIN_VOICED_FRAMES` from `3` (~30 ms) to at least `30` (~300 ms, or a minimum active-region fraction) so brief noise/clicks cannot produce a fake calibration.
- Handle creaky voice / subharmonics: check for a strong secondary harmonic cluster at `+12 st` and reject inconsistent bimodal tracks rather than locking an octave too low.
- Persist calibration `f0_hz` (and previously `kokoro_voice`) alongside phrase metadata or log them for debugging.
- Consider smooth loudness normalization (RMS/LUFS matching across syllables) instead of raw peak boost.
- **Outcome on this codebase**: The calibration DSP retains the voiced-frame and octave-cluster checks; the legacy `kokoro_voice` column is dropped by migration `20261222000000_drop_kokoro_voice.sql`.

#### 6. Parameterize `bpm` End-to-End (Adjustable Rhythm) — historical proposal
- At the time, `BPM = 55` was hardcoded in `syllable_onsets_ms()`, `IntonedPhraseAudio.to_phrase()`, `verify_rendered_phrase()`, `create_phrase_endpoint()`, and the `ref_55bpm.wav` storage template.
- Proposed fix: thread `bpm: float = BPM` through `SyllableStressService.plan()`, `IntonedSynthesisService.synthesize()`, rendering, and `verify_rendered_phrase()`, deriving `beat_ms = 60_000.0 / bpm` and all gap/fade/stretch targets from it.
- **Outcome on this codebase**: Implemented; `bpm` (30–200, default 55) is threaded end-to-end through the SoulX metadata builder and verifier.

#### 7. Strengthen `verify_rendered_phrase()` — historical proposal
- Originally passed if 1 single voiced frame was within ±50.0 cents.
- Proposed upgrade: require median voiced F0 of the syllable's vowel nucleus within ±25–35 cents, at least 70% of voiced frames inside the steady-state core within ±50.0 cents, and voiced coverage ratio aligned with the legato fill target.
- **Outcome on this codebase**: Implemented in the shared verifier used by the SoulX path (`praat-parselmouth` is used for verification/analysis only).

---

### P2 — Structural Polish & Backend Robustness (Historical)

- **Remove duplicate retry**: In the former `IntonedSynthesisService.synthesize()`, `attempt == 2` repeated `attempt == 0`; replace with meaningful fallbacks (phoneme vowel-stretch → energy-peak alignment → alternate slower speed or uniform lengthening). This retry chain belonged to the removed Kokoro+Praat path.
- **Avoid blocking the event loop**: Wrap synchronous synthesis execution in `POST /api/v1/phrases` with `starlette.concurrency.run_in_threadpool`, matching `calibrations.py`. (Current SoulX path already runs sidecar synthesis via `run_in_threadpool`.)
- **Leverage existing phrase reuse helper (or cache keyed on `(text, bpm, low_hz, high_hz, prompt, engine)`)**: Avoid re-synthesizing identical calibrated phrases on repeat requests. (Implemented with `synthesis_engine`/`soulx_prompt_id` cache isolation.)
- **Evaluate Praat vs. WORLD (`pyworld`) / Rubber Band as a drop-in DSP upgrade**: Historical research idea only; not applicable to the SoulX-only codebase.

---

## 4. Historical Proposed Implementation Order & Validation (Not Active)

1. **Historical DSP baseline (1–2 days)**: Anti-aliased resampling, voice auto-selection by calibrated `f0_hz`, slower `KOKORO_SPEED = 0.7`.
2. **Historical legato engine (2–4 days)**: Vowel-nucleus-only Praat `DurationTier` stretching to fill 90–95% of `60 / bpm`, shaped `PitchTier` (onset glide + subtle micro-variation), true raised-cosine boundary cross-fade preserving plosive attacks.
3. **Historical BPM parameterization & verification (1–2 days)**: Thread `bpm` through plan/render/verify, tighten `verify_rendered_phrase()` to median + coverage %, tighten `MIN_VOICED_FRAMES` in calibration, wrap `POST /api/v1/phrases` in `run_in_threadpool`.
4. **Historical listening & regression validation**: Extend the former `preview_kokoro_intoned.py` (removed) to generate A/B WAV sets across low male (100 Hz), default (130.8 Hz), mid (170 Hz), and high female (240 Hz) calibrations, and across 45/55/75 BPM; measure per-syllable voiced duration %, median F0 error (cents), IQR stability (cents), and subjective naturalness/pronunciation clarity.

**Current status:** The former Kokoro+Praat pipeline was removed. Use [soul-singerX.md](soul-singerX.md), [mit_intoned_speech_pipeline_architecture.md](mit_intoned_speech_pipeline_architecture.md), and [f0-calibration-req.md](f0-calibration-req.md) for the implemented SoulX-Singer pipeline.
