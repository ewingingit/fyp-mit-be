# Kokoro + Praat Intoned Synthesis Improvements

This document focuses exclusively on improving the **current** Melodic Intonation Therapy (MIT) intoned sentence generation pipeline (`Kokoro-82M` + `praat-parselmouth`) in `MITApp-be`. Alternative synthesis engines, cost comparisons, and migration roadmaps live in [alternatives.md](file:///c:/Users/User/Coding%20Projects/MITApp-be/docs/alternatives.md).

## 1. Non-Negotiable Constraints

Every improvement below must preserve:

1. **Dynamic F0 calibration flexibility**: Intoned phrases must continue to adapt to any user's calibrated `PitchTargets(low_hz, high_hz)` across `[65, 330]` Hz (with `high_hz` up to ~`392.4` Hz under the `500.0` Hz analysis ceiling).
2. **Clear pronunciation**: Consonant bursts, fricatives, and vowel identity must remain crisp and intelligible for aphasia rehabilitation.
3. **Future adjustable tempo / BPM**: Currently anchored at `BPM = 55` (`T_BEAT_MS = 1090.9`), but timing, stretching, gaps, and verification must be parameterized by `bpm` rather than hardcoded constants.
4. **Target singing-speech feel**: **Strict legato** (~**90–95%** of each beat continuously voiced/filled, minimal breathing gap between syllables), resembling a real MIT clinician singing slowly rather than choppy clipped spoken words separated by silence.

---

## 2. Diagnosis: Why the Current Output Sounds Robotic, Short & Inconsistent

| Symptom | Root Cause in Current Codebase | Exact Location |
| :--- | :--- | :--- |
| **Syllables are far too short with long dead gaps** | Short syllables are **never time-stretched** to fill the beat slot. `render_retargeted_syllable()` only *compresses* segments longer than `max_duration_seconds`; anything shorter is left at spoken length (~150–350 ms inside a `1090.9` ms beat) and zero-padded with silence. | [intoned_synthesis.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/intoned_synthesis/intoned_synthesis.py#L415-L517) |
| **Robotic, flat "auto-tuned" timbre** | `_praat_retarget_constant_f0()` deletes every `PitchTier` point and replaces the entire syllable contour with **two identical constant Hz points** (`epsilon` and `duration - epsilon`). All natural micro-intonation, onset glide, vocal vibrato, and phrase release are destroyed. | [intoned_synthesis.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/intoned_synthesis/intoned_synthesis.py#L519-L550) |
| **Inconsistent voice quality across calibrations** | Kokoro always defaults to `KOKORO_VOICE = "af_heart"` (female voice, native F0 ~200–240 Hz). Praat shifts it down to `F_LOW_HZ = 130.8` Hz (C3) or anywhere in `[65, 330]` Hz. Shifting a female voice down 7–12+ semitones via TD-PSOLA introduces buzziness, metallic artifacts, and inconsistent formants across users. | [tts_base.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/tts_base/tts_base.py#L135-L227), [constants.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/core/constants.py#L42-L48) |
| **Harsh, abrupt beat boundaries (fake "cross-fade")** | Despite comments describing a cross-fade/overlap, lines 382–403 run a **sequential** `20.0` ms linear fade-out before `onsets[i+1]` and fade-in starting *at* `onsets[i+1]`. Because syllable `i` usually ended in silent padding earlier, it fades silence while clipping the sharp attack of syllable `i+1`. | [intoned_synthesis.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/intoned_synthesis/intoned_synthesis.py#L382-L403) |
| **High-frequency aliasing before Praat** | `resample_to_sample_rate()` downsamples Kokoro output from `24_000` Hz to `16_000` Hz using bare `np.interp` linear interpolation with **no anti-aliasing low-pass filter**. | [audio_utils.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/create_sentence/audio_utils.py#L89-L103) |
| **Coarticulation & slicing artifacts** | Normal connected speech is synthesized once and sliced at vowel midpoints (`_extract_spans_from_phoneme_alignments`) or RMS envelope valleys (`extract_syllable_spans`). Consonants, glides, and diphthongs get cut mid-transition. | [intoned_synthesis.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/intoned_synthesis/intoned_synthesis.py#L552-L765) |
| **Unreliable calibration & weak verification** | `MIN_VOICED_FRAMES = 3` (~30 ms of voiced audio) accepts noisy/short calibrations; vowel label (`aah`/`uhh`) is unused. Meanwhile `verify_rendered_phrase()` passes if **even 1 voiced frame** in a slot is within `±50.0` cents. | [comfortable_pitch.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/vocal_calibration/comfortable_pitch.py#L48), [intoned_synthesis.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/intoned_synthesis/intoned_synthesis.py#L1023-L1028) |
| **Redundant retry & event-loop blocking** | Retry `attempt == 2` is identical to `attempt == 0`. `POST /api/v1/phrases` runs Kokoro + Praat synchronously inside `async def`, blocking FastAPI's event loop. | [intoned_synthesis.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/intoned_synthesis/intoned_synthesis.py#L207-L248), [phrases.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/routers/phrases.py#L370) |

---

## 3. Prioritized Improvements (Kokoro + Praat)

### P0 — Highest Impact on Legato Singing & Naturalness

#### 1. Legato Vowel-Aware Time Stretching (Fill 90–95% of Each Beat)
- **Current**: `render_retargeted_syllable()` only compresses syllables longer than `max_duration_seconds`, reserving `END_OF_SYLLABLE_GAP_SECONDS = 0.04` s. Short syllables stay short with dead silence trailing behind them.
- **Target behavior**: Parameterize `beat_duration = 60.0 / bpm` and target a **90–95% active duration** (e.g., at 55 BPM: ~`0.98–1.04` s per beat; tiny ~`50–100` ms legato gap/transition).
- **Crucial detail — stretch the vowel nucleus, NOT the consonants**:
  - Uniformly stretching an entire syllable (`Lengthen (overlap-add)`) smears plosives (`/p/, /t/, /k/`) and fricatives (`/s/, /f/`) into slurred artifacts, hurting pronunciation clarity.
  - Instead, use Kokoro's `phoneme_alignments` to split each syllable into `(onset_consonants, vowel_nucleus, coda_consonants)`:
    - Keep onset/coda consonant durations close to natural spoken speed (capped lightly, e.g., `1.0–1.25×`).
    - Time-stretch **only the vowel nucleus** via Praat `DurationTier` (or phase-locked PSOLA/WORLD) so that `len(onset) + len(stretched_vowel) + len(coda)` fills `target_fill_ratio * beat_duration` (`0.90–0.95`).
  - Also generate base Kokoro speech at a slower native rate (`KOKORO_SPEED = 0.65–0.75`) so the stretching factor required from Praat is smaller (~`1.5–2.5×` instead of `3–5×`), drastically reducing metallic artifacts.
- **Edge cases**: Cap maximum single-vowel stretch ratio (e.g. `4.0×`) and fall back to proportional stretching if `phoneme_alignments` is `None`. At faster future BPMs (e.g., 90–120 BPM), the same formula smoothly compresses when `beat_duration` shrinks below spoken duration.

#### 2. Auto-Select Kokoro Voice by Calibrated F0 Range
- **Current**: Single hardcoded `KOKORO_VOICE = "af_heart"` (female voice) gets pitch-shifted down to `130.8` Hz or anywhere in `[65, 330]` Hz.
- **Fix**: Map the user's calibrated `f0_hz` (or `low_hz`) to a Kokoro voice whose native speaking F0 is closest to the target range, minimizing pitch-shift distance and keeping formant character natural:
  - Example policy (verify exact native median F0 of each installed Kokoro voice once via script):
    - `low_hz < 165.0` Hz → male voice (e.g., `am_adam` / `am_michael`, native F0 ~110–145 Hz)
    - `low_hz >= 165.0` Hz → female voice (e.g., `af_heart` / `af_bella`, native F0 ~190–230 Hz)
  - Optional future tier: add a neutral/androgynous mid-range voice (`~150–180` Hz) or blend Kokoro voice embeddings (`0.5 * v1 + 0.5 * v2`, supported by Kokoro's tensor voice vectors) to hit intermediate calibrated ranges seamlessly.
- **Guardrail**: Keep pitch shift logged as `shift_semitones = 12 * log2(target_hz / native_voice_f0_hz)`. Flag/warn if `|shift_semitones| > 6.0` so clinicians/developers can spot outlier calibrations.
- **Note**: Keep zero-shot therapist voice cloning as a future upgrade path (documented in [alternatives.md](file:///c:/Users/User/Coding%20Projects/MITApp-be/docs/alternatives.md)).

#### 3. Replace Flat Two-Point PitchTier with Musical, Legato Contours
- **Current**: `_praat_retarget_constant_f0()` writes 2 identical points across the whole syllable.
- **Fix**: Build a shaped `PitchTier` per syllable while keeping the **median/steady-state vowel pitch strictly on `target_f0_hz`**:
  - **Onset glide (portamento)**: Over the first `40–80` ms of the voiced nucleus, smoothly ramp from the previous syllable's pitch (or a slight natural offset of `±0.5–1.0` st for phrase-initial syllables) onto `target_f0_hz`. This eliminates the sudden robotic pitch step on legato transitions.
  - **Subtle organic micro-variation**: Keep the steady-state vowel centered on `target_f0_hz` with very gentle human drift (e.g., `±5–12` cents slow curve or subtle vibrato only if sustaining `> 500` ms) — well inside `_F0_TOLERANCE_CENTS = 50.0` so evaluation pitch accuracy stays rock-solid.
  - **Unvoiced consonants untouched**: Do not apply forced pitch points over unvoiced consonants; preserve breath/noise character where Praat reports unvoiced frames.

#### 4. Fix Audio Processing Quality: Anti-Aliased Resampling & True Boundary Cross-Fade
- **Anti-aliasing resampling** ([audio_utils.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/create_sentence/audio_utils.py#L89-L103)): Replace `np.interp` with `scipy.signal.resample_poly(samples, up, down)` (or `soxr` / `torchaudio.functional.resample`) so `24_000` Hz → `16_000` Hz (`up=2, down=3`) includes a proper anti-aliasing low-pass filter. Even better: run Praat manipulation at Kokoro's native **`24_000` Hz** first, and downsample to `16_000` Hz only at the final WAV encoding step.
- **True legato overlap / cross-fade** ([intoned_synthesis.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/intoned_synthesis/intoned_synthesis.py#L382-L403)):
  - Replace the current sequential fade-out/fade-in at the slot boundary with a **raised-cosine (Hann) cross-fade** of `15–30` ms placed at the *actual active syllable boundary* (or true overlap of tail of syllable `i` with pre-onset breath/transition of syllable `i+1`), without attenuating plosive attacks like `/p/`, `/t/`, `/k/`, `/b/`, `/d/`, `/g/`.
  - Keep the **per-syllable onset timestamp** intact on the beat grid (`syllable_onsets_ms`) so evaluation alignment and tapping cues remain accurate.

---

### P1 — Consistency, Calibration Reliability & Parameterized BPM

#### 5. Tighten Vocal Calibration Consistency
- File: [comfortable_pitch.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/vocal_calibration/comfortable_pitch.py)
- Increase `MIN_VOICED_FRAMES` from `3` (~30 ms) to at least `30` (~300 ms, or a minimum fraction of the active region) so brief noise/clicks cannot produce a fake calibration.
- Handle **creaky voice / subharmonics** (common in aphasia patients and quiet mics): check whether the extracted `f0` median has a strong secondary harmonic cluster at `+12 st` and warn/reject inconsistent bimodal tracks rather than silently locking an octave too low.
- Persist calibration `f0_hz` and selected `kokoro_voice` alongside the phrase metadata (or log them) for easier debugging of per-user inconsistency.
- Consider optional **smooth loudness normalization** (RMS/LUFS matching across syllables rather than raw peak boost `source_peak < 0.08 → min(30x, 0.30 / source_peak)`) so soft unstressed syllables don't suddenly jump in volume compared to stressed syllables.

#### 6. Parameterize `bpm` End-to-End (Future Adjustable Rhythm)
- Currently `BPM = 55` is hardcoded in:
  - `syllable_onsets_ms()` ([syllable_stress.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/create_sentence/syllable_stress.py#L123))
  - `IntonedPhraseAudio.to_phrase()` ([intoned_synthesis.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/intoned_synthesis/intoned_synthesis.py#L115))
  - `verify_rendered_phrase()` ([intoned_synthesis.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/intoned_synthesis/intoned_synthesis.py#L940))
  - `create_phrase_endpoint()` ([phrases.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/routers/phrases.py#L63))
  - Storage template `ref_55bpm.wav` ([constants.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/core/constants.py#L109-L110))
- **Fix**: Thread `bpm: float = BPM` as an explicit parameter through `SyllableStressService.plan()`, `IntonedSynthesisService.synthesize()`, `render_retargeted_syllable()`, and `verify_rendered_phrase()`. Derive `beat_ms = 60_000.0 / bpm`, gap/fade windows, and stretch targets from `beat_ms`.

#### 7. Strengthen `verify_rendered_phrase()`
- File: [intoned_synthesis.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/intoned_synthesis/intoned_synthesis.py#L1023-L1028)
- Currently passes if **1 single voiced frame** is within `±50.0` cents.
- Upgrade to require:
  - **Median** voiced F0 of the syllable's vowel nucleus within `±25–35` cents of `target_f0_hz` (leaving room for gentle onset glide/micro-variation).
  - At least **70%** of voiced frames inside the steady-state core within `±50.0` cents.
  - Voiced coverage ratio check aligned with the target legato fill (e.g., flag unexpectedly short/choppy renders).

---

### P2 — Structural Polish & Backend Robustness

- **Remove duplicate retry**: In `IntonedSynthesisService.synthesize()` ([intoned_synthesis.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/services/intoned_synthesis/intoned_synthesis.py#L207-L248)), `attempt == 2` repeats `attempt == 0` identically. Replace with a meaningful fallback (e.g., `attempt 0`: phoneme vowel-stretch alignment → `attempt 1`: energy-peak alignment → `attempt 2`: alternate slower Kokoro speed or uniform Praat lengthening).
- **Avoid blocking the event loop**: Wrap synchronous Kokoro + Praat execution in `POST /api/v1/phrases` ([phrases.py](file:///c:/Users/User/Coding%20Projects/MITApp-be/backend/app/routers/phrases.py#L370)) with `starlette.concurrency.run_in_threadpool`, matching `calibrations.py`.
- **Leverage existing `_find_phrase_by_text` helper (or cache keyed on `(text, bpm, low_hz, high_hz, voice)`)**: Avoid re-synthesizing identical calibrated phrases on repeat requests.
- **Evaluate Praat vs. WORLD (`pyworld`) / Rubber Band as a drop-in DSP upgrade**: While staying on Kokoro as the base generator, testing `pyworld` (spectral envelope + F0 + aperiodicity separation) or `rubberband` (formant-preserving time stretch) against Praat `overlap-add` can reduce hollow/buzzy artifacts during large legato stretches and pitch shifts.

---

## 4. Recommended Implementation Order & Validation

1. **Quick DSP baseline (1–2 days)**: Anti-aliased resampling (`resample_poly` at 24 kHz native Praat processing), voice auto-selection by calibrated `f0_hz`, slower `KOKORO_SPEED = 0.7`.
2. **Legato engine (2–4 days)**: Vowel-nucleus-only Praat `DurationTier` stretching to fill **90–95%** of `60 / bpm`, shaped `PitchTier` (onset glide + subtle micro-variation), true raised-cosine boundary cross-fade preserving plosive attacks.
3. **BPM parameterization & verification (1–2 days)**: Thread `bpm` through plan/render/verify, tighten `verify_rendered_phrase()` to median + coverage %, tighten `MIN_VOICED_FRAMES` in calibration, wrap `POST /api/v1/phrases` in `run_in_threadpool`.
4. **Listening & regression validation**:
   - Extend `backend/app/scripts/preview_kokoro_intoned.py` to generate A/B WAV sets for short/long phrases across **low male** (`100` Hz), **default** (`130.8` Hz), **mid** (`170` Hz), and **high female** (`240` Hz) calibrations, and across **45 / 55 / 75 BPM**.
   - Measure per-syllable voiced duration %, median F0 error (cents), IQR stability (cents), and subjective naturalness/pronunciation clarity with an A/B listening check before rolling out.
