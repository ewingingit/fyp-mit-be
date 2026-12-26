Implementation Plan: Comfortable-Pitch Calibration → Calibrated Intoned Phrases
1. User flow / architecture
Client records sustained "aahh"/"uhhh"
        │
        ▼
POST /api/v1/calibrations (multipart recording + metadata)
  ffmpeg normalize → 16 kHz mono WAV
  pyin F0 extraction → median F0 + stability checks
  low_hz = comfortable F0
  high_hz = low_hz * 2^(3/12)          (preserves current +3 st interval)
  store WAV in private bucket + row in vocal_calibrations
        │
        ▼
  returns { calibration_id, f0_hz, low_hz, high_hz, stability, ... }

POST /api/v1/phrases { text, question_prompt?, calibration_id? }
  if calibration_id: load calibration → PitchTargets(low_hz, high_hz)
  else: defaults F_LOW_HZ / F_HIGH_HZ (backward compatible)
  per-syllable target = low_hz or high_hz by stress
  SoulX-Singer metadata path (note_pitch + 50 fps f0 contour) + shared verification
  phrase row stores calibration_id, low/high targets, calibrated reference_f0_hz
        │
        ▼
POST /api/v1/sessions, attempts, scoring: unchanged flow
  (reference audio + reference_f0_hz already carry the calibrated pitch)
Key implementation note: calibrated targets flow through f0_for_stress() into the SoulX metadata builder (backend/app/services/soulx_singer/score.py) and the shared verifier (verify_rendered_phrase()). SoulX-Singer is the only renderer; there is no Praat synthesis retargeting step. The real plumbing is f0_for_stress(), the verifier’s target-membership/range check, and metadata/API fields.
2. Database migration
New file: backend/app/db/supabase/migrations/20261219000000_vocal_calibration.sql
(could alternatively be folded into the unapplied 20261208000000_mit_prototype.sql, but a forward migration is cleaner.)
- public.vocal_calibrations
- id UUID PK DEFAULT gen_random_uuid()
- vowel TEXT NOT NULL CHECK (vowel IN ('aah', 'uhh')) (optional metadata label, does not affect DSP)
- f0_hz REAL NOT NULL CHECK (f0_hz > 0) — measured comfortable pitch
- low_hz REAL NOT NULL CHECK (low_hz > 0)
- high_hz REAL NOT NULL CHECK (high_hz > low_hz)
- interval_semitones REAL NOT NULL DEFAULT 3.0 CHECK (interval_semitones > 0)
- voiced_ratio REAL CHECK (voiced_ratio IS NULL OR voiced_ratio BETWEEN 0 AND 1), stability_semitones REAL CHECK (stability_semitones IS NULL OR stability_semitones >= 0) (IQR), voiced_frame_count INTEGER CHECK (voiced_frame_count IS NULL OR voiced_frame_count >= 0)
- recording_duration_ms REAL CHECK (recording_duration_ms IS NULL OR recording_duration_ms >= 0)
- recording_path TEXT — {calibration_id}/vowel.wav
- extractor_version TEXT — e.g. pyin-median-iqr-v1
- created_at TIMESTAMPTZ NOT NULL DEFAULT now()
- RLS enabled + explicit `REVOKE ALL ON public.vocal_calibrations FROM anon;` (service-role access only via FastAPI, same as `public.therapy_sessions` / `public.phase_attempts`; note `public.phrases` does grant `anon SELECT`).
- public.phrases — add nullable columns:
- calibration_id UUID REFERENCES public.vocal_calibrations(id) ON DELETE SET NULL
- target_low_hz REAL, target_high_hz REAL
- Add pairing/ordering CHECK: `(target_low_hz IS NULL AND target_high_hz IS NULL) OR (target_low_hz IS NOT NULL AND target_high_hz IS NOT NULL AND target_low_hz > 0 AND target_high_hz > target_low_hz)`.
- Update `COMMENT ON TABLE public.phrases` (currently says "two-note") and column comment on `reference_f0_hz`: per-syllable target F0 (default 130.8/155.6 when uncalibrated; calibrated otherwise).
- No CHECK restricting notes to two global values.
- Storage: new private bucket calibrations; path template {calibration_id}/vowel.wav.
3. Constants / contracts
backend/app/core/constants.py — keep F_LOW_HZ, F_HIGH_HZ, BPM, T_BEAT_MS untouched as defaults; add:
- MELODY_INTERVAL_SEMITONES: Final[float] = 3.0
- CALIBRATION_STORAGE_BUCKET = "calibrations"
- CALIBRATION_OBJECT_PATH_TEMPLATE = "{calibration_id}/vowel.wav"
- CALIBRATION_F0_MIN_HZ = 65.0, CALIBRATION_F0_MAX_HZ = 330.0
- PITCH_CEILING_HZ / PITCH_FMAX_HZ: widen the analysis ceiling from `400.0 Hz` to `500.0 Hz` (in `backend/app/services/f0_calibration/pitch.py`, the shared verifier in `backend/app/services/intoned_synthesis/intoned_synthesis.py`, `backend/app/services/soulx_singer/score.py`, and `comfortable_pitch.py`). At `330 * 2^(3/12) ≈ 392.4 Hz`, the old 400 Hz cap left only 7.6 Hz (0.33 st) of headroom, risking dropped voiced frames on vibrato or pitch-analysis overshoot.
- Follow existing `constants.py` bucket conventions (e.g., `*_BUCKET` alias and `calibration_object_path()` helper matching `reference_object_path()`).
4. Comfortable-pitch DSP service
New package backend/app/services/vocal_calibration/ (keeps it distinct from services/f0_calibration/, which is attempt scoring):
- comfortable_pitch.py
- CalibrationError(RuntimeError) with .code, .safe_message (pattern of AudioNormalizationError/EvaluationError).
- PitchTargets dataclass (low_hz, high_hz, interval_semitones=3.0) with validation (finite, positive, low < high, within supported range).
- pitch_targets_from_f0(f0_hz, interval_semitones=3.0) -> PitchTargets: low = f0_hz, high = f0_hz * 2**(interval/12).
- estimate_comfortable_pitch(samples, sample_rate=16000) -> ComfortablePitchResult:
1. Validate 16 kHz mono, finite, non-silent.
2. Trim outer silence via RMS envelope (pick an explicit frame/hop and threshold, e.g. 25 ms frame / 10 ms hop matching `evaluation.py:has_speech_activity`; the repo has no single shared helper — synthesis uses 10 ms / 5 ms RMS for `_rms_envelope` and raw peak amplitude for `_outer_silence_bounds`).
3. Drop first/last ~150 ms of the active region to avoid onset/offset pitch glide.
4. Run `librosa.pyin(fmin=60, fmax=500, frame_length=1024, win_length=1024, hop_length=160, center=False)` and keep frames where voiced and `voiced_probability >= 0.5`. (Explicit `win_length=1024` avoids librosa's default `512` = 32 ms, which is under 2 full periods at 60 Hz.)
5. Compute robust median in log-Hz (exp(median(log(f0)))), discard octave outliers (> 12 st from initial median) and recompute.
6. Metrics: voiced ratio vs. active-region frames, IQR of semitone deviation from median, voiced frame count.
7. Reject with distinct codes:
- no/short voiced content (CALIBRATION_NOT_VOICED),
- too few voiced frames (CALIBRATION_NOT_VOICED),
- unstable pitch (CALIBRATION_UNSTABLE, IQR > ~1.0 semitone),
- median outside [65, 330] Hz (CALIBRATION_OUT_OF_RANGE).
8. Returns f0_hz, targets, voiced_ratio, stability_semitones, voiced_frame_count, extractor_version="pyin-median-iqr-v1".
- repository.py — CalibrationRepository protocol with SupabaseCalibrationRepository and InMemoryCalibrationRepository (mirroring session_persistence.py patterns: safe error wrapping, maybe_single(), explicit payload dicts) for create/get and storage upload.
Note: implement a fresh extractor here instead of reusing pitch.extract_f0_hz (it drops voiced probabilities and has a frame-times/value length mismatch).
5. Calibration API
New router backend/app/routers/calibrations.py, registered in backend/app/routers/routes.py; dependency-injected repository (`get_repository` / `set_repository`) matching `attempts.py` (which also hosts session routes; there is no `sessions.py`).
POST /api/v1/calibrations (multipart, 201)
- Fields: `recording: UploadFile` (reuse `suffix_for_recording`, `read_upload_limited`, 32 MiB cap, `.m4a`/`.aac`/`.webm`/`.wav`) + optional `metadata: str | None = Form(default=None)` JSON (`{"vowel": "aah" | "uhh"}`, default `"aah"`). Strict JSON parsing like `parse_attempt_metadata`.
- Processing in a worker thread:
- Write to temp dir under MIT_TEMP_DIR; normalize_audio(...) → DMS 16 kHz mono 16-bit WAV.
- Enforce duration 1.0 s – 15.0 s (reuse AUDIO_TOO_SHORT / AUDIO_TOO_LONG).
- read_normalized_wav(...) → estimate_comfortable_pitch(...).
- On success: `uuid4()` id; upload normalized WAV to `calibrations/{id}/vowel.wav` (`"x-upsert": "false"`, string); insert row; on upload/DB failure clean up; always clean temp dir.
- Response (ApiResponse envelope, matching attempts/sessions):
{
  "code": 201,
  "message": "Calibration created successfully.",
  "data": {
    "id": "...", "vowel": "aah", "f0_hz": 110.0,
    "low_hz": 110.0, "high_hz": 130.81, "interval_semitones": 3.0,
    "voiced_ratio": 0.92, "stability_semitones": 0.18,
    "voiced_frame_count": 140, "recording_path": ".../vowel.wav",
    "extractor_version": "pyin-median-iqr-v1", "created_at": "..."
  }
}
- Errors: 422 INVALID_METADATA / EMPTY_AUDIO / AUDIO_TOO_LARGE / UNSUPPORTED_RECORDING / INVALID_AUDIO / AUDIO_TOO_SHORT / AUDIO_TOO_LONG / CALIBRATION_NOT_VOICED / CALIBRATION_UNSTABLE / CALIBRATION_OUT_OF_RANGE; 500 STORAGE_UPLOAD_FAILED / DATABASE_INSERT_FAILED; 503 SUPABASE_UNAVAILABLE / FFMPEG_UNAVAILABLE.
GET /api/v1/calibrations/{calibration_id}
- Returns same shape, 404 CALIBRATION_NOT_FOUND (also for malformed UUIDs).
Optional parity endpoint
- GET /api/v1/calibrations/{calibration_id}/recording streaming the stored WAV (like reference-audio). Can be deferred to v1.1.

6. Synthesis changes (calibrated targets, SoulX-only)
backend/app/services/create_sentence/syllable_stress.py
- Change to f0_for_stress(stress, *, low_hz=F_LOW_HZ, high_hz=F_HIGH_HZ); existing calls/tests keep working.
backend/app/services/soulx_singer/score.py (+ phonemes.py)
- build_soulx_metadata(plan, pitch_targets, bpm, ...) receives the calibrated PitchTargets.
- Per-syllable target = low_hz or high_hz by stress; emit nearest-MIDI note_pitch and the 50 fps f0 contour (40–80 ms S-curve glide, 70–80% flat steady-state core) directly at the calibrated targets.
backend/app/services/intoned_synthesis/intoned_synthesis.py
- IntonedSynthesisService.synthesize(self, text, phrase_id, *, pitch_targets: PitchTargets | None = None, calibration_id: str | None = None).
- Defaults to PitchTargets(F_LOW_HZ, F_HIGH_HZ) when None — existing behavior/tests preserved.
- Build the plan's f0_values with f0_for_stress(segment.stress, low_hz=targets.low_hz, high_hz=targets.high_hz), pass targets to the SoulX metadata builder, render through IntonedRenderer/sidecar, then resample 24 kHz → 16 kHz, fit_exact_beats, normalize_loudness, and verify. There is no render_retargeted_syllable/Praat synthesis step.
- IntonedPhraseAudio: add target_low_hz, target_high_hz, calibration_id; propagate in to_phrase(...).
- verify_rendered_phrase (shared verifier):
- Replace if target not in (F_LOW_HZ, F_HIGH_HZ) with validation that each target is finite, positive, within [PITCH_FLOOR_HZ, PITCH_CEILING_HZ], and (when targets supplied) in {low_hz, high_hz}.
- Verification tolerance is cents-based (±50 cents per-frame, ±35 cents steady-state median, ≥70% core frames, ≥20% voiced coverage), since fixed 5 Hz is loose at low pitches (+128/−139 cents at 65 Hz) and tight at high pitches (±22 cents at 392 Hz). `praat-parselmouth` is used only for F0 verification/analysis here, never synthesis.
- Docstring: replace “2-note / no vocal calibration” text with “defaults to F_LOW/F_HIGH; optional calibrated targets per phrase”.
- Keep BPM, beat grid, exact N-beat duration, 16 kHz PCM contract unchanged.
backend/app/scripts/
- preview_soulx_intoned.py: supports --comfortable-f0-hz to preview calibrated targets (and --calibration-matrix for 100/130.8/170/240 Hz).
- seed_premade_phrases.py: keep defaults; make `_find_existing_phrase_id` only match rows with `calibration_id IS NULL AND target_low_hz IS NULL` so neither a user-calibrated phrase nor one whose calibration was deleted (`ON DELETE SET NULL`) causes default seeds to be skipped. Seeding requires the SoulX-Singer sidecar (503 SYNTHESIS_UNAVAILABLE when down).
7. Phrase API and models
backend/app/models/dto.py
- PhraseCreate: add calibration_id: str | None = None.
backend/app/db/schemas.py (`__all__`) + models/__init__.py
- Phrase: add optional calibration_id: str | None = None, target_low_hz: float | None = None, target_high_hz: float | None = None.
- Add VocalCalibration model and re-export.
backend/app/routers/phrases.py
- In POST /phrases:
- If `calibration_id` provided: validate UUID format first (return `404 CALIBRATION_NOT_FOUND` on malformed UUID, consistent with `GET /calibrations/{id}`, rather than letting PostgREST fail as `503`); look up calibration via repository; `404 CALIBRATION_NOT_FOUND`; `503 SUPABASE_UNAVAILABLE` on store failure. Build `PitchTargets` from stored `low_hz`/`high_hz`.
- Pass `pitch_targets=` and `calibration_id=` to `synthesize(...)`.
- Extend `_PHRASE_SELECT_COLUMNS`, `_insert_phrase(...)` payload, and `_row_to_phrase(...)` for the three new fields (`calibration_id`, `target_low_hz`, `target_high_hz`).
- Keep object path {phrase_id}/ref_55bpm.wav (each phrase row is per calibration/user).
- Existing 130.8/155.6 behavior remains when calibration_id is omitted.
- Note: update the two tests that monkeypatch IntonedSynthesisService.synthesize with fixed (self, text, phrase_id) signatures (make them accept **kwargs).

8. Sessions, attempts, scoring
- No schema/logic change strictly required: POST /sessions and evaluation read the phrase’s rendered reference WAV and reference_f0_hz, both of which are now calibrated.
- Add a test proving pitch scoring is transposition-invariant (both reference and user contours are compared in semitones using the same origin, so a user matching a calibrated reference scores ≈100).
- Optional traceability: add calibration_id to therapy_sessions (copied from phrase); not needed for scoring.
- Cleanup note: pitch.py octave-folding target detection still checks against F_HIGH_HZ, but folding is disabled; update docstring/comments to state reference Hz is per phrase.

9. Tests
New:
- backend/tests/test_comfortable_pitch.py
- Synthetic harmonic vowels at ~98 Hz, ~110 Hz, ~220 Hz; attack/release ramps; assert median within ~1 Hz and targets = low / low×2^(3/12).
- Reject silence, noise/unvoiced, too-short, gliding/unstable pitch, out-of-range (< 65 / > 330 Hz).
- Octave-outlier robustness.
- backend/tests/test_calibrations_api.py
- 201 happy path (multipart WAV + metadata), fields, stored object/row; GET 200/404.
- 422 cases with codes (empty, oversize, too short/long, silence, unstable).
- Storage/DB failure cleanup; temp dir cleanup.
- Extend backend/tests/test_intoned_synthesis.py
- synthesize(..., pitch_targets=PitchTargets(98.0, 116.54)) with `FakeSoulXRenderer` → reference_f0_hz follows stress with calibrated values, SoulX metadata carries calibrated note_pitch/f0 targets, onsets/beat duration unchanged, verifier-measured F0 within tolerance; default call unchanged.
- Verifier accepts calibrated targets and rejects invalid/out-of-range ones.
- Extend backend/tests/test_phrases_api.py
- With calibration_id: calibrated reference_f0_hz, new fields returned/persisted; unknown id → 404 CALIBRATION_NOT_FOUND; without id → existing 130.8/155.6 assertions unchanged.
- Extend backend/tests/test_pitch.py / test_evaluation.py
- Transposition invariance with calibrated rendered references.
Existing tests should mostly remain green because the default path is preserved; only the fake synthesize signatures, verifier tolerance constant if changed, and insert-capture kwargs need updates.

10. Documentation
- README.md:
- API summary: add POST /api/v1/calibrations, GET /api/v1/calibrations/{id}.
- Data flow: add calibration step (sustained vowel → pyin median + stability → low/high targets → phrases rendered per calibration).
- Tuning section: explain calibration_id on POST /phrases, comfortable F0 as low note, high = +3 st, and that F_LOW_HZ/F_HIGH_HZ remain defaults when no calibration is provided.
- Storage/env notes: calibrations bucket, no new env vars required.
- Update module docstrings that currently say “no vocal calibration”.
11. Suggested implementation order
1. Constants + migration + schemas/DTOs/models.
2. vocal_calibration DSP service (comfortable_pitch.py) + unit tests.
3. Calibration repository + router + API tests.
4. Synthesis PitchTargets plumbing + verifier update + synthesis tests.
5. phrases.py + PhraseCreate calibration wiring + API tests.
6. Scoring invariance tests + seed/preview_soulx script touches.
7. README/docstrings; run full pytest.
Risks / notes to keep in mind
- Creaky “ughhhh” recordings can show subharmonics/low irregular F0; the stability and voiced checks will reject many of these with a clear message, while “aahh” is more reliable. The vowel label is stored but does not alter DSP.
- Voice range: 65–330 Hz comfortable F0 cap with the widened 60–500 Hz analysis/verification and pyin ceiling gives ~4.2 st headroom above the max +3 st high note (392.4 Hz) for vibrato and pitch-analysis overshoot. Keep `PITCH_FMAX_HZ` (`pitch.py`), `PITCH_CEILING_HZ` (shared verifier in `intoned_synthesis.py` / SoulX score range), and `comfortable_pitch.py`'s `fmax` synced at `500.0 Hz`.
- Rendering: SoulX-Singer melody mode tracks the calibrated `f0` targets directly from the metadata path; there is no Praat retargeting from a base TTS voice. Targets far outside the selected clinician prompt’s natural range may sound less natural; pitch-tiered prompts mitigate this. The former Kokoro+Praat synthesis path has been removed.
- Recalibration: old phrases/sessions keep their original calibration; new phrases use the new calibration_id (as agreed).
- Verification only: `praat-parselmouth` is used for F0 verification/analysis in the shared verifier, never for synthesis.