# MIT Prototype API (Backend)

FastAPI backend for the prototype Melodic Intonation Therapy (MIT) workflow.

The backend:
- creates intoned reference audio for phrases with the local Kokoro-82M TTS pipeline (no cloud TTS, no synthesis-job workflow),
- serves phrase list / reference audio,
- starts therapy sessions and runs local DSP evaluation (ffmpeg/librosa/scipy/praat-parselmouth) for phase attempts 3-5.

All API routes live under `/api/v1`. Interactive docs are at `/docs` when the server is running.

## Project layout

```text
.
supabase/migrations/20261208000000_mit_prototype.sql
backend/
  .env.example
  requirements.txt
  app/
    __init__.py
    constants.py
    contracts.py
    main.py
    supabase_client.py
    routers/
      __init__.py
      attempts.py
      phrases.py
    scripts/
      __init__.py
      preview_kokoro_intoned.py
      seed_premade_phrases.py
    services/
      audio_normalization.py
      audio_utils.py
      dtw_alignment.py
      evaluation.py
      intoned_synthesis.py
      pitch.py
      pronunciation.py
      prosody.py
      scoring.py
      session_persistence.py
      syllable_stress.py
      tts_base.py
  tests/
    conftest.py
    test_attempts.py
    test_audio_utils.py
    test_evaluation.py
    test_evaluation_audio_normalization.py
    test_evaluation_dtw.py
    test_intoned_synthesis.py
    test_main.py
    test_phrases_api.py
    test_pitch.py
    test_pronunciation.py
    test_prosody.py
    test_scoring.py
    test_seed_premade_phrases.py
    test_sessions.py
    test_syllable_stress.py
    test_tts_base.py
```

## Prerequisites

- **Python 3.11+** (3.12 known-working); `pip`; a venv.
- **ffmpeg + ffprobe** on PATH; required for Phase 3-5 attempt audio normalization. Override with `FFMPEG_BINARY` / `FFPROBE_BINARY`.
- A **Supabase** project (URL + service role key) with the prototype schema applied.
- **Kokoro-82M** (local): the first run downloads the model + voice from Hugging Face (`hexgrad/Kokoro-82M`) and caches it under `~/.cache/huggingface/hub/models--hexgrad--Kokoro-82M`. Requires internet once. Kokoro is the only production TTS engine; there is no cloud TTS or fabricated-audio fallback.

## Setup

```powershell
# from repo root
cd backend
python -m venv venv
.\venv\Scripts\activate
python -m pip install -r requirements.txt

# configure environment
Copy-Item .env.example .env
```

`backend/app/main.py` loads `backend/.env` at startup. Real environment variables also work.

## Environment variables (backend/.env)

| Variable | Purpose |
|---|---|
| `SUPABASE_URL` | Supabase project URL (all DB/storage endpoints) |
| `SUPABASE_SERVICE_ROLE_KEY` | Server-only service-role key; never expose to clients |
| `KOKORO_VOICE` | Kokoro voice pack name; unset = auto-selected from calibrated F0 (`am_adam` below 165 Hz low, else `af_heart`) |
| `KOKORO_VOICE_PATH` | Optional local `.pt` voice pack; overrides `KOKORO_VOICE` and auto-selection |
| `KOKORO_REPO_ID` | Hugging Face repo (default `hexgrad/Kokoro-82M`) |
| `KOKORO_LANG_CODE` | `a` (American English) or `b` (British) |
| `KOKORO_DEVICE` | `cpu` or `cuda`; unset = auto-detect |
| `KOKORO_SPEED` | Base speed multiplier (default `0.7`, slower so Praat legato stretching stays modest) |
| `FFMPEG_BINARY`, `FFPROBE_BINARY` | ffmpeg/ffprobe executable paths (if not on PATH) |
| `MIT_TEMP_DIR` | Scratch directory for attempt audio processing |
| `CORS_ALLOWED_ORIGINS` | Comma-separated allowed browser origins |

## Database

Apply `supabase/migrations/20261208000000_mit_prototype.sql` (creates `phrases`, `therapy_sessions`, `phase_attempts`, private Storage buckets `phrases` and `recordings`, and RLS), then `supabase/migrations/20261219000000_vocal_calibration.sql` (adds `vocal_calibrations`, the nullable `phrases.calibration_id`/`target_low_hz`/`target_high_hz` columns, and the private `calibrations` bucket), then `supabase/migrations/20261221000000_legato_bpm_kokoro_voice.sql` (relaxes the fixed `bpm=55` check to 30–200 BPM and adds the nullable `vocal_calibrations.kokoro_voice` column). Migrations are not applied automatically.

## Start the server

From `backend/` (with the venv active):

```bash
uvicorn app.main:app --reload --port 8000
```

The app is `app.main:app` when the current directory is `backend/`. Verify: `curl http://127.0.0.1:8000/health` -> `{"status":"ok"}`. Interactive docs: `http://127.0.0.1:8000/docs`.

## Run the tests

From the repository root:

```bash
python -m pytest
```

The suite uses in-memory fake Supabase/storage clients and synthetic TTS; no real Supabase project, Kokoro model, or ffmpeg is required for the unit tests.

## Seed pre-made phrases

```bash
python -m backend.app.scripts.seed_premade_phrases
```

(or from `backend/`: `python -m app.scripts.seed_premade_phrases`)

Seeds "I want water" and "Sleepy" with real intoned audio. Idempotent; requires Supabase + Kokoro + Praat.

## Preview Kokoro intoned audio

```bash
python -m backend.app.scripts.preview_kokoro_intoned --text "I want water"
```

(or from `backend/`: `python -m app.scripts.preview_kokoro_intoned`)

Writes preview WAVs to a temporary output directory; never uploads or inserts rows.

Options: `--comfortable-f0-hz HZ` renders against calibrated `low=HZ / high=+3 st` targets (and auto-selects the Kokoro voice); `--bpm N` (repeatable) renders at other tempos, e.g. `--bpm 45 --bpm 55 --bpm 75`; `--calibration-matrix` renders each text at 100/130.8/170/240 Hz across the requested BPMs for A/B listening.

## API summary

| Method & path | Purpose |
|---|---|
| `GET /health` | Liveness check |
| `POST /api/v1/phrases` | Create + synthesize + cache an intoned phrase (201) |
| `GET /api/v1/phrases` | List phrases |
| `GET /api/v1/phrases/{phrase_id}/reference-audio` | Stream the phrase's reference WAV (404 if not ready) |
| `POST /api/v1/calibrations` | Upload a sustained vowel; measure comfortable F0 and store calibration (201) |
| `GET /api/v1/calibrations/{calibration_id}` | Fetch a stored calibration (404 if not found) |
| `POST /api/v1/sessions` | Start a therapy session for a ready phrase (201) |
| `GET /api/v1/sessions/{session_id}` | Session summary with phase attempts |
| `POST /api/v1/sessions/{session_id}/attempts` | Submit a phase recording (multipart) + metadata JSON; scoring runs in background (201) |
| `GET /api/v1/attempts/{attempt_id}` | Attempt result / scores |
| `POST /api/v1/attempts/{attempt_id}/override` | Clinician override of pass/overridden only |

There are no synthesis-jobs endpoints; phrase creation is synchronous (create + synthesize + cache in one request).

### Request parameters by endpoint

JSON bodies unless marked **multipart/form-data** (send files with form fields, not a JSON body). Path params are shown as `{name}`; there are no query params on any endpoint. Typical flow: `POST /calibrations` (optional) → copy its `data.id` into `calibration_id` on `POST /phrases` → copy the phrase `id` into `phrase_id` on `POST /sessions` → submit attempts under that session. Phrase endpoints return the `Phrase` object/list directly; calibration, session, and attempt endpoints return the `{code, message, data}` envelope — take ids from `data.id` there.

#### `GET /health`
No parameters. Returns `{"status":"ok"}`.

#### `POST /api/v1/phrases` — create + synthesize an intoned phrase (201)
JSON body (`PhraseCreate`); only `text` is required:

| Field | Type | Required | Notes |
|---|---|---|---|
| `text` | string | **yes** | Phrase to intone (whitespace-collapsed); non-empty, ≤200 chars, ≤32 syllables |
| `question_prompt` | string \| null | no | Clinician prompt shown with the phrase; omit/null/blank → `"What would you like to say?"`; ≤500 chars |
| `calibration_id` | string (UUID) \| null | no | `data.id` from `POST /calibrations`; renders at that patient's low/high F0 targets and auto-selected voice. Omit for the default 130.8/155.6 Hz melody. Unknown/malformed → 404 `CALIBRATION_NOT_FOUND` |
| `bpm` | number | no | Tempo, 30–200; omit → 55 |

Minimal (default melody/tempo):
```json
{ "text": "I want water" }
```
Calibrated:
```json
{
  "text": "I want water",
  "question_prompt": "You are thirsty. What do you say?",
  "calibration_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
  "bpm": 55
}
```
Response is the stored `Phrase` (`id`, `bpm`, `syllables`, `syllable_onsets_ms`, `reference_f0_hz`, `reference_audio_path`, …) — save `id` as `phrase_id` for sessions.

#### `GET /api/v1/phrases`
No parameters. Returns a list of `Phrase` objects.

#### `GET /api/v1/phrases/{phrase_id}/reference-audio`
Path param `phrase_id` = `id` from `POST /phrases`. No body/query. Streams the reference WAV (`audio/wav`); 404 `PHRASE_NOT_FOUND` (unknown id) or `REFERENCE_AUDIO_NOT_READY` (no audio yet).

#### `POST /api/v1/calibrations` — measure comfortable F0 (201, multipart/form-data)
| Field | Type | Required | Notes |
|---|---|---|---|
| `recording` | file | **yes** | Sustained-vowel recording (`.wav`/`.m4a`/`.aac`/`.webm`, ≤32 MB, 1–15 s) |
| `metadata` | string (JSON) | no | Form field containing a JSON **string**, e.g. `{"vowel":"aah"}`; `vowel` is `"aah"` or `"uhh"` (default `"aah"`) |

```bash
curl -F recording=@vowel.wav -F 'metadata={"vowel":"aah"}' http://127.0.0.1:8000/api/v1/calibrations
```
Response `data` contains `id` (→ use as `calibration_id` on phrase creation), `f0_hz`, `low_hz`, `high_hz`, `voiced_ratio`, `stability_semitones`.

#### `GET /api/v1/calibrations/{calibration_id}`
Path param `calibration_id` = `data.id` from the POST above. No body. 404 `CALIBRATION_NOT_FOUND` if unknown/malformed.

#### `POST /api/v1/sessions` — start a therapy session (201)
JSON body; `phrase_id` (string, required, non-empty) = `id` from `POST /phrases`. The phrase must already have ready reference audio/metadata, else 422 `PHRASE_NOT_READY` (404 `PHRASE_NOT_FOUND` if unknown):
```json
{ "phrase_id": "22222222-2222-4222-8222-222222222222" }
```
Response `data.id` is the `session_id` for attempts.

#### `GET /api/v1/sessions/{session_id}`
Path param `session_id` = `data.id` from session creation. No body. Returns the session plus its `phase_results` (attempts).

#### `POST /api/v1/sessions/{session_id}/attempts` — submit a scored recording (201, multipart/form-data)
| Field | Type | Required | Notes |
|---|---|---|---|
| `recording` | file | **yes** | Patient recording (`.wav`/`.m4a`/`.aac`/`.webm`, ≤32 MB) |
| `metadata` | string (JSON) | **yes** | Form field containing a JSON **string** (`AttemptMetadata`, below) |

`metadata` JSON fields:
| Field | Type | Required | Notes |
|---|---|---|---|
| `phase_number` | int | **yes** | `3`, `4`, or `5` only |
| `attempt_number` | int > 0 | **yes** | Per-phase attempt counter (1, 2, 3…); reusing one → 409 `DUPLICATE_ATTEMPT` |
| `tap_timestamps_ms` | number[] | **yes** | Tap times in ms; use the phrase's `syllable_onsets_ms` as the beat reference |
| `active_start_ms` | number ≥ 0 | **yes** | Start of the scored window in the recording |
| `active_end_ms` | number ≥ 0 | **yes** | End of the scored window; must be ≥ `active_start_ms`, within the recording, window ≥250 ms |
| `recording_filename` | string \| null | no | Optional; otherwise taken from the uploaded file |
| `recording_content_type` | string \| null | no | Optional; otherwise taken from the uploaded file |

```bash
curl -F recording=@attempt.m4a \
  -F 'metadata={"phase_number":3,"attempt_number":1,"tap_timestamps_ms":[0,1090.9,2181.8,3272.7],"active_start_ms":200,"active_end_ms":4200}' \
  http://127.0.0.1:8000/api/v1/sessions/<session_id>/attempts
```
Scoring runs in the background: the 201 response has `evaluation_status: "pending"` — poll `GET /attempts/{attempt_id}` until it changes. Recording must be 200 ms–120 s total.

#### `GET /api/v1/attempts/{attempt_id}`
Path param `attempt_id` = `data.id` from the attempt POST. No body. Returns scores once evaluated (`evaluation_status`, `pronunciation_score`, `prosody_score`, `pitch_score`, `passed`, `overridden`).

#### `POST /api/v1/attempts/{attempt_id}/override`
Path param `attempt_id` only — **no request body or fields**. Sets `passed=true` and `overridden=true`; measured scores are left unchanged.

## Data flow

- **Vocal calibration** (`POST /api/v1/calibrations`): the client records a sustained "aahh"/"uhhh"; the backend normalizes it to 16 kHz mono WAV (ffmpeg), measures the comfortable F0 with `librosa.pyin` (robust median + stability checks; requires ≥30 voiced frames and rejects octave-cluster/creaky tracks), derives `low_hz = f0` and `high_hz = low_hz * 2^(3/12)` (+3 semitones), logs/records the auto-selected Kokoro voice, uploads the WAV to the private `calibrations` bucket, and inserts a `vocal_calibrations` row.
- **Phrase creation** (`POST /api/v1/phrases`): syllabify + lexical stress (`services/syllable_stress.py`), synthesize base speech with Kokoro at the slower default speed 0.7 and a voice auto-selected from the calibrated F0 unless `KOKORO_VOICE`/`KOKORO_VOICE_PATH` pins one (`services/tts_base.py` -> `services/intoned_synthesis.py`, run in a threadpool), anti-aliased-resample 24 kHz → 16 kHz, then render each syllable legato-style: the vowel nucleus (from phoneme alignments; uniform fallback) is Praat-stretched to fill ~92% of its beat while consonants stay near natural speed, and pitch uses a shaped contour (60 ms onset glide + ±8¢ micro-variation centred on the target) instead of a flat tier. Hann cross-fades smooth the active syllable boundaries; syllable onsets stay on the beat grid (default 55 BPM, overridable per request with `bpm`). Verification requires the steady-state core median within ±35¢ of target, ≥70% of core frames within ±50¢, and ≥20% voiced coverage per slot. Renders a 16 kHz mono 16-bit PCM WAV (exactly N beats), uploads it to the private `phrases` storage bucket, then inserts the phrase row (syllables, onsets, F0, bpm, reference audio path). An identical existing render (same text/bpm/calibration/prompt) is reused instead of re-synthesizing. Per-syllable targets default to `F_LOW_HZ=130.8` / `F_HIGH_HZ=155.6`; when `calibration_id` is supplied, they use the calibration's low/high targets instead (and the phrase row stores `calibration_id`, `target_low_hz`, `target_high_hz`).
- **Attempts** (Phases 3-5): submit a recording (multipart `recording` + JSON `metadata`: `phase_number`, `attempt_number`, `tap_timestamps_ms`, trim window). The recording is validated (decode, duration, trim) and normalized to 16 kHz mono 16-bit PCM. Scoring runs in the background: ffmpeg/librosa/scipy DSP - pronunciation (MFCC + DTW alignment over reference-active syllable windows), prosody (DTW warping-path deviation), pitch (per-syllable F0 via pyin vs. the reference contour; Phases 3/4 only). Phase gates (pronunciation/prosody >= 80 for Phases 3-5; pitch >= 60 for Phases 3/4; Phase 5 pitch exempt). Failed evaluations are stored as `evaluation_status='failed'` with an error code/message; scores are never invented.
- **Override** only changes `passed` + `overridden`; it never changes measured DSP scores.

## Tuning the generated sentence (intoned reference audio)

The "sentence generated" is the intoned reference WAV produced for each phrase (55 BPM by default; pass `bpm` on `POST /api/v1/phrases` or `synthesize(..., bpm=...)` for other tempos). It is synthesized when you call `POST /api/v1/phrases` (Kokoro + Praat run in a threadpool so the event loop is not blocked). Adjust the files, functions, variables, and constants below to change what that sentence sounds like, how it is timed, or which syllables get the high/low melody notes.

### 1. Which sentence gets generated — the phrase text
- Input: the `text` field in the `POST /api/v1/phrases` request body. It is normalized (whitespace collapsed) and must be non-empty in `backend/app/services/intoned_synthesis.py::IntonedSynthesisService.synthesize`.

### 2. Base speech (Kokoro TTS) — `backend/app/services/tts_base.py`
- `KokoroTts.synthesize(text, voice=None, speed=None)` — renders base speech via the local Kokoro pipeline; `get_base_tts()` builds it from environment variables at startup. `voice`/`speed` optionally override per call.
- `KOKORO_SPEED` env var (default `0.7`, `KOKORO_DEFAULT_SPEED`) — base speed multiplier (`_resolve_speed`); slower native speech means Praat needs less stretching for legato fill.
- `KOKORO_VOICE` env var (unset by default) — Kokoro voice pack name (`_voice_argument`). When unset (and no `KOKORO_VOICE_PATH`), intoned synthesis auto-selects via `select_kokoro_voice(low_hz, high_hz)`: `am_adam` for calibrated `low_hz < 165`, else `af_heart` (`KOKORO_VOICE_SPLIT_HZ=165.0`); a warning is logged when the implied pitch shift exceeds 6 semitones.
- `KOKORO_VOICE_PATH` env var — optional local `.pt` voice pack; overrides `KOKORO_VOICE`.
- `KOKORO_REPO_ID` env var (default `hexgrad/Kokoro-82M`) — Hugging Face model repo.
- `KOKORO_LANG_CODE` env var (`a` = American English, `b` = British English).
- `KOKORO_DEVICE` env var (`cpu` or `cuda`; unset = Kokoro auto-select).
- Constant: `KOKORO_SAMPLE_RATE_HZ = 24_000` — Kokoro source sample rate; resampled to 16 kHz during intoned rendering.
- Environment file: `backend/.env` (see the "Environment variables" table for the full list).

### 3. Syllable split + lexical stress (which syllables are high vs low) — `backend/app/services/syllable_stress.py`
- `SyllableStressService.plan(text, bpm=BPM)` — tokenizes, syllabifies, assigns lexical stress, applies the function-word rule, and assigns per-syllable onsets (`syllable_onsets_ms(count, bpm)`; onset i = i × 60000/bpm ms, with the exact reported `T_BEAT_MS` at the default 55 BPM). The plan also records `bpm`.
- `f0_for_stress(stress)` — maps `"high"` → `F_HIGH_HZ` and `"low"` → `F_LOW_HZ`.
- `FUNCTION_WORDS` frozenset — words forced to `"low"` regardless of CMU/g2p lexical stress (articles, pronouns, prepositions, etc.).
- `CONTRACTION_FUNCTION_WORDS` — contraction variants forced to low.
- `CMU_VOWELS`, `PRIMARY_STRESS`, `SECONDARY_STRESS`, `UNSTRESSED` — ARPAbet vowel/stress digit handling.
- `default_syllabification_backend()` — selects `cmudict` → `g2p_en` → deterministic heuristic fallback per word.

### 4. Pitch melody + beat timing (the intonation) — `backend/app/services/intoned_synthesis.py` + `backend/app/core/constants.py`
- `BPM = 55` and `T_BEAT_MS = 1090.9` are the defaults — one syllable per beat; output duration is exactly N beats. Tempo is parameterized end-to-end: `beat_ms_for_bpm(bpm)` / `beat_seconds_for_bpm(bpm)` in `core/constants.py`, threaded through `plan()`, `synthesize(..., bpm=...)`, rendering, and verification (per-request `bpm` on `POST /api/v1/phrases`, 30–200).
- `F_LOW_HZ = 130.8` (C3) and `F_HIGH_HZ = 155.6` (Eb3) — the two default melody notes; `f0_for_stress` picks one per syllable stress (or the calibrated pair).
- `IntonedSynthesisService.synthesize(text, phrase_id, pitch_targets=None, calibration_id=None, bpm=BPM)` — orchestrates voice selection → base speech → span extraction → per-syllable legato retarget → beat-grid placement → WAV encode → verification. Retries fall back meaningfully: phoneme vowel-aware → energy alignment + uniform stretch → phoneme alignment at a gentler 85% fill.
- `render_retargeted_syllable(..., target_duration_seconds=None, previous_f0_hz=None, vowel_span_seconds=None)` — Praat per-syllable retarget with legato fill: stretches to the target duration (vowel nucleus only when `vowel_span_seconds` is given, consonants capped, vowel capped at 4.0×; uniform otherwise), compresses over-long syllables to fit, and applies a shaped PitchTier via `_praat_retarget_shaped_f0` (60 ms glide from `previous_f0_hz` onto the target + ±8¢ micro-variation; `_praat_retarget_constant_f0` remains as a compatible alias).
- `_render_intoned_samples(..., bpm=BPM, vowel_aware=True, fill_ratio=LEGATO_FILL_RATIO)` — places processed syllables onto the exact N-beat grid (target fill 92% of each beat), applies capped RMS matching across syllables and Hann raised-cosine fades at the active syllable boundaries (onsets unchanged).
- `verify_rendered_phrase(..., bpm=BPM)` — enforces beat-grid onsets at the given tempo, exact N-beat duration, and pitch accuracy on the rendered output: steady-state core median within ±35¢, ≥70% of core frames within ±50¢, and ≥20% voiced coverage per slot.
- Module constants in `intoned_synthesis.py`: `PITCH_FLOOR_HZ=60.0`, `PITCH_CEILING_HZ=500.0`, `CROSS_FADE_MS=20.0` (tail), `CROSS_FADE_IN_MS=12.0` (head, keeps plosive attacks crisp), `ONSET_GLIDE_MS=60.0`, `MICRO_VARIATION_CENTS=8.0`, `MIN_SYLLABLE_ACTIVE_SECONDS=0.03`, `PRAAT_MIN_ANALYSIS_SECONDS=0.12`, `_F0_TOLERANCE_CENTS=50.0`, `_F0_MEDIAN_TOLERANCE_CENTS=35.0`.
- Legato constants in `core/constants.py`: `LEGATO_FILL_RATIO=0.92`, `MAX_VOWEL_STRETCH_RATIO=4.0`, `MAX_CONSONANT_STRETCH_RATIO=1.25`, `KOKORO_DEFAULT_SPEED=0.7`, `KOKORO_VOICE_MALE="am_adam"`, `KOKORO_VOICE_FEMALE="af_heart"`, `KOKORO_VOICE_SPLIT_HZ=165.0`.

### 6. Vocal calibration (optional per-phrase melody targets)

By default, every phrase is rendered with the fixed two-note melody `F_LOW_HZ=130.8` / `F_HIGH_HZ=155.6`. A clinician can instead capture a patient's comfortable pitch and render phrases against that:

- `POST /api/v1/calibrations` (multipart `recording` + optional `metadata` JSON `{"vowel": "aah" | "uhh"}`) measures the sustained vowel's comfortable F0 and stores `low_hz`/`high_hz` targets.
- Pass `calibration_id` on `POST /api/v1/phrases` to render that phrase with the stored targets: the comfortable F0 becomes the low note, and the high note is `low_hz * 2^(3/12)` (+3 semitones, `MELODY_INTERVAL_SEMITONES`).
- When `calibration_id` is omitted, `F_LOW_HZ`/`F_HIGH_HZ` remain the defaults (backward compatible).
- Related constants in `backend/app/core/constants.py`: `MELODY_INTERVAL_SEMITONES=3.0`, `CALIBRATION_F0_MIN_HZ=65.0`, `CALIBRATION_F0_MAX_HZ=330.0`, `CALIBRATION_STORAGE_BUCKET="calibrations"`, `CALIBRATION_OBJECT_PATH_TEMPLATE="{calibration_id}/vowel.wav"`.
- The comfortable-pitch DSP lives in `backend/app/services/vocal_calibration/comfortable_pitch.py` (pyin median + stability/voiced checks; `MIN_VOICED_FRAMES=30` ≈300 ms, plus rejection of bimodal tracks with a strong +12 st octave cluster); the calibration repository and API are `backend/app/services/vocal_calibration/repository.py` and `backend/app/routers/calibrations.py`.
- The selected Kokoro voice for a calibration (`ComfortablePitchResult.kokoro_voice`, auto-selected from `low_hz`) is logged at calibration time and stored in `vocal_calibrations.kokoro_voice` when the 2026-12-21 migration is applied; phrase synthesis re-derives the same voice from the phrase's targets unless a voice is pinned by env.

No new environment variables are required for calibration; it reuses `MIT_TEMP_DIR` and the existing Supabase storage/DB credentials.

### 5. Output audio format — `backend/app/core/constants.py`
- `AUDIO_SAMPLE_RATE_HZ = 16_000`, `AUDIO_CHANNELS = 1`, `AUDIO_SAMPLE_WIDTH_BITS = 16` — the rendered WAV contract (16 kHz mono 16-bit PCM).
- `REFERENCE_OBJECT_PATH_TEMPLATE = "{phrase_id}/ref_55bpm.wav"` — storage object path for the generated reference audio (kept for all tempos; the phrase row's `bpm` column records the actual tempo).
- `resample_to_sample_rate(...)` in `services/create_sentence/audio_utils.py` — anti-aliased 24 kHz → 16 kHz conversion via `scipy.signal.resample_poly` (linear-interpolation fallback), preserving exact duration.
- `DEFAULT_QUESTION_PROMPT = "What would you like to say?"` — fallback `question_prompt` metadata when phrase creation omits it.

### What does NOT affect the generated sentence
- Phase scoring thresholds (`PHASE_3_4_THRESHOLDS`, `PHASE_5_THRESHOLDS` in `core/constants.py`) and the pronunciation/prosody/pitch calibration ceilings in `pronunciation.py`, `prosody.py`, `pitch.py` — these govern whether a user's attempt passes, not how the reference sentence is generated.
- Supabase/CORS/ffmpeg environment variables — these affect connectivity and audio processing plumbing, not the sentence melody or wording.

> **Caution:** the defaults `BPM=55`, `T_BEAT_MS=1090.9`, `F_LOW_HZ`, and `F_HIGH_HZ` are contract constants. Changing the defaults alters every stored phrase's timing/pitch metadata and breaks stored reference audio consistency; the unit tests assert the exact reported values, so tests must be updated alongside any change. Per-phrase tempos (`bpm` ≠ 55) and per-user calibrations are stored on the phrase row (`bpm`, `target_low_hz`/`target_high_hz`) and do not change these defaults.

## Error shape

All API errors use `{detail: {code, message}}` with a stable machine-readable `code` (e.g. `INVALID_PHRASE`, `PHRASE_NOT_READY`, `SYNTHESIS_UNAVAILABLE`).
