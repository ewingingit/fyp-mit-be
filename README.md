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
| `KOKORO_VOICE` | Kokoro voice pack name (default `af_heart`) |
| `KOKORO_VOICE_PATH` | Optional local `.pt` voice pack; overrides `KOKORO_VOICE` |
| `KOKORO_REPO_ID` | Hugging Face repo (default `hexgrad/Kokoro-82M`) |
| `KOKORO_LANG_CODE` | `a` (American English) or `b` (British) |
| `KOKORO_DEVICE` | `cpu` or `cuda`; unset = auto-detect |
| `KOKORO_SPEED` | Base speed multiplier (default `1.0`) |
| `FFMPEG_BINARY`, `FFPROBE_BINARY` | ffmpeg/ffprobe executable paths (if not on PATH) |
| `MIT_TEMP_DIR` | Scratch directory for attempt audio processing |
| `CORS_ALLOWED_ORIGINS` | Comma-separated allowed browser origins |

## Database

Apply `supabase/migrations/20261208000000_mit_prototype.sql` (creates `phrases`, `therapy_sessions`, `phase_attempts`, private Storage buckets `phrases` and `recordings`, and RLS), then `supabase/migrations/20261219000000_vocal_calibration.sql` (adds `vocal_calibrations`, the nullable `phrases.calibration_id`/`target_low_hz`/`target_high_hz` columns, and the private `calibrations` bucket). Migrations are not applied automatically.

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

## Data flow

- **Vocal calibration** (`POST /api/v1/calibrations`): the client records a sustained "aahh"/"uhhh"; the backend normalizes it to 16 kHz mono WAV (ffmpeg), measures the comfortable F0 with `librosa.pyin` (median + stability/voiced checks), derives `low_hz = f0` and `high_hz = low_hz * 2^(3/12)` (+3 semitones), uploads the WAV to the private `calibrations` bucket, and inserts a `vocal_calibrations` row.
- **Phrase creation** (`POST /api/v1/phrases`): syllabify + lexical stress (`services/syllable_stress.py`), synthesize base speech with Kokoro (`services/tts_base.py` -> `services/intoned_synthesis.py`), verify syllable spans + per-syllable F0 targets with Praat, place each syllable on the 55 BPM beat grid, render a 16 kHz mono 16-bit PCM WAV, upload it to the private `phrases` storage bucket, then insert the phrase row (syllables, onsets, F0, reference audio path). Per-syllable targets default to `F_LOW_HZ=130.8` / `F_HIGH_HZ=155.6`; when `calibration_id` is supplied, they use the calibration's low/high targets instead (and the phrase row stores `calibration_id`, `target_low_hz`, `target_high_hz`).
- **Attempts** (Phases 3-5): submit a recording (multipart `recording` + JSON `metadata`: `phase_number`, `attempt_number`, `tap_timestamps_ms`, trim window). The recording is validated (decode, duration, trim) and normalized to 16 kHz mono 16-bit PCM. Scoring runs in the background: ffmpeg/librosa/scipy DSP - pronunciation (MFCC + DTW alignment over reference-active syllable windows), prosody (DTW warping-path deviation), pitch (per-syllable F0 via pyin vs. the reference contour; Phases 3/4 only). Phase gates (pronunciation/prosody >= 80 for Phases 3-5; pitch >= 60 for Phases 3/4; Phase 5 pitch exempt). Failed evaluations are stored as `evaluation_status='failed'` with an error code/message; scores are never invented.
- **Override** only changes `passed` + `overridden`; it never changes measured DSP scores.

## Tuning the generated sentence (intoned reference audio)

The "sentence generated" is the intoned 55 BPM reference WAV produced for each phrase. It is synthesized synchronously when you call `POST /api/v1/phrases`. Adjust the files, functions, variables, and constants below to change what that sentence sounds like, how it is timed, or which syllables get the high/low melody notes.

### 1. Which sentence gets generated — the phrase text
- Input: the `text` field in the `POST /api/v1/phrases` request body. It is normalized (whitespace collapsed) and must be non-empty in `backend/app/services/intoned_synthesis.py::IntonedSynthesisService.synthesize`.

### 2. Base speech (Kokoro TTS) — `backend/app/services/tts_base.py`
- `KokoroTts.synthesize(text)` — renders base speech via the local Kokoro pipeline; `get_base_tts()` builds it from environment variables at startup.
- `KOKORO_SPEED` env var (default `1.0`) — base speed multiplier (`_resolve_speed`).
- `KOKORO_VOICE` env var (default `af_heart`) — Kokoro voice pack name (`_voice_argument`).
- `KOKORO_VOICE_PATH` env var — optional local `.pt` voice pack; overrides `KOKORO_VOICE`.
- `KOKORO_REPO_ID` env var (default `hexgrad/Kokoro-82M`) — Hugging Face model repo.
- `KOKORO_LANG_CODE` env var (`a` = American English, `b` = British English).
- `KOKORO_DEVICE` env var (`cpu` or `cuda`; unset = Kokoro auto-select).
- Constant: `KOKORO_SAMPLE_RATE_HZ = 24_000` — Kokoro source sample rate; resampled to 16 kHz during intoned rendering.
- Environment file: `backend/.env` (see the "Environment variables" table for the full list).

### 3. Syllable split + lexical stress (which syllables are high vs low) — `backend/app/services/syllable_stress.py`
- `SyllableStressService.plan(text)` — tokenizes, syllabifies, assigns lexical stress, applies the function-word rule, and assigns per-syllable onsets (`syllable_onsets_ms`).
- `f0_for_stress(stress)` — maps `"high"` → `F_HIGH_HZ` and `"low"` → `F_LOW_HZ`.
- `FUNCTION_WORDS` frozenset — words forced to `"low"` regardless of CMU/g2p lexical stress (articles, pronouns, prepositions, etc.).
- `CONTRACTION_FUNCTION_WORDS` — contraction variants forced to low.
- `CMU_VOWELS`, `PRIMARY_STRESS`, `SECONDARY_STRESS`, `UNSTRESSED` — ARPAbet vowel/stress digit handling.
- `default_syllabification_backend()` — selects `cmudict` → `g2p_en` → deterministic heuristic fallback per word.

### 4. Pitch melody + beat timing (the intonation) — `backend/app/services/intoned_synthesis.py` + `backend/app/core/constants.py`
- `BPM = 55` and `T_BEAT_MS = 1090.9` — one syllable per beat; output duration is exactly N beats (onset i = i × T_BEAT_MS).
- `F_LOW_HZ = 130.8` (C3) and `F_HIGH_HZ = 155.6` (Eb3) — the two melody notes; `f0_for_stress` picks one per syllable stress.
- `IntonedSynthesisService.synthesize(text, phrase_id)` — orchestrates base speech → span extraction → per-syllable retarget → beat-grid placement → WAV encode → verification.
- `render_retargeted_syllable(...)` — Praat per-syllable F0 flatten + retarget to the target note (with pitch-preserving time compression for over-long syllables).
- `_render_intoned_samples(...)` — places processed syllables onto the exact beat grid with cross-fades.
- `verify_rendered_phrase(...)` — enforces beat-grid onsets, exact N-beat duration, and per-syllable F0 within tolerance against the rendered output.
- Module constants in `intoned_synthesis.py`: `PITCH_FLOOR_HZ=60.0`, `PITCH_CEILING_HZ=500.0`, `CROSS_FADE_MS=20.0`, `MIN_SYLLABLE_ACTIVE_SECONDS=0.03`, `PRAAT_MIN_ANALYSIS_SECONDS=0.12`, `END_OF_SYLLABLE_GAP_SECONDS=0.04`, `_F0_TOLERANCE_CENTS=50.0`.

### 6. Vocal calibration (optional per-phrase melody targets)

By default, every phrase is rendered with the fixed two-note melody `F_LOW_HZ=130.8` / `F_HIGH_HZ=155.6`. A clinician can instead capture a patient's comfortable pitch and render phrases against that:

- `POST /api/v1/calibrations` (multipart `recording` + optional `metadata` JSON `{"vowel": "aah" | "uhh"}`) measures the sustained vowel's comfortable F0 and stores `low_hz`/`high_hz` targets.
- Pass `calibration_id` on `POST /api/v1/phrases` to render that phrase with the stored targets: the comfortable F0 becomes the low note, and the high note is `low_hz * 2^(3/12)` (+3 semitones, `MELODY_INTERVAL_SEMITONES`).
- When `calibration_id` is omitted, `F_LOW_HZ`/`F_HIGH_HZ` remain the defaults (backward compatible).
- Related constants in `backend/app/core/constants.py`: `MELODY_INTERVAL_SEMITONES=3.0`, `CALIBRATION_F0_MIN_HZ=65.0`, `CALIBRATION_F0_MAX_HZ=330.0`, `CALIBRATION_STORAGE_BUCKET="calibrations"`, `CALIBRATION_OBJECT_PATH_TEMPLATE="{calibration_id}/vowel.wav"`.
- The comfortable-pitch DSP lives in `backend/app/services/vocal_calibration/comfortable_pitch.py` (pyin median + stability/voiced checks); the calibration repository and API are `backend/app/services/vocal_calibration/repository.py` and `backend/app/routers/calibrations.py`.

No new environment variables are required for calibration; it reuses `MIT_TEMP_DIR` and the existing Supabase storage/DB credentials.

### 5. Output audio format — `backend/app/core/constants.py`
- `AUDIO_SAMPLE_RATE_HZ = 16_000`, `AUDIO_CHANNELS = 1`, `AUDIO_SAMPLE_WIDTH_BITS = 16` — the rendered WAV contract (16 kHz mono 16-bit PCM).
- `REFERENCE_OBJECT_PATH_TEMPLATE = "{phrase_id}/ref_55bpm.wav"` — storage object path for the generated reference audio.
- `DEFAULT_QUESTION_PROMPT = "What would you like to say?"` — fallback `question_prompt` metadata when phrase creation omits it.

### What does NOT affect the generated sentence
- Phase scoring thresholds (`PHASE_3_4_THRESHOLDS`, `PHASE_5_THRESHOLDS` in `core/constants.py`) and the pronunciation/prosody/pitch calibration ceilings in `pronunciation.py`, `prosody.py`, `pitch.py` — these govern whether a user's attempt passes, not how the reference sentence is generated.
- Supabase/CORS/ffmpeg environment variables — these affect connectivity and audio processing plumbing, not the sentence melody or wording.

> **Caution:** `BPM`, `T_BEAT_MS`, `F_LOW_HZ`, and `F_HIGH_HZ` are contract constants. Changing them alters every stored phrase's timing/pitch metadata and breaks stored reference audio consistency; the unit tests assert the exact reported values, so tests must be updated alongside any change.

## Error shape

All API errors use `{detail: {code, message}}` with a stable machine-readable `code` (e.g. `INVALID_PHRASE`, `PHRASE_NOT_READY`, `SYNTHESIS_UNAVAILABLE`).
