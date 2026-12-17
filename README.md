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

Apply `supabase/migrations/20261208000000_mit_prototype.sql` (creates `phrases`, `therapy_sessions`, `phase_attempts`, private Storage buckets `phrases` and `recordings`, and RLS). It is not applied automatically.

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
| `POST /api/v1/sessions` | Start a therapy session for a ready phrase (201) |
| `GET /api/v1/sessions/{session_id}` | Session summary with phase attempts |
| `POST /api/v1/sessions/{session_id}/attempts` | Submit a phase recording (multipart) + metadata JSON; scoring runs in background (201) |
| `GET /api/v1/attempts/{attempt_id}` | Attempt result / scores |
| `POST /api/v1/attempts/{attempt_id}/override` | Clinician override of pass/overridden only |

There are no synthesis-jobs endpoints; phrase creation is synchronous (create + synthesize + cache in one request).

## Data flow

- **Phrase creation** (`POST /api/v1/phrases`): syllabify + lexical stress (`services/syllable_stress.py`), synthesize base speech with Kokoro (`services/tts_base.py` -> `services/intoned_synthesis.py`), verify syllable spans + per-syllable F0 targets (`F_LOW_HZ=130.8`, `F_HIGH_HZ=155.6`) with Praat, place each syllable on the 55 BPM beat grid, render a 16 kHz mono 16-bit PCM WAV, upload it to the private `phrases` storage bucket, then insert the phrase row (syllables, onsets, F0, reference audio path).
- **Attempts** (Phases 3-5): submit a recording (multipart `recording` + JSON `metadata`: `phase_number`, `attempt_number`, `tap_timestamps_ms`, trim window). The recording is validated (decode, duration, trim) and normalized to 16 kHz mono 16-bit PCM. Scoring runs in the background: ffmpeg/librosa/scipy DSP - pronunciation (MFCC + DTW alignment over reference-active syllable windows), prosody (DTW warping-path deviation), pitch (per-syllable F0 via pyin vs. the reference contour; Phases 3/4 only). Phase gates (pronunciation/prosody >= 80 for Phases 3-5; pitch >= 60 for Phases 3/4; Phase 5 pitch exempt). Failed evaluations are stored as `evaluation_status='failed'` with an error code/message; scores are never invented.
- **Override** only changes `passed` + `overridden`; it never changes measured DSP scores.

## Error shape

All API errors use `{detail: {code, message}}` with a stable machine-readable `code` (e.g. `INVALID_PHRASE`, `PHRASE_NOT_READY`, `SYNTHESIS_UNAVAILABLE`).
