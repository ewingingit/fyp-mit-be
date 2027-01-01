# MIT Prototype API (Backend)

FastAPI backend for the prototype Melodic Intonation Therapy (MIT) workflow.

The backend:
- creates intoned reference audio for phrases with the local **SoulX-Singer** GPU sidecar (sole renderer; no cloud TTS, no synthesis-job workflow),
- serves phrase list / reference audio,
- starts therapy sessions and runs local DSP evaluation (ffmpeg/librosa/scipy) for phase attempts 3-5; `praat-parselmouth` is used for verification/analysis only, never synthesis.

SoulX-Singer runs as a separate localhost GPU service (`soulx_service/`, Python 3.10 + CUDA). This backend stays Python 3.12 CPU-only and calls it over HTTP. When the sidecar is down, unreachable, or its model is not loaded, phrase synthesis returns **503 `SYNTHESIS_UNAVAILABLE`** — there is no automatic fallback.

All API routes live under `/api/v1`. Interactive docs are at `/docs` when the server is running.

## Project layout

```text
.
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
      preview_soulx_intoned.py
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
- A **Supabase** project (URL, anon key, and server-only service-role key). Auth profiles require the migration noted below.
- **SoulX-Singer GPU sidecar** (local): the sole intoned-synthesis renderer. It runs upstream SoulX-Singer in a separate Python 3.10 + CUDA environment (WSL2 Ubuntu or Docker), needs ~12 GB VRAM, and serves the model on `http://127.0.0.1:8010` with the checkpoint loaded once at startup. See [soulx_service/README.md](soulx_service/README.md) and [docs/soul-singerX.md](docs/soul-singerX.md) §10 for setup. There is no cloud TTS or fabricated-audio fallback; sidecar downtime returns 503 `SYNTHESIS_UNAVAILABLE`.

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
| `SUPABASE_ANON_KEY` | Supabase public/anon key used by backend Auth operations; do not expose to app clients |
| `SUPABASE_SERVICE_ROLE_KEY` | Server-only service-role key; never expose to clients |
| `APP_ENVIRONMENT` | Environment name; set exactly `production` in production to disable demo seeding (default `development`) |
| `MIT_DEMO_PASSWORD` | Local-only disposable password for demo account seeding; 12–128 characters, never commit |
| `SOULX_ENDPOINT` | GPU sidecar base URL (default `http://127.0.0.1:8010`) |
| `SOULX_PROMPT_ID` | `auto` (pitch-tiered prompt selection) or an explicit prompt ID from `soulx_service/prompts/` |
| `SOULX_CONTROL` | `melody` (default, per-frame F0 contour) or `score` (A/B only) |
| `SOULX_CFG` | Classifier-free guidance scale (default `2.5`) |
| `SOULX_TIMEOUT_S` | Per-request sidecar HTTP timeout in seconds (default `120`) |
| `FFMPEG_BINARY`, `FFPROBE_BINARY` | ffmpeg/ffprobe executable paths (if not on PATH) |
| `MIT_TEMP_DIR` | Scratch directory for attempt audio processing |
| `CORS_ALLOWED_ORIGINS` | Comma-separated allowed browser origins |

Sidecar-only settings (`SOULX_HOME`, `SOULX_MODEL_PATH`, `SOULX_PROMPTS_DIR`, `SOULX_DEVICE`, `SOULX_FP16`) live in the sidecar's own environment, not `backend/.env`. There are no synthesis-engine or fallback environment variables: SoulX-Singer is always used.

## Database

SQL migrations live in `backend/app/db/supabase/migrations/` and are not applied automatically. Apply them in timestamp order to a disposable local Supabase project first. Authentication requires `20261229000000_user_profiles.sql`; ownership and clinician relationships require `20261229010000_patient_ownership_and_relationships.sql`; editable display names require `20261231000000_profile_display_name.sql`. Do not run migrations against a remote project without explicit review and deployment approval.

### Authentication and patient access

- Routes: `POST /api/v1/auth/signup`, `/login`, `/refresh`, `/logout`; `GET /api/v1/auth/me`. Signup role allowlist is `patient | clinician`; password length is 12–128 characters. Login, refresh, and `/auth/me` profiles include the optional `display_name`.
- Profile routes: `GET /api/v1/profile` returns the authenticated user's profile envelope; `PATCH /api/v1/profile` updates only `display_name` (whitespace normalized, 1–80 printable characters; `null` or blank clears it). Identity fields (`user_id`, `email`, `role`) and unknown fields are rejected with `422`.
- Signup returns a generic `202 {accepted:true}` result to avoid email enumeration. If email confirmation is enabled, confirm email then log in.
- Login/refresh return access and refresh tokens plus expiry metadata. Store both in platform secure storage; send access token as `Authorization: Bearer <access_token>`. On logout, always delete local tokens. Supabase access tokens remain valid until expiry even after refresh-session revocation.
- Demo identities are optional local fixtures. Set local `MIT_DEMO_PASSWORD` then run `python -m backend.app.scripts.seed_demo_accounts` from repository root. Seeder is idempotent and refuses `APP_ENVIRONMENT=production`.
- Patients own their calibrations, generated phrases, and therapy sessions; attempt access is derived from its session. Patients may create clinician access requests, approve/reject pending requests, and revoke approved access. A clinician can view only patients with an active approved relationship; only clinicians can perform attempt overrides.
- Routes: `POST/GET /api/v1/clinician-patient-requests`, `POST /api/v1/clinician-patient-requests/{request_id}/approve|reject`, `DELETE /api/v1/clinician-patient-relationships/{clinician_id}`, and clinician-only `GET /api/v1/patients` for approved patients. Protected patient-data routes require `Authorization: Bearer <access_token>`.
- Health and shared uncalibrated phrase reads/audio remain public. Uncalibrated transient preview is public; preview using a personal calibration requires the owning patient's token. Patient-owned/calibration-dependent phrases are visible only to their patient and approved clinicians.
- Stage 2 adds `20261229010000_patient_ownership_and_relationships.sql`. Apply migrations in timestamp order from `backend/app/db/supabase/migrations/` to a disposable local project first. Existing sessions and calibrations are left with `patient_id = NULL` and therefore return 404 to all users; do not assign legacy data based on guesswork. Recover such records only through a separately reviewed, identity-verified backfill.
- Do not use the service-role key in clients. SQL migrations are not applied by the application and have not been deployed to any Supabase project.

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

The suite uses in-memory fake Supabase/storage clients and `FakeSoulXRenderer` (deterministic synthetic 24 kHz audio); no real Supabase project, SoulX sidecar/GPU, or ffmpeg is required for the unit tests.

## Seed pre-made phrases

```bash
python -m backend.app.scripts.seed_premade_phrases
```

(or from `backend/`: `python -m app.scripts.seed_premade_phrases`)

Seeds "I want water" and "Sleepy" with real intoned audio. Idempotent; requires Supabase + a running SoulX-Singer sidecar with `model_loaded: true`. If the sidecar is down or not loaded, seeding fails with `SYNTHESIS_UNAVAILABLE` (no fallback).

## Preview SoulX intoned audio

```bash
python -m backend.app.scripts.preview_soulx_intoned --text "I want water"
```

(or from `backend/`: `python -m app.scripts.preview_soulx_intoned --fake`)

Writes preview WAVs to a temporary output directory; never uploads or inserts rows. By default it calls the real sidecar at `SOULX_ENDPOINT`; pass `--fake` to use the deterministic `FakeSoulXRenderer` without a sidecar.

Options: `--comfortable-f0-hz HZ` renders against calibrated `low=HZ / high=+3 st` targets; `--bpm N` (repeatable) renders at other tempos, e.g. `--bpm 45 --bpm 55 --bpm 75`; `--calibration-matrix` renders each text at 100/130.8/170/240 Hz across the requested BPMs for A/B listening; `--output-dir DIR` chooses where WAVs are written.

## API summary

| Method & path | Purpose |
|---|---|
| `GET /health` | Liveness check |
| `GET /api/v1/profile` | Authenticated user's profile (including `display_name`) |
| `PATCH /api/v1/profile` | Update own `display_name`; email, role, and user ID are immutable |
| `POST /api/v1/phrases` | Create + synthesize + cache an intoned phrase (201) |
| `POST /api/v1/phrases/preview` | Transient Test Phrase audition: synthesize and stream WAV bytes with no DB/Storage persistence (200) |
| `GET /api/v1/phrases` | List shared phrases, plus caller-owned/approved patient phrases when authenticated |
| `GET /api/v1/phrases/{phrase_id}/reference-audio` | Stream the phrase's reference WAV (404 if not ready) |
| `POST /api/v1/calibrations` | Upload a sustained vowel; measure comfortable F0 and store calibration (201) |
| `GET /api/v1/calibrations` | List caller's calibrations newest first; clinicians may filter approved patients with `?patient_id=` |
| `GET /api/v1/calibrations/{calibration_id}` | Fetch a stored calibration (404 if not found) |
| `POST /api/v1/sessions` | Start a therapy session for a ready phrase (201) |
| `GET /api/v1/sessions/{session_id}` | Session summary with phase attempts |
| `POST /api/v1/sessions/{session_id}/attempts` | Submit a phase recording (multipart) + metadata JSON; scoring runs in background (201) |
| `GET /api/v1/attempts/{attempt_id}` | Attempt result / scores |
| `POST /api/v1/attempts/{attempt_id}/override` | Clinician override of pass/overridden only |
| `POST /api/v1/clinician-patient-requests` | Clinician requests access to a patient by profile UUID |
| `GET /api/v1/clinician-patient-requests` | List incoming (patient) or outgoing (clinician) requests |
| `POST /api/v1/clinician-patient-requests/{request_id}/approve` | Patient approves pending clinician access |
| `POST /api/v1/clinician-patient-requests/{request_id}/reject` | Patient rejects pending clinician access |
| `DELETE /api/v1/clinician-patient-relationships/{clinician_id}` | Patient revokes approved clinician access |
| `GET /api/v1/patients` | Clinician lists approved patient profiles |

There are no synthesis-jobs endpoints; phrase creation is synchronous (create + synthesize + cache in one request, running the sidecar call in a threadpool). Sidecar unavailable/not loaded → **503 `SYNTHESIS_UNAVAILABLE`**; bad output or failed verification → **500 `SYNTHESIS_FAILED`** (no phrase row is kept ready).

### Request parameters by endpoint

JSON bodies unless marked **multipart/form-data** (send files with form fields, not a JSON body). Path params are shown as `{name}`; the only query parameter is the optional `patient_id` on `GET /api/v1/calibrations`. Authenticate first via signup/login, then use `Authorization: Bearer <access_token>` for protected operations. Patient flow: `POST /calibrations` (optional) → copy its `data.id` into `calibration_id` on `POST /phrases` → copy the phrase `id` into `phrase_id` on `POST /sessions` → submit attempts under that session. Phrase endpoints return the `Phrase` object/list directly; calibration, session, and attempt endpoints return the `{code, message, data}` envelope — take ids from `data.id` there. A clinician must be approved by the patient before accessing patient-owned resources.

#### `GET /health`
No parameters. Returns `{"status":"ok"}`. (The FastAPI app wraps this in the standard envelope.)

#### `GET /api/v1/profile` — current user profile (200)
Requires `Authorization: Bearer <access_token>`. No body/query. Returns `{code, message, data}` where `data` is `{user_id, email, role, display_name, created_at, updated_at}`. `email` is authoritative from Supabase Auth; `role` is resolved from `user_profiles`.

#### `PATCH /api/v1/profile` — update display name (200)
Requires `Authorization: Bearer <access_token>`. JSON body requires `display_name` (`string | null`); unknown fields are rejected.
```json
{ "display_name": "Maya Chen" }
```
`display_name` is trimmed and internal whitespace collapsed, limited to 80 printable characters. Send `null` (or a blank string) to clear it. The response is the same `{code, message, data}` profile envelope. `user_id`, `email`, and `role` cannot be changed here. Storage failure returns `503 PROFILE_UNAVAILABLE`.

#### `POST /api/v1/phrases` — create + synthesize an intoned phrase (201)
JSON body (`PhraseCreate`); only `text` is required:

| Field | Type | Required | Notes |
|---|---|---|---|
| `text` | string | **yes** | Phrase to intone (whitespace-collapsed); non-empty, ≤200 chars, ≤32 syllables |
| `question_prompt` | string \| null | no | Clinician prompt shown with the phrase; omit/null/blank → `"What would you like to say?"`; ≤500 chars |
| `calibration_id` | string (UUID) \| null | no | `data.id` from `POST /calibrations`; renders at that patient's low/high F0 targets (and auto-selects the pitch-tiered SoulX prompt). Omit for the default 130.8/155.6 Hz melody. Unknown/malformed → 404 `CALIBRATION_NOT_FOUND` |
| `bpm` | number | no | Tempo, 25–200; omit → 55 |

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
Response is the stored `Phrase` (`id`, `bpm`, `syllables`, `syllable_onsets_ms`, `reference_f0_hz`, `reference_audio_path`, `synthesis_engine: "soulx"`, `soulx_prompt_id`, …) — save `id` as `phrase_id` for sessions.

#### `POST /api/v1/phrases/preview` — transient Test Phrase audition (200, `audio/wav`)
JSON body (`PhrasePreviewCreate`); only `text` is required. This endpoint never writes a phrase row or uploads to Storage and never creates a session/attempt/score/History entry. The response body is raw WAV bytes (not the JSON envelope) with `Cache-Control: no-store`, `X-Preview-Id` (stable SHA-256 of normalized text + BPM + resolved pitch targets + synthesis engine/prompt), `X-Syllable-Count`, `X-BPM`, and `X-Preview-Cache: hit|miss`.

| Field | Type | Required | Notes |
|---|---|---|---|
| `text` | string | **yes** | Same normalization/limits as `POST /phrases` (non-empty, ≤200 chars, 1–32 syllables) |
| `calibration_id` | string (UUID) \| null | no | Same lookup/errors as `POST /phrases` (404 `CALIBRATION_NOT_FOUND`, 503 `SUPABASE_UNAVAILABLE`) |
| `bpm` | number | no | Preview tempo, 25–70; omit → 55 |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/phrases/preview \
  -H 'Content-Type: application/json' \
  -d '{"text":"I want water","bpm":55}' --output preview.wav
```
Successful previews may be served from a bounded, idle-TTL (10 min) in-memory cache per process (32 entries / 32 MiB max); expired entries are evicted automatically and nothing is written to the database. Errors use the standard `{code, message, data}` envelope (`INVALID_PHRASE`, `VALIDATION_ERROR`, `SYNTHESIS_UNAVAILABLE`, `SYNTHESIS_FAILED`, …).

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

#### `GET /api/v1/calibrations` — calibration status/list (200)
No body. Returns the standard envelope with `data` as an array of `VocalCalibration` objects ordered newest first. An uncalibrated patient gets `data: []`; otherwise `data[0]` is the latest calibration. Patients see only their own calibrations. Clinicians see calibrations for approved patients by default, or pass optional query `patient_id=<uuid>` to scope to one approved patient (malformed or unapproved → 404 `RESOURCE_NOT_FOUND`; repository failure → 503 `SUPABASE_UNAVAILABLE`).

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

- **Vocal calibration** (`POST /api/v1/calibrations`): the client records a sustained "aahh"/"uhhh"; the backend normalizes it to 16 kHz mono WAV (ffmpeg), measures the comfortable F0 with `librosa.pyin` (robust median + stability checks; requires ≥30 voiced frames and rejects octave-cluster/creaky tracks), derives `low_hz = f0` and `high_hz = low_hz * 2^(3/12)` (+3 semitones), uploads the WAV to the private `calibrations` bucket, and inserts a `vocal_calibrations` row.
- **Phrase creation** (`POST /api/v1/phrases`): syllabify + lexical stress (`services/syllable_stress.py`), pick per-syllable F0 targets (default `F_LOW_HZ=130.8` / `F_HIGH_HZ=155.6`, or the calibration's `low_hz`/`high_hz` when `calibration_id` is supplied), then build SoulX-Singer score metadata (`services/soulx_singer/score.py` + `phonemes.py`: per-syllable `en_` phonemes, boundary-aware legato durations, nearest-MIDI `note_pitch`, and a 50 fps F0 contour with 40–80 ms S-curve glides over a flat steady-state core). Select a pitch-tiered clinician prompt (`SOULX_PROMPT_ID=auto` → closest to the calibrated midpoint) and deterministic seed, then call the GPU sidecar via `HttpSoulXRenderer` in a threadpool. Decode its 24 kHz WAV, anti-aliased-resample to 16 kHz, trim/pad to exactly N beats with a cosine micro-fade, normalize loudness, and run the shared verifier (`verify_rendered_phrase()`; `praat-parselmouth` is used for F0 verification/analysis only). Verification requires the steady-state core median within ±35¢ of target, ≥70% of core frames within ±50¢, and ≥20% voiced coverage per slot. If F0 verification fails (e.g. a stochastic octave-low SoulX syllable for a particular seed/prompt), synthesis retries up to two alternate deterministic seeds (offsets +4 and +8) and logs each failed attempt before rejecting with 500 `SYNTHESIS_FAILED`. Upload the 16 kHz mono 16-bit PCM WAV to the private `phrases` storage bucket, then insert the phrase row (syllables, onsets, F0, bpm, reference audio path, `synthesis_engine='soulx'`, `soulx_prompt_id`). An identical existing render (same text/bpm/calibration/targets/prompt/engine/`soulx_prompt_id`) is reused instead of re-synthesizing. Sidecar down/not loaded → 503 `SYNTHESIS_UNAVAILABLE`; bad audio/verification failure → 500 `SYNTHESIS_FAILED` with no ready phrase row.
- **Attempts** (Phases 3-5): submit a recording (multipart `recording` + JSON `metadata`: `phase_number`, `attempt_number`, `tap_timestamps_ms`, trim window). The recording is validated (decode, duration, trim) and normalized to 16 kHz mono 16-bit PCM. Scoring runs in the background: ffmpeg/librosa/scipy DSP - pronunciation (MFCC + DTW alignment over reference-active syllable windows), prosody (DTW warping-path deviation), pitch (per-syllable F0 via pyin vs. the reference contour; Phases 3/4 only). Phase gates (pronunciation/prosody >= 80 for Phases 3-5; pitch >= 60 for Phases 3/4; Phase 5 pitch exempt). Failed evaluations are stored as `evaluation_status='failed'` with an error code/message; scores are never invented.
- **Override** only changes `passed` + `overridden`; it never changes measured DSP scores.

## Tuning the generated sentence (intoned reference audio)

The "sentence generated" is the intoned reference WAV produced for each phrase (55 BPM by default; pass `bpm` on `POST /api/v1/phrases` or `synthesize(..., bpm=...)` for other tempos). It is synthesized when you call `POST /api/v1/phrases`: the backend builds SoulX-Singer score metadata and calls the GPU sidecar in a threadpool so the event loop is not blocked. Adjust the files, functions, variables, and constants below to change what that sentence sounds like, how it is timed, or which syllables get the high/low melody notes.

### 1. Which sentence gets generated — the phrase text
- Input: the `text` field in the `POST /api/v1/phrases` request body. It is normalized (whitespace collapsed) and must be non-empty in `backend/app/services/intoned_synthesis/intoned_synthesis.py::IntonedSynthesisService.synthesize`.

### 2. SoulX-Singer renderer — `backend/app/services/soulx_singer/` + `soulx_service/`
- `renderer.py` — `IntonedRenderer` protocol, `HttpSoulXRenderer` (stdlib HTTP client for `POST {SOULX_ENDPOINT}/v1/synthesize`), `FakeSoulXRenderer` (deterministic 24 kHz synthetic output for tests/previews), `get_intoned_renderer()`, `select_soulx_prompt()`, and `derive_deterministic_seed()`.
- `score.py::build_soulx_metadata(plan, pitch_targets, bpm, ...)` — pure builder for the one-segment SoulX metadata JSON (boundary-aware legato durations, nearest-MIDI `note_pitch`, `note_type`, and 50 fps `f0` contour with 40–80 ms S-curve glides).
- `phonemes.py` — CMU/g2p ARPAbet → per-syllable `en_` hyphen-joined phoneme units with stress digits and strict syllable-count validation.
- `SOULX_ENDPOINT` env var (default `http://127.0.0.1:8010`) — sidecar base URL; `get_intoned_renderer()` reads it plus `SOULX_TIMEOUT_S` (default `120`).
- `SOULX_PROMPT_ID` env var (`auto` or explicit prompt ID) — `auto` picks the pitch-tiered clinician prompt closest to the patient's calibrated midpoint (`clinician_low` ~90.8 Hz, `clinician_mid` ~130.2 Hz, `clinician_high` ~221.2 Hz).
- `SOULX_CONTROL` env var — `melody` (default, per-frame `f0` contour) or `score` (A/B only).
- `SOULX_CFG` env var — classifier-free guidance scale (default `2.5`).
- Sidecar service: `soulx_service/app.py` (see [soulx_service/README.md](soulx_service/README.md)) loads the model once at startup (FP16 on CUDA), serializes inference with a single-flight lock, and returns 24 kHz mono WAV. It runs in its own Python 3.10 GPU environment (`SOULX_HOME`, `SOULX_MODEL_PATH`, `SOULX_PROMPTS_DIR`, `SOULX_DEVICE`, `SOULX_FP16` live there). If the sidecar is down, unreachable, busy, or not loaded, `POST /api/v1/phrases` returns **503 `SYNTHESIS_UNAVAILABLE`** (there is no fallback renderer).
- Constant: `SOULX_SAMPLE_RATE_HZ = 24_000` — SoulX output rate; resampled to 16 kHz during intoned rendering.
- Environment file: `backend/.env` (see the "Environment variables" table for the full list).

### 3. Syllable split + lexical stress (which syllables are high vs low) — `backend/app/services/syllable_stress.py`
- `SyllableStressService.plan(text, bpm=BPM)` — tokenizes, syllabifies, assigns lexical stress, applies the function-word rule, and assigns per-syllable onsets (`syllable_onsets_ms(count, bpm)`; onset i = i × 60000/bpm ms, with the exact reported `T_BEAT_MS` at the default 55 BPM). The plan also records `bpm`.
- `f0_for_stress(stress)` — maps `"high"` → `F_HIGH_HZ` and `"low"` → `F_LOW_HZ` (or the calibrated pair).
- `FUNCTION_WORDS` frozenset — words forced to `"low"` regardless of CMU/g2p lexical stress (articles, pronouns, prepositions, etc.).
- `CONTRACTION_FUNCTION_WORDS` — contraction variants forced to low.
- `CMU_VOWELS`, `PRIMARY_STRESS`, `SECONDARY_STRESS`, `UNSTRESSED` — ARPAbet vowel/stress digit handling.
- `default_syllabification_backend()` — selects `cmudict` → `g2p_en` → deterministic heuristic fallback per word.

### 4. Pitch melody + beat timing (the intonation) — `backend/app/services/soulx_singer/score.py` + `backend/app/services/intoned_synthesis/intoned_synthesis.py` + `backend/app/core/constants.py`
- `BPM = 55` and `T_BEAT_MS = 1090.9` are the defaults — one syllable per beat; output duration is exactly N beats. Tempo is parameterized end-to-end: `beat_ms_for_bpm(bpm)` / `beat_seconds_for_bpm(bpm)` in `core/constants.py`, threaded through `plan()`, `synthesize(..., bpm=...)`, metadata building, and verification (per-request `bpm` on `POST /api/v1/phrases`, 25–200, and 25–70 on transient `POST /api/v1/phrases/preview`).
- `F_LOW_HZ = 130.8` (C3) and `F_HIGH_HZ = 155.6` (Eb3) — the two default melody notes; `f0_for_stress` picks one per syllable stress (or the calibrated pair).
- `IntonedSynthesisService.synthesize(text, phrase_id, pitch_targets=None, calibration_id=None, bpm=BPM)` — orchestrates plan → F0 targets → SoulX metadata build → renderer/sidecar call → 24 kHz → 16 kHz resample → exact-beat trim/pad with cosine micro-fade → loudness normalization → WAV encode → shared verification.
- Score builder: boundary-aware legato durations (`fill_ratio=1.0` mid-word with no `<SP>`, `0.92–0.95` at word/phrase boundaries plus `<SP>`), nearest-MIDI `note_pitch`, and a 50 fps `f0` contour with 40–80 ms S-curve glides while the middle 70–80% of each syllable stays flat at the target.
- `verify_rendered_phrase(..., bpm=BPM)` — enforces beat-grid onsets at the given tempo, exact N-beat duration, and pitch accuracy on the rendered output: steady-state core median within ±35¢, ≥70% of core frames within ±50¢, and ≥20% voiced coverage per slot. F0 measurement uses `praat-parselmouth` for verification/analysis only.
- Verification constants in `intoned_synthesis.py`: `PITCH_FLOOR_HZ=60.0`, `PITCH_CEILING_HZ=500.0`, `MIN_SYLLABLE_ACTIVE_SECONDS=0.03`, `PRAAT_MIN_ANALYSIS_SECONDS=0.12`, `_F0_TOLERANCE_CENTS=50.0`, `_F0_MEDIAN_TOLERANCE_CENTS=35.0`, `_MIN_CORE_F0_COVERAGE=0.70`, `_MIN_VOICED_COVERAGE=0.20`, `_RMS_REFERENCE=0.18`.
- Score/layout constants: `LEGATO_FILL_RATIO=0.92` in `core/constants.py`; `SOULX_SAMPLE_RATE_HZ=24000`, `SOULX_HOP_SIZE=480`, `FRAMES_PER_SECOND=50` in `services/soulx_singer/score.py`; `SOULX_PROMPT_ID` tiers `clinician_low=90.8`, `clinician_mid=130.2`, `clinician_high=221.2` in `services/soulx_singer/renderer.py`.

### 6. Vocal calibration (optional per-phrase melody targets)

By default, every phrase is rendered with the fixed two-note melody `F_LOW_HZ=130.8` / `F_HIGH_HZ=155.6`. A clinician can instead capture a patient's comfortable pitch and render phrases against that:

- `POST /api/v1/calibrations` (multipart `recording` + optional `metadata` JSON `{"vowel": "aah" | "uhh"}`) measures the sustained vowel's comfortable F0 and stores `low_hz`/`high_hz` targets.
- Pass `calibration_id` on `POST /api/v1/phrases` to render that phrase with the stored targets: the comfortable F0 becomes the low note, and the high note is `low_hz * 2^(3/12)` (+3 semitones, `MELODY_INTERVAL_SEMITONES`).
- When `calibration_id` is omitted, `F_LOW_HZ`/`F_HIGH_HZ` remain the defaults (backward compatible).
- Related constants in `backend/app/core/constants.py`: `MELODY_INTERVAL_SEMITONES=3.0`, `CALIBRATION_F0_MIN_HZ=65.0`, `CALIBRATION_F0_MAX_HZ=330.0`, `CALIBRATION_STORAGE_BUCKET="calibrations"`, `CALIBRATION_OBJECT_PATH_TEMPLATE="{calibration_id}/vowel.wav"`.
- The comfortable-pitch DSP lives in `backend/app/services/vocal_calibration/comfortable_pitch.py` (pyin median + stability/voiced checks; `MIN_VOICED_FRAMES=30` ≈300 ms, plus rejection of bimodal tracks with a strong +12 st octave cluster); the calibration repository and API are `backend/app/services/vocal_calibration/repository.py` and `backend/app/routers/calibrations.py`.
- The SoulX clinician prompt tier for a phrase is auto-selected from the phrase's targets (`select_soulx_prompt`: closest of `clinician_low` ~90.8 Hz / `clinician_mid` ~130.2 Hz / `clinician_high` ~221.2 Hz to the calibrated midpoint unless `SOULX_PROMPT_ID` pins one) and stored as `soulx_prompt_id` on the phrase row.

No new environment variables are required for calibration; it reuses `MIT_TEMP_DIR` and the existing Supabase storage/DB credentials.

### 5. Output audio format — `backend/app/core/constants.py`
- `AUDIO_SAMPLE_RATE_HZ = 16_000`, `AUDIO_CHANNELS = 1`, `AUDIO_SAMPLE_WIDTH_BITS = 16` — the rendered WAV contract (16 kHz mono 16-bit PCM).
- `REFERENCE_OBJECT_PATH_TEMPLATE = "{phrase_id}/ref_55bpm.wav"` — storage object path for the generated reference audio (kept for all tempos; the phrase row's `bpm` column records the actual tempo).
- `resample_to_sample_rate(...)` in `services/create_sentence/audio_utils.py` — anti-aliased 24 kHz → 16 kHz conversion of the SoulX sidecar output via `scipy.signal.resample_poly` (linear-interpolation fallback), preserving exact duration.
- `DEFAULT_QUESTION_PROMPT = "What would you like to say?"` — fallback `question_prompt` metadata when phrase creation omits it.

### What does NOT affect the generated sentence
- Phase scoring thresholds (`PHASE_3_4_THRESHOLDS`, `PHASE_5_THRESHOLDS` in `core/constants.py`) and the pronunciation/prosody/pitch calibration ceilings in `pronunciation.py`, `prosody.py`, `pitch.py` — these govern whether a user's attempt passes, not how the reference sentence is generated.
- Supabase/CORS/ffmpeg environment variables — these affect connectivity and audio processing plumbing, not the sentence melody or wording.

> **Caution:** the defaults `BPM=55`, `T_BEAT_MS=1090.9`, `F_LOW_HZ`, and `F_HIGH_HZ` are contract constants. Changing the defaults alters every stored phrase's timing/pitch metadata and breaks stored reference audio consistency; the unit tests assert the exact reported values, so tests must be updated alongside any change. Per-phrase tempos (`bpm` ≠ 55) and per-user calibrations are stored on the phrase row (`bpm`, `target_low_hz`/`target_high_hz`) and do not change these defaults.

## Error shape

All API errors use `{detail: {code, message}}` with a stable machine-readable `code` (e.g. `INVALID_PHRASE`, `PHRASE_NOT_READY`, `SYNTHESIS_UNAVAILABLE`, `SYNTHESIS_FAILED`). Synthesis error mapping: sidecar unavailable/unreachable/busy/not loaded → **503 `SYNTHESIS_UNAVAILABLE`**; bad sidecar output, phoneme/metadata failure, or verification failure → **500 `SYNTHESIS_FAILED`** (no phrase row is marked ready).
