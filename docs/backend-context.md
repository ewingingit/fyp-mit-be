---
name: mit-backend-context
description: Backend contract and architecture reference for planning/implementing the MIT therapy Expo Go SDK 58 frontend against MITApp-be. Use for API client design, data models, audio capture/upload/playback, session/attempt flows, and frontend codebase structure.
---

# MIT Backend Context (for Frontend Implementation Planning)

Verified against `MITApp-be` at commit `1a9bc49` (2026-12-27), including source, tests, README, and local venv. This is the source of truth when README/code disagree.

> **Frontend target:** Expo Go, SDK 58. The backend is a local FastAPI service (`http://<host>:8000`) with Supabase-backed patient/clinician accounts and a **local GPU sidecar** for phrase synthesis. Only FastAPI is called by the frontend; never call Supabase or the SoulX sidecar directly, and never ship `SUPABASE_SERVICE_ROLE_KEY`.

---

## 1. Non-negotiable facts (read first)

- Base path: all business endpoints are under `/api/v1`; only `GET /health` is unprefixed. Interactive OpenAPI docs at `/docs`, schema at `/openapi.json`. FastAPI app title `MIT Prototype API`, app version `2.0.0`.
- **Supabase authentication and Stage 2 patient access controls are implemented in the API.** Signup/login/refresh/logout/me are under `/api/v1/auth`. Patient data is tied to the verified profile UUID; attempts inherit ownership from sessions. Patients approve/reject/revoke clinician access requests, and clinicians can access only approved patients' data. `GET /api/v1/patients` lists only approved patients for clinicians. Legacy sessions/calibrations without `patient_id` remain inaccessible (404) until a separately reviewed, identity-verified backfill; ownership is never inferred from client IDs.
- **Mixed success response shapes** (important for the API client):
  - `GET /health` → envelope `{code, message, data}`.
  - `POST /api/v1/phrases`, `GET /api/v1/phrases` → **raw `Phrase` / `Phrase[]`** (no envelope).
  - `GET /api/v1/phrases/{id}/reference-audio` → **raw `audio/wav` bytes**.
  - Calibrations, sessions, attempts, override → envelope `{code, message, data}`.
- **Actual error shape (production app):** `{ "code": <http status int>, "message": "<SEMANTIC_CODE>: <human message>", "data": null }`. Example: `{"code":404,"message":"PHRASE_NOT_FOUND: No therapy phrase exists for the supplied phrase_id.","data":null}`. Validation errors use `message: "VALIDATION_ERROR: <loc>: <msg>; ..."`; unhandled errors use `INTERNAL_ERROR: Internal server error.`. The semantic error code is embedded at the start of `message` before the first `:` — there is no separate top-level `error_code`.
  - README's `{detail:{code,message}}` shape is stale/unit-test-only; `backend/app/main.py` wraps `HTTPException` into the envelope above, and tests against the real `app` assert that shape.
- **Phrases are synchronous**: `POST /api/v1/phrases` creates + renders + uploads + persists in one request. There are no synthesis job endpoints. Client timeout must be very generous (sidecar timeout default 120 s; consider ~150 s+ and an AbortController). Sidecar down/model loading/busy → `503 SYNTHESIS_UNAVAILABLE`; bad render/verification → `500 SYNTHESIS_FAILED`.
- **Only Phases 3–5 are backend-scored.** There are no attempt endpoints for Phases 1–2. Frontend owns the Phase 1–2 UX/progression locally; backend sessions start at `current_phase: 1` and only update it once Phase 3/4/5 attempts are passed.
- **Attempt scoring is asynchronous**: `POST /sessions/{id}/attempts` returns `201` with `evaluation_status: "pending"`. Poll `GET /attempts/{id}` until `completed` or `failed`. Then re-fetch the session for updated `current_phase`/scores/summary.
- **No list/history endpoints for sessions.** There is no `GET /sessions`, no update/delete phrase, no get-phrase-by-id, no list-attempts. Keep session/attempt/phrase IDs in client storage (AsyncStorage/SQLite/file). Calibrations can be listed with `GET /api/v1/calibrations`.
- Reference audio is **16 kHz mono 16-bit PCM WAV**, accessed only through `GET /phrases/{id}/reference-audio` (`reference_audio_path` is a private bucket path, not a URL). Response has no Range support — prefer downloading the WAV to a local file/blob for playback rather than relying on streaming/seeking.
- CORS defaults allow only `http://localhost:8081`, `http://127.0.0.1:8081`, `http://localhost:19006`, `http://127.0.0.1:19006`; methods `GET, POST, PATCH, DELETE, OPTIONS`; headers `Content-Type, Authorization`; credentials disabled. CORS matters for Expo Web; native Expo Go `fetch` is not CORS-restricted.
- For a physical device, the backend must listen on the LAN (`uvicorn app.main:app --host 0.0.0.0 --port 8000`); the README's default `--port 8000` command binds `127.0.0.1` and is unreachable from a phone. Use `http://<PC-LAN-IP>:8000` (Android emulator: `http://10.0.2.2:8000`; iOS simulator: `http://127.0.0.1:8000`).

---

## 2. Architecture & runtime topology

```
Expo Go app (SDK 58)
   │  JSON / multipart / WAV over HTTP
   ▼
FastAPI backend  (Python 3.12, CPU-only, port 8000)
   │  ├── Supabase (Postgres + private Storage) via service-role key
   │  └── SoulX-Singer GPU sidecar (Python 3.10, CUDA, 127.0.0.1:8010)
   ▼
Local DSP: ffmpeg + librosa + scipy + praat-parselmouth (attempt scoring, calibration, verification)
```

Single-process FastAPI app assumptions:
- CPU-heavy work uses Starlette `run_in_threadpool` (phrase synthesis call, upload validation, calibration DSP) or FastAPI `BackgroundTasks` (attempt evaluation).
- Process-local `threading.RLock` locks guard per-session/attempt progression and attempts. Multiple uvicorn workers would break those assumptions; run one process locally.
- `BackgroundTasks` runs in the same server process after the response. If the server restarts/crashes mid-evaluation, an attempt can remain `pending`/`processing` forever — frontend needs retry/override escape hatches.

Backend modules:
- `backend/app/main.py` — FastAPI app, CORS, global error handlers, `/health`, mounts consolidated router.
- `backend/app/core/config.py` — `pydantic-settings` config + `load_dotenv()`.
- `backend/app/core/constants.py` — contract constants (BPM/pitch/audio/storage/thresholds).
- `backend/app/models/dto.py` — API request DTOs + `ApiResponse`.
- `backend/app/db/schemas.py` — domain/persistence Pydantic models (`Phrase`, `TherapySession`, `AttemptResult`, `VocalCalibration`) + pure session aggregation.
- `backend/app/routers/routes.py` — includes `attempts.py`, `phrases.py`, `calibrations.py` (each router already has prefix `/api/v1`).
- `backend/app/services/…` — `intoned_synthesis`, `soulx_singer` (score/phonemes/renderer), `create_sentence` (syllable stress/audio utils), `vocal_calibration`, `attempt_service`, `audio_normalization`, `evaluation`, `pronunciation`, `prosody`, `f0_calibration` (pitch), `scoring`, `dtw_alignment`, `session_persistence`.
- `backend/app/supabase_client.py` — cached service-role Supabase client (server-side only).
- `soulx_service/` — separate GPU FastAPI sidecar; `GET /health` (`model_loaded`), `POST /v1/synthesize` → 24 kHz WAV; single-flight inference lock; no fallback renderer.
- `backend/tests/` — pytest suite using in-memory fake Supabase/storage and `FakeSoulXRenderer`; no live services needed.
- `postman/` — minimal request collection (base_url variable; mostly request skeletons).
- Referenced `supabase/migrations/*.sql` are not present in this checkout; schema below is derived from code/README.

---

## 3. Tech stack & versions

Backend `requirements.txt` is **unpinned**. Versions below are from the active local venv (Python **3.12.10**, Windows, installed 2026-12-27); treat as "currently working" rather than enforced semver:

| Package | Version | Role |
|---|---|---|
| Python | 3.12.10 | Backend runtime |
| fastapi | 0.168.3 | HTTP API |
| starlette | 1.11.2 | ASGI |
| uvicorn | 0.58.0 | ASGI server |
| pydantic | 2.14.4 | Models/validation |
| pydantic-settings | 2.16.4 | Env config |
| python-multipart | 0.0.37 | Multipart uploads |
| python-dotenv | 1.2.4 | `.env` loading |
| supabase | 2.34.3 | DB + Storage client (service role) |
| numpy | 2.5.5 | DSP |
| scipy | 1.18.1 | Resampling/DSP |
| librosa | 1.0.1 | pyin F0, MFCC/DTW |
| soundfile | 0.14.0 | WAV I/O |
| praat-parselmouth | 0.4.7 | F0 verification/analysis only |
| cmudict / g2p-en | 1.1.3 / 2.1.0 | Syllable/lexical stress/phonemes |
| pytest | 9.2.0 | Tests |
| httpx | 0.28.1 | Test client transport |

External binaries: `ffmpeg` + `ffprobe` on PATH (override `FFMPEG_BINARY`/`FFPROBE_BINARY`); optional `MIT_TEMP_DIR`.

SoulX sidecar (separate Python 3.10 + CUDA env; never merge into backend venv):
- Pinned: `torch==2.2.0`, `torchaudio==2.2.0`, `numpy<2.0.0`, `nemo_toolkit==2.6.1`, `praat-parselmouth==0.4.7`; plus `funasr`, `sageattention`, `pyworld`, `fastapi`, `uvicorn`, `cmudict`, `g2p-en`.
- Needs ~12 GB VRAM; model loads ~1–2 min at startup; returns 24 kHz mono PCM16 WAV.

Backend env (`backend/.env` or real env; defaults in parentheses):
- `SUPABASE_URL`, `SUPABASE_ANON_KEY` (required for Auth; backend only)
- `SUPABASE_SERVICE_ROLE_KEY` (required for live DB/storage and profile/admin operations; server-only)
- `APP_ENVIRONMENT` (`development`; set `production` in production)
- `MIT_DEMO_PASSWORD` (optional local-only disposable password for `seed_demo_accounts`; never commit)
- `SOULX_ENDPOINT` (`http://127.0.0.1:8010`)
- `SOULX_PROMPT_ID` (`auto`, or `clinician_low` / `clinician_mid` / `clinician_high`)
- `SOULX_CONTROL` (`melody` default; `score` A/B only)
- `SOULX_CFG` (`2.5`)
- `SOULX_TIMEOUT_S` (`120`)
- `MIT_TEMP_DIR`, `FFMPEG_BINARY`, `FFPROBE_BINARY`
- `CORS_ALLOWED_ORIGINS` (comma-separated; see defaults above)

Run locally (from `backend/`): `uvicorn app.main:app --reload --port 8000` (add `--host 0.0.0.0` for devices). Tests from repo root: `python -m pytest`.

---

## 4. API conventions

### 4.1 Success response envelopes

```ts
// Envelope used by health, calibrations, sessions, attempts, override
type ApiResponse<T> = {
  code: number;      // mirrors HTTP status (200/201)
  message: string;   // e.g. "Session created successfully."
  data: T;           // payload; null on errors
};
```

Raw (non-enveloped) successes:
- `POST /api/v1/phrases` (201) → `Phrase`
- `GET /api/v1/phrases` (200) → `Phrase[]`
- `GET /api/v1/phrases/{phrase_id}/reference-audio` (200) → `audio/wav` stream with `Content-Disposition: inline; filename="ref_55bpm.wav"`

### 4.2 Error envelope (actual app behavior)

```json
{ "code": 422, "message": "INVALID_PHRASE: Phrase text must be a non-empty string.", "data": null }
```

- `code` is the HTTP status integer, not the semantic code string.
- `message` begins with `"<SEMANTIC_CODE>: "` for domain errors; parse with `message.split(':', 1)`.
- FastAPI body/query validation failures: HTTP 422, `message` starts `"VALIDATION_ERROR: "` followed by `loc: msg; ...`.
- Unhandled exception: HTTP 500, `message: "INTERNAL_ERROR: Internal server error."`.
- Success bodies use HTTP 200/201/202; no `204` endpoints. Signup uses 202 to avoid email enumeration.

### 4.3 Common status codes

| HTTP | Meaning / common semantic codes |
|---|---|
| 400 | Not used by backend routes |
| 404 | `PHRASE_NOT_FOUND`, `REFERENCE_AUDIO_NOT_READY`, `CALIBRATION_NOT_FOUND`, `SESSION_NOT_FOUND`, `ATTEMPT_NOT_FOUND` |
| 409 | `DUPLICATE_ATTEMPT` (attempt_number reuse within same session+phase) |
| 422 | `VALIDATION_ERROR`, `INVALID_PHRASE`, `INVALID_METADATA`, `INVALID_AUDIO`, `INVALID_TRIM`, `EMPTY_AUDIO`, `AUDIO_TOO_SHORT`, `AUDIO_TOO_LONG`, `AUDIO_TOO_LARGE`, `UNSUPPORTED_RECORDING`, `UNSUPPORTED_PHASE`, `PHRASE_NOT_READY`, calibration failures (`CALIBRATION_NOT_VOICED`, `CALIBRATION_UNSTABLE`, `CALIBRATION_OUT_OF_RANGE`) |
| 500 | `SYNTHESIS_FAILED`, `STORAGE_UPLOAD_FAILED`, `STORAGE_AUDIO_UNAVAILABLE`, `DATABASE_INSERT_FAILED` |
| 503 | `SYNTHESIS_UNAVAILABLE`, `SUPABASE_UNAVAILABLE`, `FFMPEG_UNAVAILABLE` |

All timestamps are ISO-8601 UTC strings from Python `datetime.now(UTC).isoformat()` (e.g. `2026-12-27T10:15:00.123456+00:00`). All IDs are UUID strings generated server-side.

### 4.4 Authentication and patient access

- `POST /api/v1/auth/signup` accepts `{email,password,role}` (`role` is `patient | clinician`, password 12–128 characters). It returns `202` with a generic `{accepted:true}` result to avoid exposing whether an email exists. Confirm email if enabled, then login.
- `POST /api/v1/auth/login` accepts `{email,password}`. Success envelope data contains `authenticated`, `access_token`, `refresh_token`, `token_type`, `expires_in`, `expires_at`, and `profile` (`user_id`, Auth-authoritative `email`, `role`, timestamps).
- `POST /api/v1/auth/refresh` accepts `{refresh_token}` and returns the rotated credentials and profile.
- `POST /api/v1/auth/logout` requires `Authorization: Bearer <access_token>` and revokes the caller's refresh session when supported. Supabase access JWT remains valid until expiry; client must always delete both local tokens after logout.
- `GET /api/v1/auth/me` requires a verified bearer token. FastAPI verifies it through Supabase Auth user lookup, then resolves role from `user_profiles`; never trust client-supplied role/IDs. The returned profile includes optional `display_name`.
- `GET /api/v1/profile` requires a verified bearer token and returns the caller's own profile (same shape as `/auth/me`). `PATCH /api/v1/profile` requires `{"display_name": string | null}` and updates only that field; unknown fields (`role`, `email`, `user_id`) return `422 VALIDATION_ERROR`. Display names are whitespace-normalized, 1–80 printable characters; blank/`null` clears the name. Storage failure returns `503 PROFILE_UNAVAILABLE`.
- `GET /api/v1/patients` returns approved patient profile objects with `user_id`, `role`, optional `display_name`, and timestamps. `GET /api/v1/clinician-patient-requests` includes optional `clinician_display_name` and `patient_display_name` for display on access-management and profile screens.
- Persist tokens only in platform secure storage (e.g. Expo SecureStore where available); attach access token as `Authorization: Bearer`. On 401, attempt refresh once, replace both tokens, then retry the original request only when safe; otherwise return to login. Do not log tokens.
- Demo seed command: set local-only `MIT_DEMO_PASSWORD` (12–128 character disposable password), then run `python -m backend.app.scripts.seed_demo_accounts` from repository root. The command refuses `APP_ENVIRONMENT=production`.
- `GET /health`, shared phrase list/reference audio, and transient preview without a calibration ID remain public. Calibration-dependent preview requires the owning patient. Persistent patient-data reads/writes require an owner or approved clinician relationship. Clinician overrides additionally require an approved relationship.

---

## 5. Domain models (exact JSON field names)

### 5.1 `Phrase`

```json
{
  "id": "uuid",
  "text": "I want water",
  "question_prompt": "What would you like to say?",
  "bpm": 55,
  "syllables": [
    { "text": "I", "stress": "low", "onset_ms": 0.0 },
    { "text": "want", "stress": "high", "onset_ms": 1090.9 },
    { "text": "wa", "stress": "high", "onset_ms": 2181.8 },
    { "text": "ter", "stress": "low", "onset_ms": 3272.7 }
  ],
  "syllable_onsets_ms": [0.0, 1090.9, 2181.8, 3272.7],
  "reference_f0_hz": [130.8, 155.6, 155.6, 130.8],
  "reference_audio_path": "<phrase_id>/ref_55bpm.wav",
  "created_at": "2026-12-22T00:00:00+00:00",
  "syllable_count": 4,
  "calibration_id": null,
  "target_low_hz": null,
  "target_high_hz": null,
  "synthesis_engine": "soulx",
  "soulx_prompt_id": "clinician_mid"
}
```

- `stress`: `"low" | "high"`. `syllables.length === syllable_onsets_ms.length === reference_f0_hz.length === syllable_count`.
- Default beat: `60000 / bpm` ms (55 BPM → `1090.9` ms contract value). Onset `i = i * beat_ms`. Reference audio is exactly `N` beats long.
- Pitch defaults: low `130.8 Hz` (C3), high `155.6 Hz` (Eb3, +3 semitones). With calibration: `low_hz = measured comfortable F0`, `high_hz = low_hz * 2^(3/12)`.
- `reference_audio_path` is **private storage path only** (e.g. `"<phrase_id>/ref_55bpm.wav"`), never a playable URL.
- `synthesis_engine` is always `"soulx"`. `soulx_prompt_id` is one of `clinician_low|clinician_mid|clinician_high` (auto-selected by pitch tier unless env pins one).
- `bpm` is stored/returned as an integer (rounded); **send an integer** 30–200 in requests to avoid mismatch.

### 5.2 `VocalCalibration`

```json
{
  "id": "uuid",
  "vowel": "aah",
  "f0_hz": 110.4,
  "low_hz": 110.4,
  "high_hz": 131.3,
  "interval_semitones": 3.0,
  "voiced_ratio": 0.82,
  "stability_semitones": 0.31,
  "voiced_frame_count": 120,
  "recording_duration_ms": 2000.0,
  "recording_path": "<calibration_id>/vowel.wav",
  "extractor_version": "pyin-median-iqr-v1",
  "created_at": "..."
}
```

- `vowel`: `"aah" | "uhh"` (default `"aah"`).
- `recording_path` is private storage only; no endpoint streams calibration audio.

### 5.3 `TherapySession`

```json
{
  "id": "uuid",
  "phrase_id": "uuid",
  "current_phase": 1,
  "status": "in_progress",
  "final_pronunciation_score": null,
  "final_prosody_score": null,
  "final_pitch_score": null,
  "next_steps_comment": null,
  "started_at": "...",
  "completed_at": null,
  "phase_results": []
}
```

- `current_phase`: `1..5`; `status`: `"in_progress" | "completed"`.
- `phase_results`: `AttemptResult[] | null`; `[]` on create, populated on `GET /sessions/{id}`. Returned in DB order (no explicit ORDER BY) — **sort client-side** by `phase_number`, then `attempt_number`/`created_at`.
- Scores are `0..100` floats or `null` (never invented; failed/pending attempts have `null` scores).

### 5.4 `AttemptResult`

```json
{
  "id": "uuid",
  "session_id": "uuid",
  "phase_number": 3,
  "attempt_number": 1,
  "recording_path": "<session_id>/phase_3_attempt_1.wav",
  "evaluation_status": "pending",
  "pronunciation_score": null,
  "prosody_score": null,
  "pitch_score": null,
  "passed": false,
  "overridden": false,
  "error_code": null,
  "error_message": null,
  "created_at": "..."
}
```

- `evaluation_status`: `"pending" | "processing" | "completed" | "failed"`.
- `phase_number`: `3 | 4 | 5`. `pitch_score` is **always `null` for Phase 5** (not measured/exempt) and for non-3/4 phases.
- Failure: `evaluation_status: "failed"`, null scores, `passed: false` (unless overridden), machine `error_code` + safe `error_message` (e.g. `NO_SPEECH`, `AUDIO_TOO_SHORT`, `NO_VOICED_F0`, `DSP_FAILED`).
- Override sets only `passed: true`, `overridden: true`; leaves scores/status/errors untouched.
- `tap_timestamps_ms`, `active_start_ms`, `active_end_ms`, recording filename/content-type are stored in DB but **not returned** in `AttemptResult`.

### 5.5 `UserProfile`

```json
{
  "user_id": "uuid",
  "email": "patient@example.test",
  "role": "patient",
  "display_name": "Maya Chen",
  "created_at": "2026-12-29T00:00:00+00:00",
  "updated_at": "2026-12-30T00:00:00+00:00"
}
```

- Returned by `GET /api/v1/profile`, `GET /api/v1/auth/me`, and as the `profile` field of login/refresh.
- `email` is authoritative from Supabase Auth; `role` is server-resolved from `user_profiles`; `display_name` is optional and editable only through `PATCH /api/v1/profile`.

---

## 6. Endpoint reference

Flow of IDs: `POST /calibrations` → `data.id` as `calibration_id` on `POST /phrases` (optional); `GET /calibrations` lists the caller's calibrations newest first (optional `?patient_id=` for approved clinicians) → `POST /phrases` → `id` as `phrase_id` on `POST /sessions` → `data.id` as `session_id` on `POST /sessions/{session_id}/attempts` → `data.id` as `attempt_id` on `GET /attempts/{attempt_id}` / `POST /attempts/{attempt_id}/override`.

### `GET /health`

No params. Returns envelope:

```json
{ "code": 200, "message": "Service is healthy.", "data": { "status": "ok" } }
```

### `GET /api/v1/profile` (200)

Requires `Authorization: Bearer <access_token>`. No params. Returns envelope `message: "Profile retrieved successfully."`, `data: UserProfile`.

### `PATCH /api/v1/profile` (200)

Requires `Authorization: Bearer <access_token>`. JSON body requires `display_name` (`string | null`); no other fields accepted. Whitespace is trimmed/collapsed, blanks normalize to `null`, max 80 printable characters. Success envelope `message: "Profile updated successfully."`, `data: UserProfile`. Errors: `422 VALIDATION_ERROR`, `503 PROFILE_UNAVAILABLE`.

### `POST /api/v1/phrases` — create + synthesize + cache (201)

Body `application/json` (`PhraseCreate`; only `text` required):

| Field | Type | Required | Rules |
|---|---|---|---|
| `text` | string | yes | Trim/collapse whitespace; non-empty; no NUL; ≤200 chars; syllabifies to 1–32 syllables |
| `question_prompt` | string \| null | no | Omit/null/blank → `"What would you like to say?"`; whitespace collapsed; ≤500 chars |
| `calibration_id` | string (UUID) \| null | no | Must reference existing calibration; malformed/unknown → `404 CALIBRATION_NOT_FOUND`; applies calibrated low/high F0 + prompt tier |
| `bpm` | number \| null | no | 30–200 inclusive; default 55; **send integer** |

Minimal request:

```json
{ "text": "I want water" }
```

Calibrated request:

```json
{
  "text": "I want water",
  "question_prompt": "You are thirsty. What do you say?",
  "calibration_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
  "bpm": 55
}
```

Success 201: **raw `Phrase`** (not enveloped). Cache: an existing phrase is reused (still HTTP 201) only when text, normalized question_prompt, bpm, calibration_id, low/high targets, `synthesis_engine="soulx"`, and `soulx_prompt_id` all match. Cache lookup is by text (`limit 1`) — if the first matching text row differs in bpm/calibration/prompt, a new row is created.

Errors: `422 INVALID_PHRASE`, `422 VALIDATION_ERROR`, `404 CALIBRATION_NOT_FOUND`, `503 SUPABASE_UNAVAILABLE`, `503 SYNTHESIS_UNAVAILABLE` (sidecar down/unreachable/not loaded/busy; there is no fallback), `500 SYNTHESIS_FAILED` (render/verification failure; no phrase row kept), `500 STORAGE_UPLOAD_FAILED`, `500 DATABASE_INSERT_FAILED`.

Behavior: syllabify + lexical stress → SoulX metadata → call sidecar in threadpool (can block on single-flight GPU inference; timeout 120 s) → resample 24 kHz → 16 kHz, exact N beats, loudness normalize → verify F0/timing/coverage → upload WAV to private `phrases` bucket → insert phrase row. Partial failures clean up object/row.

### `GET /api/v1/phrases` — list phrases (200)

No params. Returns **raw `Phrase[]`** ordered by `created_at` ascending. No pagination/filtering/search. Note: DB failures here are not specially mapped (may surface as `500 INTERNAL_ERROR`).

### `GET /api/v1/phrases/{phrase_id}/reference-audio` (200)

Path param `phrase_id` = phrase `id`. Returns **raw WAV bytes**, `Content-Type: audio/wav`, `Content-Disposition: inline; filename="ref_55bpm.wav"`. No query/body; no Range/Accept-Ranges support. Errors: `404 PHRASE_NOT_FOUND`, `404 REFERENCE_AUDIO_NOT_READY` (missing path), `500 STORAGE_AUDIO_UNAVAILABLE` (download/empty).

### `POST /api/v1/calibrations` — measure comfortable F0 (201, multipart/form-data)

| Form field | Type | Required | Rules |
|---|---|---|---|
| `recording` | file | yes | Sustained vowel; suffix `.wav`/`.m4a`/`.aac`/`.webm` (or recognized audio content-type when filename has no suffix); ≤32 MB; decoded duration 1–15 s |
| `metadata` | string (JSON) | no | Optional JSON string; `{"vowel":"aah"\|"uhh"}`; default `"aah"` |

Example `FormData`: `recording` = file, `metadata` = `'{"vowel":"aah"}'`.

Success 201 envelope: `message: "Calibration created successfully."`, `data: VocalCalibration`. Errors: `422 INVALID_METADATA` (missing/extra? invalid vowel/non-object/non-JSON), `422 EMPTY_AUDIO`, `422 UNSUPPORTED_RECORDING`, `422 AUDIO_TOO_SHORT` (<1 s), `422 AUDIO_TOO_LONG` (>15 s), `422 AUDIO_TOO_LARGE`, `422 CALIBRATION_NOT_VOICED` (<30 voiced pyin frames / silence), `422 CALIBRATION_UNSTABLE` (IQR >1 st or octave-cluster bimodal), `422 CALIBRATION_OUT_OF_RANGE` (median outside 65–330 Hz), `503 FFMPEG_UNAVAILABLE`, `500 STORAGE_UPLOAD_FAILED`, `500 DATABASE_INSERT_FAILED`.

Behavior: ffmpeg normalize to 16 kHz mono WAV → trim edges → librosa.pyin median → derive `high = low * 2^(3/12)` → upload WAV to private `calibrations` bucket → insert `vocal_calibrations` row linked to the authenticated patient's `patient_id`. Can take several seconds (ffmpeg + pyin); give a generous upload timeout. Store `data.id` in app state/storage or discover it via `GET /calibrations`.

### `GET /api/v1/calibrations` — list calibrations (200)

No body. Optional query param `patient_id` (UUID) scopes a clinician to an approved patient. Returns envelope `message: "Calibrations retrieved successfully."`, `data: VocalCalibration[]` ordered newest first (empty when uncalibrated). Patients see only their own; clinicians see approved patients' rows or the requested approved patient. Malformed/unapproved `patient_id` → `404 RESOURCE_NOT_FOUND`; repo failure → `503 SUPABASE_UNAVAILABLE`.

### `GET /api/v1/calibrations/{calibration_id}` (200)

Path param = `data.id` from POST. Success envelope `message: "Calibration retrieved successfully."`, `data: VocalCalibration`. Malformed or unknown UUID → `404 CALIBRATION_NOT_FOUND`; repo failure → `503 SUPABASE_UNAVAILABLE`.

### `POST /api/v1/sessions` — start therapy session (201)

JSON body:

```json
{ "phrase_id": "22222222-2222-4222-8222-222222222222" }
```

Success 201 envelope `message: "Session created successfully."`, `data: TherapySession` with `current_phase: 1`, `status: "in_progress"`, null final scores, `phase_results: []`. Errors: `422 INVALID_METADATA` (empty phrase_id), `404 PHRASE_NOT_FOUND`, `422 PHRASE_NOT_READY` (reference path/metadata counts/onsets/F0 invalid or audio object missing in storage), `503 SUPABASE_UNAVAILABLE`.

### `GET /api/v1/sessions/{session_id}` (200)

Success envelope `message: "Session retrieved successfully."`, `data: TherapySession` with `phase_results: AttemptResult[]`. Errors: `404 SESSION_NOT_FOUND`, `503 SUPABASE_UNAVAILABLE`.

### `POST /api/v1/sessions/{session_id}/attempts` — submit scored recording (201, multipart/form-data)

Required form fields:
- `recording` — file (same formats as calibration; total decoded duration 200 ms–120 s; ≤32 MB; non-empty; actually decodable).
- `metadata` — **JSON-encoded string** (`AttemptMetadata`):

| JSON field | Type | Required | Rules |
|---|---|---|---|
| `phase_number` | int | yes | `3`, `4`, or `5` only |
| `attempt_number` | int | yes | >0, per-phase counter; must be unique per session+phase (else 409) |
| `tap_timestamps_ms` | number[] | yes | Finite, non-decreasing (monotonic); empty list allowed; use `phrase.syllable_onsets_ms` as beat reference |
| `active_start_ms` | number | yes | Finite, ≥0; window start in uploaded recording |
| `active_end_ms` | number | yes | Finite, ≥`active_start_ms`; clipped to measured duration; ≥250 ms active window |
| `recording_filename` | string \| null | no | Falls back to uploaded filename |
| `recording_content_type` | string \| null | no | Falls back to uploaded content type |

Example metadata:

```json
{
  "phase_number": 3,
  "attempt_number": 1,
  "tap_timestamps_ms": [0, 1090.9, 2181.8, 3272.7],
  "active_start_ms": 0,
  "active_end_ms": 10000
}
```

Success 201 envelope `message: "Attempt submitted; evaluation is pending."`, `data: AttemptResult` with `evaluation_status: "pending"`. Evaluation runs after the response in a background worker (sets `processing` → `completed`/`failed`, uploads normalized trimmed 16 kHz WAV to private `recordings` bucket at `{session_id}/phase_{phase_number}_attempt_{n}.wav`, then refreshes session summary).

Errors: `404 SESSION_NOT_FOUND`, `409 DUPLICATE_ATTEMPT`, `422 INVALID_METADATA`, `422 UNSUPPORTED_PHASE`, `422 EMPTY_AUDIO`/`AUDIO_TOO_LARGE`/`AUDIO_TOO_SHORT`/`AUDIO_TOO_LONG`/`UNSUPPORTED_RECORDING`/`INVALID_AUDIO`/`INVALID_TRIM`, `503 SUPABASE_UNAVAILABLE`. During upload validation, missing ffmpeg surfaces as `422 FFMPEG_UNAVAILABLE`; treat any non-2xx as a displayable/retryable error.

### `GET /api/v1/attempts/{attempt_id}` (200)

Success envelope `message: "Attempt retrieved successfully."`, `data: AttemptResult`. Poll until `evaluation_status` is `completed` or `failed`. Errors: `404 ATTEMPT_NOT_FOUND`, `503 SUPABASE_UNAVAILABLE`.

### `POST /api/v1/attempts/{attempt_id}/override` (200)

**No request body or fields** (send no JSON body). Sets `passed: true`, `overridden: true`; refreshes session summary/progression; measured scores/`evaluation_status`/errors unchanged. Success envelope `message: "Attempt overridden successfully."`, `data: AttemptResult` (latest state). Errors: `404 ATTEMPT_NOT_FOUND`, `503 SUPABASE_UNAVAILABLE`. Intended as "Skip/Override" for failed or stuck evaluations; allowed regardless of current evaluation status.

---

## 7. End-to-end flows

### Calibration → phrase → session → attempt

```
1. [optional] POST /api/v1/calibrations (multipart recording + metadata string)
      → data.id = calibrationId, data.low_hz/high_hz etc.
2. POST /api/v1/phrases { text, question_prompt?, calibration_id?, bpm? }
      → raw Phrase { id, syllables, syllable_onsets_ms, reference_f0_hz, ... }
      (show long-running synthetic loading state; handle 503 SYNTHESIS_UNAVAILABLE with retry)
3. GET /api/v1/phrases/{phrase.id}/reference-audio
      → 16 kHz mono PCM16 WAV (download for playback)
4. POST /api/v1/sessions { phrase_id: phrase.id }
      → data.id = sessionId, current_phase = 1
5. Phases 1–2 are frontend-only (modeling/repetition UI); no backend attempts.
6. For phase 3/4/5 attempt:
      a. record audio; determine active_start_ms/active_end_ms (window of scored response)
      b. capture tap timestamps (use phrase.syllable_onsets_ms reference; monotonic ms)
      c. POST /api/v1/sessions/{sessionId}/attempts (multipart recording + metadata string)
         → 201 data.id = attemptId, evaluation_status "pending"
      d. poll GET /api/v1/attempts/{attemptId} (e.g. 0.75–1.5 s interval) until completed/failed
      e. on completed: show scores/passed; on failed: show error_code/message; offer retry with next attempt_number
         or POST /api/v1/attempts/{attemptId}/override (Skip/Override)
      f. GET /api/v1/sessions/{sessionId} → updated current_phase, status, final scores, phase_results
7. When session.status === "completed": show final_pronunciation_score/final_prosody_score/
   final_pitch_score and next_steps_comment.
```

### Session progression (backend)
- New session: `current_phase: 1`. Backend does not score or store Phase 1/2 attempts.
- Any passed/overridden (or threshold-meeting) Phase 3 attempt → `current_phase >= 4`.
- Phase 3 + Phase 4 passed → `current_phase >= 5`.
- Session `status: "completed"` only when Phases 3, 4, **and** 5 all have a passed/overridden attempt; then `completed_at` set and `next_steps_comment` generated deterministically from aggregated final scores.
- Progression never regresses; retries append attempts and never delete history.
- Phase 1→2→3 UX progression is frontend-managed; treat backend `current_phase` as "highest scored phase unlocked" (values jump 1 → 4 → 5 from scoring, with 4/5 gated).

### Session summary aggregation
- Per phase (3,4,5 for pronunciation/prosody; 3,4 only for pitch): pick the **latest passed** attempt if any, else the **latest attempted** attempt (ordered `created_at`, `attempt_number`, `id`).
- `final_pronunciation_score` = mean of available pronunciation scores of the chosen Phase 3/4/5 attempts; `final_prosody_score` likewise.
- `final_pitch_score` = mean of available pitch scores of chosen Phase 3/4 attempts only (Phase 5 pitch excluded).
- `null` scores are omitted from means; if no values available, final score is `null` (never 0 invented).
- `next_steps_comment` tiers: all three ≥85 → mastery message; pitch <70 → melody practice message; prosody <80 or pronunciation <80 → practice message; missing final scores → incomplete message; else deterministic fallback message.

---

## 8. Scoring semantics for Phases 3–5

- Backend DSP pipeline: normalize/trim uploaded recording to 16 kHz mono PCM16 → load phrase reference WAV (never regenerated) → pronunciation via MFCC + gap-compensated DTW over reference-active syllable windows → prosody from DTW warping-path deviation → pitch (Phases 3/4 only) via pyin per-syllable F0 vs reference contour. Scores clamped 0–100 floats.
- Passing thresholds (`passed`):
  - Phase 3/4: `pronunciation_score >= 80` AND `prosody_score >= 80` AND `pitch_score >= 60`.
  - Phase 5: `pronunciation_score >= 80` AND `prosody_score >= 80`; pitch exempt (`pitch_score` null).
- Failed evaluations never become score 0 or passed true. Failed/empty/silence/no-speech recordings are rejected (upload error 422 or async failure `NO_SPEECH` etc.).
- Override never fabricates scores; an overridden failed attempt can still advance/complete session while final scores remain `null` or unchanged.
- `passed` on attempt = evaluation gate result OR `overridden`.

---

## 9. Audio & upload constraints (critical for Expo Go SDK 58)

- Accepted upload containers/extensions: `.wav`, `.m4a`, `.aac`, `.webm`. **Suffix is checked first when filename has one** — an unsupported extension (e.g. `.caf`, `.mp3`, `.ogg`, `.3gp`) rejects with `422 UNSUPPORTED_RECORDING` before content-type fallback. Ensure recorder output is m4a/AAC, webm/Opus (web), or wav, and upload a matching filename + MIME type.
- Accepted MIME hints (when no extension): `audio/m4a`, `audio/mp4`, `audio/aac`, `audio/aacp`, `audio/x-m4a`, `audio/webm`, `video/webm`, `audio/webm;codecs=opus`, `audio/wav`, `audio/wave`, `audio/x-wav`, `audio/vnd.wave`, `audio/pcm`.
- Limits: upload ≤32 MB; attempt total decoded duration 200 ms–120 s; active scored window ≥250 ms (strictly `active_end_ms >= active_start_ms`, non-decreasing finite `tap_timestamps_ms`); calibration duration 1–15 s; calibration F0 65–330 Hz, ≥30 voiced frames (~300 ms), stability IQR ≤1 semitone, no strong octave cluster.
- Server normalizes everything to 16 kHz mono 16-bit PCM WAV; original uploads are temp-processed and removed. Reference audio served is 16 kHz mono 16-bit PCM WAV, exactly N beats (N = syllable count; duration = `N * 60 / bpm` seconds; default 55 BPM → 1.0909 s per syllable).
- Multipart uploads from React Native: append `recording` as `{ uri, name, type }` (or web `Blob`/`File`) and `metadata` as a JSON **string**; do **not** manually set `Content-Type` so fetch adds the multipart boundary.
- Playback: remote reference endpoint returns audio/wav with no Range support; safest is `fetch` the URL → `arrayBuffer`/blob or download to a local file (expo-file-system) and play from local URI with `expo-audio`. Confirm the exact `expo-audio` / file-system APIs against your installed SDK 58 packages; this backend repo does not pin frontend dependencies.
- Recording in Expo Go: use a library available in Expo Go (SDK 58's `expo-audio` recording API is the expected path; verify package availability/version). Configure AAC/m4a or WAV output; handle microphone permission prompts (`expo-audio` permissions API) and user denial; avoid formats the backend rejects.
- Calibration recording guidance: sustain a steady "aah" (or "uhh") ~1.5–5 s; silence/too-short/unstable/out-of-range returns 422 with specific `CALIBRATION_*` code — show friendly retry UI.

---

## 10. Frontend implementation implications & recommended structure

### Base URL & environment
- Read base URL from Expo public env: `process.env.EXPO_PUBLIC_API_URL` (e.g. `http://192.168.1.50:8000`) with a dev fallback per platform. Never put Supabase service-role key or any backend secret in `EXPO_PUBLIC_*`; frontend needs **no Supabase credentials** at all.
- For Expo Web dev server origin `http://localhost:8081` is already CORS-allowed; if using another port/host add its origin to backend `CORS_ALLOWED_ORIGINS` and restart backend.
- Platform base URLs: iOS simulator/web `http://127.0.0.1:8000`; Android emulator `http://10.0.2.2:8000`; physical device `http://<LAN-IP>:8000` with backend bound to `0.0.0.0`. HTTP (not HTTPS) is expected locally; if a platform blocks cleartext, use a tunnel/HTTPS dev proxy rather than changing app native config (Expo Go cannot include custom native modules).

### HTTP client design
- One fetch wrapper in `src/api/client.ts`:
  - builds `${BASE_URL}${path}`, parses JSON errors into a typed `ApiError { status, code?, message, semanticCode? }`;
  - handles the three response modes explicitly: `requestJsonEnvelope<T>()`, `requestRaw<T>()` (phrases), `requestBlob()/download()` (reference audio);
  - parses error envelope (`body.code`, `body.message`) and extracts semantic code from `message` prefix (`/^([A-Z0-9_]+):\s?(.*)$/s`);
  - supports `AbortController` timeouts per endpoint: phrase create ~150 s+; calibration ~60 s; attempt upload ~60 s; small GETs ~10–15 s. Do not retry `POST /phrases` blindly without dedupe awareness (each call may trigger GPU work; identical params cache-hit after success).
  - handles multipart by passing `FormData` with no `Content-Type` header.
- Polling helper for attempts: `useAttemptPolling(attemptId)` with initial delay ~500–800 ms, interval ~1 s, backoff to ~2 s, max ~60–90 s; terminal states `completed|failed`; on terminal re-fetch session. Persist in-progress attempt ID so reload resumes polling.
- Local persistence: AsyncStorage/SQLite for `calibrationId`, saved phrase IDs (also `GET /phrases` returns catalogue), `sessionId`, latest attempt IDs per session. No server session history listing exists; `GET /calibrations` lists the caller's calibrations newest first.

### Suggested TypeScript contracts (mirror backend exactly)

```ts
export type ApiEnvelope<T> = { code: number; message: string; data: T };
export type EvaluationStatus = 'pending' | 'processing' | 'completed' | 'failed';
export type SessionStatus = 'in_progress' | 'completed';
export type SyllableStress = 'low' | 'high';

export type Syllable = { text: string; stress: SyllableStress; onset_ms: number };

export type Phrase = {
  id: string; text: string; question_prompt: string; bpm: number;
  syllables: Syllable[]; syllable_onsets_ms: number[]; reference_f0_hz: number[];
  reference_audio_path: string | null; created_at: string;
  syllable_count?: number | null; calibration_id?: string | null;
  target_low_hz?: number | null; target_high_hz?: number | null;
  synthesis_engine?: string | null; soulx_prompt_id?: string | null;
};

export type PhraseCreate = {
  text: string; question_prompt?: string | null;
  calibration_id?: string | null; bpm?: number | null;
};

export type VocalCalibration = {
  id: string; vowel: 'aah' | 'uhh'; f0_hz: number; low_hz: number; high_hz: number;
  interval_semitones: number; voiced_ratio?: number | null;
  stability_semitones?: number | null; voiced_frame_count?: number | null;
  recording_duration_ms?: number | null; recording_path?: string | null;
  extractor_version?: string | null; created_at: string;
};

export type AttemptResult = {
  id: string; session_id: string; phase_number: number; attempt_number: number;
  recording_path: string | null; evaluation_status: EvaluationStatus;
  pronunciation_score: number | null; prosody_score: number | null;
  pitch_score: number | null; passed: boolean; overridden: boolean;
  error_code: string | null; error_message: string | null; created_at: string;
};

export type TherapySession = {
  id: string; phrase_id: string; current_phase: 1 | 2 | 3 | 4 | 5;
  status: SessionStatus; final_pronunciation_score: number | null;
  final_prosody_score: number | null; final_pitch_score: number | null;
  next_steps_comment: string | null; started_at: string;
  completed_at: string | null; phase_results: AttemptResult[] | null;
};

export type AttemptMetadata = {
  phase_number: 3 | 4 | 5; attempt_number: number;
  tap_timestamps_ms: number[]; active_start_ms: number; active_end_ms: number;
  recording_filename?: string | null; recording_content_type?: string | null;
};
```

### Recommended frontend codebase layout (expo-router + TypeScript)

```text
app/                               # routes/screens only
  (therapy)/calibration.tsx        # record vowel, show F0/targets
  (therapy)/phrases/index.tsx      # GET /phrases catalogue
  (therapy)/phrases/new.tsx        # POST /phrases + long-running synthesis state
  (therapy)/session/[sessionId].tsx# phases 1-5 UI, audio player, attempts, polling, override
  (therapy)/session/[sessionId]/result.tsx
src/
  api/
    client.ts                      # base URL, fetch wrapper, error parsing, timeouts
    types.ts                       # contracts above
    endpoints/profile.ts           # GET/PATCH /profile
    endpoints/phrases.ts           # create, list, fetchReferenceAudioBlob/uri
    endpoints/calibrations.ts      # createCalibration, getCalibration
    endpoints/sessions.ts          # createSession, getSession
    endpoints/attempts.ts          # submitAttempt, getAttempt, overrideAttempt
  audio/
    recorder.ts                    # expo-audio permissions + recording (m4a/wav)
    playback.ts                    # download reference WAV + local playback
    uploadFiles.ts                 # multipart file object naming/content-type mapping
  features/
    calibration/                   # capture + result UI + validation copy
    phrases/                       # create/list/reference player
    therapy/                       # phase config; phases 1-2 local; phases 3-5 attempts
    attempts/                      # polling hook, score display, retry, override
  storage/
    localStore.ts                  # persisted IDs (calibration/phrase/session/attempt)
  utils/
    errors.ts                      # ApiError → user-facing message mapping
    time.ts                        # beat/onset/duration helpers
  components/                      # shared UI, score meter, waveform/timer
```

Phase feature rules:
- Phase 1–2 screens do not call attempt endpoints; implement local progression/checklists and only start creating backend session when moving to scored phases (or create session upfront and keep local phase state).
- For Phases 3–5 collect required metadata: `phase_number`, next per-phase `attempt_number` (track max + 1 from `session.phase_results` for that phase), `tap_timestamps_ms` (monotonic), `active_start_ms`/`active_end_ms` inside uploaded recording (≥250 ms).
- Use `phrase.syllable_onsets_ms` for beat/tap reference; playback/download reference audio first so timing and recording are local/low-latency.
- Display attempt state machine: uploading → pending → processing → completed (scores + pass/fail badge) or failed (error code/message + retry / Skip-Override action). Override endpoint takes no body.
- Handle phrase creation errors: `503 SYNTHESIS_UNAVAILABLE` → friendly "voice renderer unavailable/loading, retry" UI (sidecar model load ~1–2 min); `500 SYNTHESIS_FAILED` → retry/edit phrase; `404 CALIBRATION_NOT_FOUND` if stale saved calibration → clear/recalibrate.
- After attempt terminal state or override, always re-fetch `GET /sessions/{id}` before advancing UI; rely on returned `current_phase`/`status`, not optimistic local progression for scored phases. If `status === "completed"`, show final scores and `next_steps_comment`.
- Sort `phase_results` locally (phase_number asc, attempt_number asc/created_at asc); don't assume returned order.
- Guard against duplicate submission (disable submit while upload/poll in flight) and reuse `attempt_number` only after a `409 DUPLICATE_ATTEMPT` (or precompute next number from session results); dedupe polling timers on unmount.

---

## 11. Known gotchas / discrepancies to code against

1. **README stale points:** `/health` example returns envelope, not `{"status":"ok"}`; error shape is envelope `{code,message,data}` via `main.py`, not `{detail:{code,message}}`; `DEFAULT_QUESTION_PROMPT` is `"What would you like to say?"` (some sidecar docs example says `"You should say:"`); phrase create success is raw `Phrase` (no envelope).
2. `Phrase.bpm` is stored as rounded int, while synthesis/onsets may use the float sent; send integer BPM only.
3. CORS credentials disabled; don't send cookies/credentials mode expecting them. Auth header allowed but unused.
4. `GET /phrases` lists all rows ascending; duplicate texts can exist across calibrations/BPM/prompts. Cache reuse requires exact match of all keys incl. `soulx_prompt_id`.
5. `reference_audio_path` and calibration `recording_path` are bucket-relative private paths; never construct public Supabase URLs or expose service-role creds.
6. Attempt `phase_results` lacks stored tap/trim/filename fields in API responses; if frontend needs them for retry/display keep locally.
7. Async evaluation uses in-process `BackgroundTasks`; no push/websocket/SSE. Poll only. Stuck pending/processing after server restart can't self-heal; allow override or resubmit as a new attempt number.
8. Reference audio endpoint does not support HTTP Range; download fully or use local file for audio player.
9. Phrase synthesis and calibration are CPU/GPU-heavy synchronous requests; design loading states and long timeouts; sidecar single-flight means concurrent phrase creations may block or receive 503.
10. Stage 2 migration `20261229010000_patient_ownership_and_relationships.sql` adds nullable ownership for backward-compatible schema rollout. Existing sessions and vocal calibrations are not automatically assigned and remain inaccessible (`404`) until an identity-verified backfill is performed. Calibrated/patient-owned phrases are filtered by ownership; only uncalibrated ownerless shared phrases remain public.
11. Backend test command and unit-test router error shape (`detail`) differ from production main app envelope; code against `main.py` handler/real `app` tests.
12. Auth and Stage 2 migrations are SQL-only in `backend/app/db/supabase/migrations/`; they are not auto-applied. Validate them against disposable local Supabase before deployment. No live Supabase project has been modified by this implementation.

---

## 12. Backend change-sensitivity notes (for future frontend compatibility)

- Contract constants (default 55 BPM / `T_BEAT_MS=1090.9`, F low/high defaults, phase thresholds, audio format 16 kHz mono PCM16, storage path templates, error codes) are asserted by backend tests; changes there are breaking contract changes. Frontend should derive beat/timing from response fields (`bpm`, `syllable_onsets_ms`, `reference_f0_hz`) rather than hardcoding 55 BPM or 130.8/155.6 Hz, while allowing default display fallbacks.
- API path is `/api/v1` while FastAPI app version is `2.0.0`; no content-negotiation/version header.
- Sidecar is a local runtime dependency only; frontend only needs to handle `503 SYNTHESIS_UNAVAILABLE` and `500 SYNTHESIS_FAILED` from phrase creation.
