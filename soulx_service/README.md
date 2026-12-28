# SoulX-Singer GPU Sidecar

Localhost FastAPI appliance that wraps upstream
[SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer) zero-shot SVS for the
MIT intoned-sentence pipeline. SoulX-Singer is the **sole renderer** for intoned
phrases: when this sidecar is unavailable or its model is not loaded, phrase
synthesis fails with `503 SYNTHESIS_UNAVAILABLE` (there is no fallback renderer).
This is a **separate GPU service**: run it in the upstream SoulX **Python 3.10**
WSL2/Docker environment, never the backend venv (Python 3.12, CPU-only). The
Windows FastAPI backend calls it over `http://127.0.0.1:8010`.

## Requirements

- Upstream SoulX-Singer checkout outside this repo, with its own Python 3.10
  env installed (see [../docs/soul-singerX.md](../docs/soul-singerX.md) §10).
- SVS checkpoint at `pretrained_models/SoulX-Singer/model.pt`.
- Sidecar pins in `requirements.txt` (`pip install -r requirements.txt` in the
  sidecar env). For `tools/build_prompt_metadata.py` also:
  `pip install cmudict g2p-en`.

## Prompt assets

```text
soulx_service/prompts/<prompt_id>/
    prompt.wav      # 24 kHz mono, 5-10 s dry close-mic, zero vibrato
    prompt.json     # one SoulX metadata segment (see § "Segment object")
```

Build `prompt.json` from a known-script WAV:

```bash
python tools/build_prompt_metadata.py \
    --wav prompts/clinician_mid/prompt.wav \
    --text "I want water" \
    --index clinician_mid \
    --out prompts/clinician_mid/prompt.json
```
```bash
python tools/build_prompt_metadata.py --wav prompts/clinician_high/prompt.wav --text "I want water. I am hungry. I love you" --index clinician_high --out prompts/clinician_high/prompt.json
python tools/build_prompt_metadata.py --wav prompts/clinician_mid/prompt.wav --text "I want to eat. I am hungry. I love you" --index clinician_mid --out prompts/clinician_mid/prompt.json
python tools/build_prompt_metadata.py --wav prompts/clinician_low/prompt.wav --text "I want to eat. Give me my shirt. Where are you." --index clinician_low --out prompts/clinician_low/prompt.json

```

`prompt_id` is the folder name (for example `clinician_mid`). The sidecar
resolves it only under `SOULX_PROMPTS_DIR` (path traversal guarded).

## Run

```bash
conda activate soulxsinger
cd soulx_service
export SOULX_HOME=~/SoulX-Singer
export SOULX_MODEL_PATH=~/SoulX-Singer/pretrained_models/SoulX-Singer/model.pt
export SOULX_PROMPTS_DIR=$PWD/prompts
export SOULX_DEVICE=cuda          # default
export SOULX_FP16=1               # default
export SOULX_CONTROL=melody       # default reported by /health
uvicorn app:app --host 127.0.0.1 --port 8010
```
## If soulxsinger already set up
```bash
conda activate soulxsinger
which python && python -V          # must show .../envs/soulxsinger/bin/python + Python 3.10.x

cd "/mnt/c/Users/User/Coding Projects/MITApp-be/soulx_service" #if using in linux but accessing windows mount
cd soulx_service #if directly using within linux environment

export SOULX_HOME=~/SoulX-Singer
export SOULX_MODEL_PATH=~/SoulX-Singer/pretrained_models/SoulX-Singer/model.pt
export SOULX_PROMPTS_DIR="$PWD/prompts"
export SOULX_DEVICE=cuda
export SOULX_FP16=1
export SOULX_CONTROL=melody

python -m uvicorn app:app --host 127.0.0.1 --port 8010
```


Model loads once at startup in a background thread (~1-2 min, ~12 GB VRAM).
`/health` is reachable during load. Bind **127.0.0.1 only** (no auth; do not
port-forward or bind `0.0.0.0`).

## Sidecar API

### http://127.0.0.1:8010

### `GET /health`

No request body.

Response `200 application/json`:

```json
{
  "status": "ok",
  "model_loaded": true,
  "device": "cuda",
  "control": "melody",
  "vram_used_mb": 11840.5
}
```

| Field | Type | Meaning |
| :--- | :--- | :--- |
| `status` | string | Always `"ok"` when the process is up. |
| `model_loaded` | bool | `true` only when checkpoint is loaded and ready for inference. |
| `device` | string | Runtime device (`cuda` by default). |
| `control` | string | Default control mode (`melody` or `score`). |
| `vram_used_mb` | number | Allocated CUDA VRAM (MiB), `0.0` when unavailable. |

Backend should gate on `model_loaded == true`.

### `POST /v1/synthesize`

Renders one phrase and returns raw WAV audio.

Request `Content-Type: application/json`:

```json
{
  "prompt_id": "clinician_mid",
  "control": "melody",
  "seed": 12345,
  "cfg": 2.5,
  "segments": [
    {
      "index": "mit_4syl_55bpm",
      "language": "English",
      "time": [0, 4363],
      "duration": "1.0036 0.0873 1.0036 0.0873 1.0909 1.0036 0.0873",
      "text": "I <SP> want <SP> wa ter <SP>",
      "phoneme": "en_AY1 <SP> en_W-AH1-N-T <SP> en_W-AO1 en_T-ER0 <SP>",
      "note_pitch": "48 0 51 0 51 48 0",
      "note_type": "2 1 2 1 2 2 1",
      "f0": "130.8 130.8 130.8 ... 0.0 0.0 ... 155.6 ... 0.0"
    }
  ]
}
```

#### Request fields

| Field | Type | Required | Default | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `prompt_id` | string | yes | - | Must match an existing `prompts/<prompt_id>/` folder containing `prompt.wav` and `prompt.json`. |
| `control` | string | no | `melody` | Allowed: `"melody"` or `"score"`. `melody` follows frame-level `f0` contour (preferred for calibrated Hz). `score` follows quantized `note_pitch`. |
| `seed` | int | no | `0` | Deterministic torch/numpy seed for reproducible renders. |
| `cfg` | number | no | `2.5` | Classifier-free guidance scale passed to upstream `model.infer(...)`. |
| `segments` | array<object> | yes | - | Non-empty list of SoulX metadata segments. Current sidecar merges them into one output by each segment `time` range (upstream-style). |

#### Segment object

Each segment is the SoulX metadata shape expected by upstream
`DataProcessor.process(...)`.

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `index` | string | recommended | Segment identifier (for example `mit_4syl_55bpm`). |
| `language` | string | yes | Use `"English"`. |
| `time` | `[start_ms, end_ms]` | yes | Segment time range in milliseconds. Last segment `end_ms` defines total output length (`end_ms / 1000 * 24000` samples). |
| `duration` | string | yes | Space-separated per-unit durations in seconds. All unit lists must align by index. |
| `text` | string | yes | Space-separated display units (`<SP>` for silence). |
| `phoneme` | string | yes | Space-separated phoneme units. English uses `en_` CMU-style tokens joined by `-` (for example `en_W-AO1`); silence is `<SP>`. |
| `note_pitch` | string | yes | Space-separated integer MIDI pitches per unit (`0` for silence/`<SP>`). Required even in `melody` mode. |
| `note_type` | string | yes | Space-separated unit type ints. Current plan uses `1` for `<SP>` silence and `2` for syllable units (confirm in Phase 0 spike). |
| `f0` | string | yes for `melody` | Space-separated per-frame F0 values in Hz at 50 fps (`24000 / hop_size 480` = 20 ms/frame). Use `0.0` for silence frames; voiced frames should carry the target contour. |

**Alignment rules:**

- `duration`, `phoneme`, `note_pitch`, `note_type` must have the same unit count.
- `f0` length should cover the segment frame budget (`round(sum(duration) * 50)` frames).
- Use `<SP>` units for silence/boundary gaps. For MIT legato, avoid `<SP>` between syllables of the same word; use boundary gaps where needed.
- Keep `auto_shift` / prompt-pitch shifting out of requests: sidecar hardcodes `auto_shift=False`, `pitch_shift=0`.

#### Success response

- Status: `200`
- Content-Type: `audio/wav`
- Body: mono PCM16 WAV at **24 kHz**
- Header: `X-Sample-Rate: 24000`

The response is raw audio bytes, not JSON.

#### Error responses

Errors are JSON `{"detail": "..."}` (FastAPI default), except audio success.

| Status | When | Notes |
| :--- | :--- | :--- |
| `400` | Invalid `control` or empty `segments` | Fix request body. |
| `404` | Unknown `prompt_id` | `prompts/<prompt_id>/prompt.wav` + `prompt.json` must exist. |
| `500` | Bad prompt metadata, invalid segment timing, or inference failure | See `detail`; check sidecar logs. |
| `503` | Model not loaded yet, or sidecar busy (single-flight lock) | Includes `Retry-After` (`5` while loading, `1` when busy). |

Example busy/not-ready response:

```json
{"detail": "model not loaded"}
```

## Backend phrase API (caller contract)

The backend builds SoulX metadata from the phrase plan and calls this sidecar
for every phrase render. The backend still exposes the same phrase API.

### `POST /api/v1/phrases`

Request JSON:

```json
{
  "text": "I want water",
  "question_prompt": "You should say:",
  "calibration_id": "8d8d6d6b-6f7a-4d6a-bf2e-6f2d8b4a1111",
  "bpm": 55
}
```

| Field | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `text` | string | yes | Non-empty after trim; no NUL; max 200 chars; must syllabify to 1..32 syllables. |
| `question_prompt` | string \| null | no | Defaults to `"You should say:"` when omitted/null/blank. Max 500 chars. |
| `calibration_id` | string(UUID) \| null | no | When set, backend uses stored calibration `low_hz/high_hz` targets. Malformed/missing calibration -> `404 CALIBRATION_NOT_FOUND`. |
| `bpm` | number \| null | no | Range `30..200`. Defaults to `55` when omitted. |

Success `201` response body (Phrase):

```json
{
  "id": "uuid",
  "text": "I want water",
  "question_prompt": "You should say:",
  "bpm": 55,
  "syllables": [
    {"text": "I", "stress": "low", "onset_ms": 0.0},
    {"text": "want", "stress": "high", "onset_ms": 1090.9},
    {"text": "wa", "stress": "high", "onset_ms": 2181.8},
    {"text": "ter", "stress": "low", "onset_ms": 3272.7}
  ],
  "syllable_onsets_ms": [0.0, 1090.9, 2181.8, 3272.7],
  "reference_f0_hz": [130.8, 155.6, 155.6, 130.8],
  "reference_audio_path": "<phrase_id>/ref_55bpm.wav",
  "created_at": "2026-12-22T00:00:00+00:00",
  "syllable_count": 4,
  "calibration_id": "8d8d6d6b-6f7a-4d6a-bf2e-6f2d8b4a1111",
  "target_low_hz": 130.8,
  "target_high_hz": 155.6,
  "synthesis_engine": "soulx",
  "soulx_prompt_id": "clinician_mid"
}
```

Key behavior:

- `synthesis_engine` / `soulx_prompt_id` are present for SoulX renders.
- Backend returns cached phrase when the request matches an existing ready render (same text/bpm/calibration/targets/prompt/engine; SoulX also requires same `soulx_prompt_id`).
- On SoulX sidecar unavailable/not loaded: backend maps to `503 SYNTHESIS_UNAVAILABLE`.
- On bad synthesis/output: backend maps to `500 SYNTHESIS_FAILED` and does not keep a half-ready phrase.

### `GET /api/v1/phrases`

Returns `200` JSON array of Phrase objects.

### `GET /api/v1/phrases/{phrase_id}/reference-audio`

Returns generated reference audio as `audio/wav` stream (backend-mediated; no
public/signed Supabase URL). Errors: `404 PHRASE_NOT_FOUND`,
`404 REFERENCE_AUDIO_NOT_READY`, `500 STORAGE_AUDIO_UNAVAILABLE`.

## Backend env (SoulX-only)

Set in `backend/.env` (backend process):

```dotenv
SOULX_ENDPOINT=http://127.0.0.1:8010
SOULX_PROMPT_ID=auto
SOULX_CONTROL=melody
SOULX_CFG=2.5
SOULX_TIMEOUT_S=120
```

SoulX-Singer is the only renderer, so there is no engine selector or fallback
flag in `backend/.env`.

## Start order

1. Start sidecar first; wait for `/health` -> `model_loaded:true`.
2. Start backend (`uvicorn app.main:app --port 8000` from `backend/`).
3. Call `POST /api/v1/phrases` from client.

If PC sleeps / WSL shuts down / the sidecar stops, restart the sidecar and wait
for `/health` to report `model_loaded:true`. While the sidecar is down or its
model is still loading, `POST /api/v1/phrases` returns `503 SYNTHESIS_UNAVAILABLE`
(no automatic fallback).
