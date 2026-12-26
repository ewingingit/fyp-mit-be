# Kokoro TTS Cleanup Plan

Status: proposed cleanup plan for removing all Kokoro-82M / Kokoro+Praat synthesis code,
dependencies, configuration, tests, and documentation while keeping the SoulX-Singer
intoned-sentence pipeline intact.

Line numbers below refer to the current repository state before cleanup.

## 1. Objective and non-negotiable constraints

### Remove

- Kokoro-82M base TTS (`KokoroTts`, `SyntheticTts`, `tts_base` package, `KokoroTts` selection,
  Kokoro voice/pitch-shift helpers, Kokoro pipeline/model code).
- Kokoro+Praat post-processing synthesis path in `intoned_synthesis.py` (vowel-aware Praat
  stretching/retargeting, syllable-span extraction, cross-fade/trim helpers, Kokoro-only
  constants and retry loop).
- Kokoro model dependencies in `backend/requirements.txt` and the backend `.venv`.
- Kokoro environment variables, tests, preview script, calibration debug field
  `vocal_calibrations.kokoro_voice`, and active docs describing Kokoro as the default/fallback.

### Preserve (SoulX-Singer must not regress)

- The SoulX render path in `POST /api/v1/phrases`:
  1. `IntonedSynthesisService.synthesize()` builds the syllable/stress plan and per-syllable F0
     targets.
  2. `_render_soulx_samples()` builds SoulX metadata with `build_soulx_metadata()`.
  3. `get_intoned_renderer().render(...)` calls the SoulX-Singer sidecar (or
     `FakeSoulXRenderer` in tests).
  4. Output is resampled 24 kHz -> 16 kHz, trimmed/padded with
     `fit_exact_beats(..., fade_ms=10)`, loudness-normalized, checked by
     `verify_rendered_phrase()`, and encoded with `encode_wav_bytes()`.
  5. `upload_intoned_audio()` uploads the WAV and the phrase row persists
     `synthesis_engine='soulx'` and `soulx_prompt_id`.
- Error mapping:
  - `SoulXDependencyError` -> `SynthesisDependencyError` -> HTTP 503
    `SYNTHESIS_UNAVAILABLE`.
  - `SoulXRenderError` -> `SynthesisError` -> HTTP 500 `SYNTHESIS_FAILED`.
- Cache isolation: keep `phrases.synthesis_engine` and `phrases.soulx_prompt_id` and their
  cache-reuse checks. Legacy rows with `synthesis_engine='kokoro'` or `NULL` must never be
  returned for a SoulX request; they remain readable historical rows.
- `SOULX_FALLBACK_TO_KOKORO` behavior: remove the variable and the fallback branch. SoulX
  failures must surface as 503/500, never silently fall back.
- SoulX sidecar `soulx_service/` and its `.venv` are a separate Python 3.10 GPU environment
  (pin `torch==2.2.0`, `torchaudio==2.2.0`, `numpy<2.0.0`). Do not remove packages from, or
  merge requirements into, that environment. Only its README documentation is updated.
- Backend DSP/evaluation dependencies needed by SoulX, calibration, and scoring:
  `numpy`, `scipy`, `librosa`, `praat-parselmouth`, `cmudict`, `g2p-en`. Keep
  `soundfile` installed too because `librosa` requires it.
- Shared constants still used by SoulX: `LEGATO_FILL_RATIO` in `core/constants.py` is imported
  by `soulx_singer/score.py` (`build_soulx_metadata` default fill ratio) and must stay.

## 2. Files and folders to delete

| Path | Current contents / key lines | Action | Notes |
|---|---|---|---|
| `backend/app/services/tts_base/` (whole folder) | `__init__.py` and `tts_base.py` (572 lines): `KOKORO_SAMPLE_RATE_HZ` L51, `VOICE_FEMALE`/`VOICE_MALE` L65-66, `select_kokoro_voice` L71-99, `pitch_shift_semitones` L102-104, `_KOKORO_PIPELINE*` L112-114, `TtsSynthesisError` L117-118, `TtsUnavailableError` L121-122, `SynthesizedSpeech` L126-133, `BaseTts` L136-141, `_env_value` L144-151, `_resolve_speed` L154-177, `_to_numpy_values` L180-194, `KokoroTts` L197-381, `_result_to_float_samples` L384-397, `_numeric_seconds` L400-410, `_distribute_span` L413-436, `_build_phoneme_alignments` L439-514, `SyntheticTts` L517-566, `get_base_tts` L569-572 | Delete after migrating callers/tests | No SoulX code imports this package after the edits below. Test-only `SyntheticTts` is replaced by `FakeSoulXRenderer`. |
| `backend/app/scripts/preview_kokoro_intoned.py` | Manual Kokoro preview script; imports `KokoroTts` at L27, constructs `IntonedSynthesisService` around L93, prints `audio.kokoro_voice` at L119 | Delete | Replaced by existing `preview_soulx_intoned.py`. |
| `backend/tests/test_tts_base.py` | 13 tests entirely about `KokoroTts`, `SyntheticTts`, `get_base_tts`, `TtsUnavailableError` | Delete | Coverage is replaced by SoulX renderer tests in `test_soulx_renderer.py` plus migrated service/API tests. |

Do not delete historical migration files:

- `backend/app/db/supabase/migrations/20261221000000_legato_bpm_kokoro_voice.sql` also changes
  the `phrases.bpm` check constraint, so it must remain for schema history.
- `backend/app/db/supabase/migrations/20261221000001_synthesis_engine.sql` creates retained
  columns and backfills historical rows.
- Add a new migration for dropping `vocal_calibrations.kokoro_voice` (section 4).

## 3. Backend code cleanup

### 3.1 `backend/app/core/constants.py`

| Lines | Symbol | Action |
|---|---|---|
| L37 | `LEGATO_FILL_RATIO` | **Keep** — reused by `soulx_singer/score.py`. Update surrounding comment. |
| L40 | `MAX_VOWEL_STRETCH_RATIO` | Remove (only used by removed Praat stretching). |
| L43 | `MAX_CONSONANT_STRETCH_RATIO` | Remove (only used by removed Praat stretching). |
| L46 | `KOKORO_DEFAULT_SPEED` | Remove. |
| L49-L50 | `KOKORO_VOICE_FEMALE`, `KOKORO_VOICE_MALE` | Remove. |
| L51 | `KOKORO_VOICE_SPLIT_HZ` | Remove. |
| L34-36, L38-39, L41-42, L44-45, L47-48, L52 | Kokoro/Praat comments | Rewrite/remove so comments describe SoulX fill ratio only. |

Keep all timing, BPM, pitch, audio-format, storage, calibration, and API constants.

### 3.2 `backend/app/services/intoned_synthesis/intoned_synthesis.py`

This is the main edit. Remove Kokoro/Praat code and make the service SoulX-only while keeping
the shared SoulX helpers and verifier intact.

#### Remove

| Lines / symbols | Reason |
|---|---|
| Module docstring L1-30 (Kokoro/Praat steps) | Rewrite to describe SoulX-only flow. |
| Imports: `inspect` L34, `itertools` L35, `LEGATO_FILL_RATIO`/`MAX_CONSONANT_STRETCH_RATIO`/`MAX_VOWEL_STRETCH_RATIO` L54-56, `BaseTts`/`SynthesizedSpeech`/`TtsUnavailableError` L82 | Only used by removed Kokoro/Praat code. |
| `IntonedPhraseAudio.kokoro_voice` L141 | No Kokoro voice selection remains. |
| `IntonedSynthesisService.__init__` parameters `tts: BaseTts` and `engine: str = "kokoro"` L185-196 | Simplify to `__init__(self, stress_service=None, *, renderer=None)`; SoulX is the only engine. |
| `synthesize()` Kokoro branch and retry loop L252-313, including `kokoro_voice` local and base-speech/retry logic | Replace with direct call to `_render_soulx_samples(...)` and assignment of `samples, soulx_prompt_id`. |
| `_synthesize_base_speech` L337-383 | Kokoro base TTS adapter only. |
| `LEGATO_FILL_RATIO_VALUE` L92, `_BPM` L91, `T_BEAT_SECONDS` L94, `T_BEAT_S` L95, `F_LOW` L96, `F_HIGH` L97, `MIN_SYLLABLE_ACTIVE_SECONDS` L101, `PRAAT_MIN_ANALYSIS_SECONDS` L102, `END_OF_SYLLABLE_GAP_SECONDS` L103, `CROSS_FADE_MS` L104, `CROSS_FADE_IN_MS` L105, `ONSET_GLIDE_MS` L106, `MICRO_VARIATION_CENTS` L107, `RMS_FRAME_MS` L108, `RMS_HOP_MS` L109, `SILENCE_PEAK_RATIO` L110, `SEGMENT_MIN_GAP_MS_CANDIDATES` L112 | Kokoro/Praat-only module constants (unused after removal). |
| `_render_intoned_samples` L536-723 | Kokoro base-speech syllable rendering. |
| `render_retargeted_syllable` L726-845 | Praat pitch retargeting/stretching. |
| `_praat_lengthen` L848-857, `_praat_stretch_to_duration` L860-913, `_join_with_crossfade` L916-933, `_praat_retarget_shaped_f0` L936-986, `_praat_retarget_constant_f0` L989-992 | Praat DSP only. |
| `_object_int` L995-1006, `_vowel_groups_from_alignments` L1009-1053, `_extract_vowel_spans_from_phoneme_alignments` L1056-1069, `_extract_spans_from_phoneme_alignments` L1072-1106, `_is_ipa_vowel` L1109-1116, `IPA_VOWELS` L1119-1189 | Kokoro phoneme alignment/vowel helpers. |
| `extract_syllable_spans` L1192-1242, `_find_nuclei` L1245-1313 | Kokoro energy/valley syllable segmentation. |
| `_rms_envelope` L1316-1327, `_smooth` L1330-1334, `_outer_silence_bounds` L1337-1351, `_trim_outer_silence` L1354-1359, `_active_bounds` L1362-1375, `_trim_silence` L1378-1394 | Kokoro/Praat trimming and alignment helpers. |
| `synthesize_intoned_phrase` L1591-1603 | Unused legacy wrapper that required `tts: BaseTts`; no call sites remain. Delete. |

#### Modify (SoulX path)

- `IntonedSynthesisService.__init__` L185-196: remove `tts` and `engine`; keep
  `self.stress_service` and `self.renderer`.
- `IntonedSynthesisService.synthesize` L198-335:
  - Keep plan construction, target/default F0 calculation, onset generation, plan update
    (L223-250), `encode_wav_bytes`, and `IntonedPhraseAudio` construction.
  - Replace the engine branch/base-speech loop with one call to `_render_soulx_samples(...)`
    using `normalized_text`, `plan`, `targets`, `syllable_count`, `onsets`, `f0_values`,
    `bpm=float(bpm)`, and `renderer=self.renderer`.
  - Return `IntonedPhraseAudio` without `kokoro_voice`; still include `soulx_prompt_id`.
- `_render_soulx_samples` L404-468:
  - Remove fallback docstring lines L421-422.
  - Remove `SOULX_FALLBACK_TO_KOKORO` branches L443-454. Change return type from
    `tuple[np.ndarray, str] | None` to `tuple[np.ndarray, str]` and always return
    `samples, prompt_id`.
  - Keep error mapping: `SoulXDependencyError` -> `SynthesisDependencyError(str(exc))`;
    `SoulXRenderError` -> `SynthesisError(str(exc))`.
- Update `SynthesisDependencyError` docstring L122-123 to refer to SoulX/score/verifier
  dependencies, not base TTS/Kokoro/Praat.
- Update `normalize_loudness` docstring L512-518 from "SoulX and Kokoro volumes match" to a
  neutral "normalize SoulX output to a consistent target RMS".
- Update module imports/docstrings to remove Kokoro references; keep `T_BEAT_MS`, `F_LOW_HZ`,
  `F_HIGH_HZ`, `beat_ms_for_bpm`, `SyllablePlan`, `f0_for_stress`, etc. used by the SoulX path.

#### Preserve (shared SoulX/verifier code)

- `_resolve_soulx_prompt_id` L386-401.
- `fit_exact_beats` L471-509.
- `normalize_loudness` L512-533 (docstring tweak only).
- Keep SoulX/verifier constants: `_SYNTHESIS_SAMPLE_RATE_HZ` L85, `_F0_TOLERANCE_CENTS`
  L86, `_F0_MEDIAN_TOLERANCE_CENTS` L87, `_MIN_CORE_F0_COVERAGE` L88,
  `_MIN_VOICED_COVERAGE` L89, `_VERIFY_CORE_TRIM_SECONDS` L90, `PITCH_FLOOR_HZ` L99,
  `PITCH_CEILING_HZ` L100, `SILENCE_ABSOLUTE_FLOOR` L111, `_RMS_REFERENCE` L114.
- `_f0_frames_in_window` L1397-1419, `_f0_values_in_window` L1422-1442,
  `_estimate_f0` L1445-1452, `_cents_difference` L1455-1458,
  `verify_rendered_phrase` L1461-1576, `_verify_f0` L1579-1588.
- `upload_intoned_audio` L1606-1627.

### 3.3 `backend/app/routers/phrases.py`

| Lines / symbols | Change |
|---|---|
| L58 `from ..services.tts_base.tts_base import TtsUnavailableError, get_base_tts` | Remove import. |
| L80-87 `_resolve_synthesis_engine` | Remove function and `MIT_SYNTHESIS_ENGINE` lookup. Use constant/local `engine = "soulx"` at the creation site. |
| L90-104 `_resolve_soulx_prompt_id` | Keep unchanged. |
| L436-437 | Set `engine = "soulx"` and always resolve `soulx_prompt_id = _resolve_soulx_prompt_id(pitch_targets)`. |
| L439-472 cache predicate | Keep `existing.synthesis_engine == engine` and `existing.soulx_prompt_id == soulx_prompt_id` checks. Remove the `if engine == "soulx":` gate; make prompt matching unconditional. This preserves legacy Kokoro-row isolation and prompt-specific reuse. |
| L477-488 service construction | Replace both engine branches with one:
  `IntonedSynthesisService(stress_service=SyllableStressService(), renderer=get_intoned_renderer())`. |
| L490-510 threadpool call | Keep `run_in_threadpool(_run_synthesis)`. |
| L513-518 `except TtsUnavailableError` | Remove; no such exception remains. Keep `SynthesisDependencyError` -> 503 `SYNTHESIS_UNAVAILABLE` and `SynthesisError` -> 500 `SYNTHESIS_FAILED`. Optionally update the 503 message to mention SoulX sidecar dependencies; if changed, update test expectations/docs. |
| L552-599 persistence | Keep unchanged: `synthesis_engine=engine` (now always `"soulx"`) and `soulx_prompt_id` are still inserted. `_PHRASE_SELECT_COLUMNS` L73-77 keeps both columns. |
| L511-512 | Keep assigning `soulx_prompt_id` from `audio.soulx_prompt_id`. |

### 3.4 `backend/app/scripts/seed_premade_phrases.py`

| Lines | Change |
|---|---|
| Docstring L1-21, L8, L13-14 | Rewrite Kokoro/Praat mentions to SoulX-Singer sidecar. |
| L43 import | Remove `TtsUnavailableError, get_base_tts`; import `get_intoned_renderer` if not letting the service default. |
| L60-63 `_PHRASE_SELECT_COLUMNS` | Add `synthesis_engine,soulx_prompt_id` so seeded rows return the retained cache columns. |
| L108-148 `_insert_phrase` and caller L192-224 | Persist `synthesis_engine="soulx"` and `soulx_prompt_id=audio.soulx_prompt_id` in the insert payload. This keeps seeded rows eligible for SoulX cache reuse and consistent with API-created rows. |
| L192-195 construction | Use `IntonedSynthesisService(stress_service=SyllableStressService(), renderer=get_intoned_renderer())` (no `tts`). |
| L228-230 `except TtsUnavailableError` | Remove; keep `SynthesisDependencyError` -> `TTS_UNAVAILABLE` and `SynthesisError` -> `SYNTHESIS_FAILED`. |
| L245-255 `_is_tts_configuration_blocker` | Recognize `SynthesisDependencyError`/`SoulXDependencyError` and SoulX/sidecar messages. Remove `kokoro`, `torch`, `misaki`; retain `praat`/`parselmouth` for verifier dependencies. |

### 3.5 Other backend files

| File | Lines | Change |
|---|---|---|
| `backend/app/scripts/preview_soulx_intoned.py` | L105-110 | Remove `tts=object()` and, once constructor is simplified, `engine="soulx"`; keep `stress_service` and `renderer`. Update comments mentioning Kokoro. |
| `backend/app/routers/calibrations.py` | L218-224 | Remove `kokoro_voice` from log message/format and argument. |
| `backend/app/services/vocal_calibration/comfortable_pitch.py` | L100, L191-198, L208 | Remove `ComfortablePitchResult.kokoro_voice`, the lazy `select_kokoro_voice` import block, and the return keyword. Keep calibration DSP/targets unchanged. |
| `backend/app/services/vocal_calibration/repository.py` | L55 | Remove `kokoro_voice=_optional_str(row.get("kokoro_voice"))`. `CALIBRATION_SELECT_COLUMNS` L15-19 already omits the column. |
| `backend/app/db/schemas.py` | L107 | Remove `VocalCalibration.kokoro_voice`. Keep `Phrase.synthesis_engine` L80 and `Phrase.soulx_prompt_id` L81. |
| `backend/app/core/constants.py` | L40-L51 | Remove Kokoro/Praat-only constants as listed in 3.1; keep `LEGATO_FILL_RATIO`. |
| `backend/app/services/create_sentence/audio_utils.py` | — | Keep unchanged (`resample_to_sample_rate`, `encode_wav_bytes`, `decode_wav_bytes` are used by SoulX/verifier/tests). |
| `backend/app/services/soulx_singer/` | — | Keep unchanged (renderer, score builder, phonemes). |
| `soulx_service/` code, requirements, `.venv` | — | Keep unchanged; only optional README text updates in section 6. |

## 4. Database columns and migrations

### Columns

| Table.column | Current definition | Action |
|---|---|---|
| `vocal_calibrations.kokoro_voice` | Added by `20261221000000_legato_bpm_kokoro_voice.sql` L8-9; schema `VocalCalibration.kokoro_voice`; repository mapping; calibration log | **Drop** with a new migration (e.g. `backend/app/db/supabase/migrations/20261222000000_drop_kokoro_voice.sql`). |
| `phrases.synthesis_engine` | Added by `20261221000001_synthesis_engine.sql` L8; backfilled `'kokoro'` for pre-existing rows L12; schema `Phrase.synthesis_engine` | **Keep.** Always write `'soulx'` for new rows. Do not backfill legacy rows to `'soulx'`. Keep cache comparison. |
| `phrases.soulx_prompt_id` | Added by `20261221000001_synthesis_engine.sql` L9; schema `Phrase.soulx_prompt_id` | **Keep.** Always resolve/persist for new SoulX rows; cache reuse requires a matching value. |

Suggested new migration:

```sql
-- Drop Kokoro debug voice selection from vocal calibrations.
ALTER TABLE public.vocal_calibrations
    DROP COLUMN IF EXISTS kokoro_voice;
```

Notes:

- Do not edit or delete existing migrations; preserve history and apply the new drop migration
  after `20261221000001_synthesis_engine.sql`.
- Legacy phrase rows with `synthesis_engine='kokoro'` (or `NULL` pre-migration) remain in place
  and readable. Because the cache predicate requires `existing.synthesis_engine == 'soulx'`,
  they are never reused for SoulX requests and do not need deletion.
- Optionally add a follow-up `COMMENT ON COLUMN public.phrases.synthesis_engine` explaining
  that `'kokoro'` is a legacy value never reused by SoulX; not required for functionality.

## 5. Environment variables

| Variable(s) | Where currently | Action |
|---|---|---|
| `KOKORO_VOICE`, `KOKORO_VOICE_PATH`, `KOKORO_REPO_ID`, `KOKORO_LANG_CODE`, `KOKORO_DEVICE`, `KOKORO_SPEED`, Hugging Face/Kokoro cache notes | `backend/.env.example` L6-17; `backend/.env` L5-10 (commented in current local file); README/docs | Remove everywhere. No backend module reads them after `tts_base` deletion. |
| `MIT_SYNTHESIS_ENGINE` | `backend/.env.example` L21-23; `backend/.env` L12; `phrases.py` L80-87; tests/docs | Remove. SoulX is the only engine; no engine switch remains. |
| `SOULX_FALLBACK_TO_KOKORO` | `backend/.env.example` L29; `backend/.env` L19; `intoned_synthesis.py` L421-422, L444, L451; docs | Remove. SoulX failures return 503/500; never fall back to Kokoro. |
| `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` | `backend/.env.example` L3-4; `backend/.env` | Keep unchanged. |
| `SOULX_ENDPOINT`, `SOULX_PROMPT_ID`, `SOULX_CONTROL`, `SOULX_CFG`, `SOULX_TIMEOUT_S` | `backend/.env.example` L24-28; `backend/.env` L13-18; renderer | Keep unchanged. Update surrounding comments to say the SoulX sidecar is the sole renderer. |

Local note: `backend/.env` is not committed; remove its Kokoro/engine/fallback lines manually on
each developer machine. After edits, run:

```powershell
git grep -n "KOKORO_\|MIT_SYNTHESIS_ENGINE\|SOULX_FALLBACK_TO_KOKORO" -- backend/app backend/tests backend/.env.example
```

Expected: no matches.

## 6. Requirements and backend venv packages

### `backend/requirements.txt`

Current lines 9-15:

```text
# TTS: Kokoro-82M (local, no cloud fallback)
kokoro==0.9.4
misaki[en]==0.9.4
torch
torchaudio
soundfile
huggingface_hub
```

Changes:

- Remove `kokoro==0.9.4`, `misaki[en]==0.9.4`, `torch`, `torchaudio`, `huggingface_hub`.
- Remove the explicit `soundfile` line from the Kokoro block; it is a transitive requirement of
  `librosa` (which is retained) and is used inside the SoulX sidecar. **Do not uninstall
  `soundfile` from the backend venv** — move it under the DSP comment if an explicit listing is
  preferred.
- Keep `numpy`, `scipy`, `librosa`, `praat-parselmouth`, `cmudict`, `g2p-en` for SoulX
  metadata/score building, verification, calibration, and evaluation.
- Replace the Kokoro comment with a note that SoulX-Singer runs in the separate sidecar
  environment (`soulx_service/requirements.txt`) and must not be merged into this file.
- Keep all API/Supabase/pytest requirements.

### Backend `.venv` packages to uninstall

Based on the current `backend/.venv` (153 installed distributions), removing the Kokoro
dependency closure (`kokoro`, `misaki[en]`, `torch`, `torchaudio`, `huggingface_hub`) and
iteratively pruning packages only needed by that closure gives 72 packages to uninstall. These
are installed in `backend/.venv` and should be removed after editing `requirements.txt`:

```text
addict==2.4.0
attrs==26.1.0
babel==2.19.0
blis==1.3.4
catalogue==2.0.10
cloudpathlib==0.26.0
confection==1.3.4
csvw==4.2.0
curated-tokenizers==0.0.10
curated-transformers==0.1.1
cymem==2.0.16
dlinfo==2.0.0
docopt==0.6.2
espeakng-loader==0.2.4
filelock==4.7.0
fsspec==2026.9.0
hf-xet==1.8.2
httpcore2==2.18.1
httpx2==2.18.1
huggingface-hub==2.8.0
isodate==0.7.2
jinja2==3.1.6
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
kernels==0.19.3
kokoro==0.9.4
language-tags==1.3.2
loguru==0.8.0
markdown-it-py==4.4.0
markupsafe==3.0.4
mdurl==0.1.2
misaki==0.9.4
mpmath==1.3.0
murmurhash==1.0.16
networkx==3.7
num2words==0.5.14
phonemizer-fork==3.3.2
preshed==3.0.16
pyparsing==3.3.4
python-dateutil==4.0.0
pyyaml==6.0.5
rdflib==7.6.0
referencing==0.37.0
rfc3986==1.5.0
rich==15.0.0
rpds-py==2026.9.1
safetensors==0.8.0
segments==2.4.0
setuptools==84.2.1
shellingham==1.5.4
smart-open==10.0.5
spacy==3.8.21
spacy-curated-transformers==0.3.1
spacy-legacy==3.0.12
spacy-loggers==1.0.5
srsly==2.5.6
sympy==1.14.0
termcolor==3.4.0
thinc==10.0.0
tokenizers==0.23.3
tomlkit==0.15.3
torch==2.16.0
torchaudio==2.11.1
transformers==5.27.1
truststore==0.10.5
typer==0.29.5
tzdata==2026.6
uritemplate==4.2.0
wasabi==1.1.3
weasel==1.1.0
win32-setctime==1.2.1
wrapt==2.5.2
```

Suggested PowerShell uninstall command (run from repo root, after reviewing the list):

```powershell
backend\.venv\Scripts\python.exe -m pip uninstall -y `
  addict attrs babel blis catalogue cloudpathlib confection csvw curated-tokenizers `
  curated-transformers cymem dlinfo docopt espeakng-loader filelock fsspec hf-xet `
  httpcore2 httpx2 huggingface-hub isodate jinja2 jsonschema jsonschema-specifications `
  kernels kokoro language-tags loguru markdown-it-py markupsafe mdurl misaki mpmath `
  murmurhash networkx num2words phonemizer-fork preshed pyparsing python-dateutil pyyaml `
  rdflib referencing rfc3986 rich rpds-py safetensors segments setuptools shellingham `
  smart-open spacy spacy-curated-transformers spacy-legacy spacy-loggers srsly sympy `
  termcolor thinc tokenizers tomlkit torch torchaudio transformers truststore typer `
  tzdata uritemplate wasabi weasel win32-setctime wrapt
```

Important caveats:

- Keep `soundfile` (transitive `librosa` dependency), `numpy`, `scipy`, `librosa`,
  `praat-parselmouth`, `cmudict`, `g2p-en`, and all FastAPI/Supabase/pytest dependencies.
- The 72-package list is specific to the current `backend/.venv` freeze. If packages are
  added/changed before execution, recompute the closure rather than blindly uninstalling a
  package still required by a retained package.
- `setuptools` appears only as a dependency of the removed `spacy`/`thinc`/`torch` chain in
  this venv; uninstalling is runtime-safe, though pip may recreate it in an isolated build
  environment when installing sdists later.
- Do **not** modify `soulx_service/.venv`; it separately has `torch==2.2.0`,
  `torchaudio==2.2.0`, and `numpy<2`. Do not install backend requirements into it.
- After uninstalling, run `backend\.venv\Scripts\python.exe -m pip check`; expect
  `No broken requirements found.` Then re-run the full test suite.

## 7. Tests to update or remove

| File | Lines / tests | Action |
|---|---|---|
| `backend/tests/test_tts_base.py` | Entire file (13 tests) | Delete. |
| `backend/tests/test_intoned_synthesis.py` | Imports L8 `os`, L26 `tts_base`, L30 `render_retargeted_syllable`; helper L44-48 | Rewrite `_service()` to `IntonedSynthesisService(stress_service=..., renderer=FakeSoulXRenderer())`; remove Kokoro/Praat imports and helper arg references. |
| `backend/tests/test_intoned_synthesis.py` | Delete tests: L142 `test_praat_pitch_retargeting_on_synthetic_source_for_low_and_high`; L162 `test_short_syllables_are_padded_without_placeholder_and_overlong_syllable_is_compressed`; L177 `test_overlong_syllable_in_one_beat_phrase_has_no_overlap_or_truncation_error`; L204 `test_failed_alignment_does_not_invent_metadata`; L217 `test_real_kokoro_intoned_rendering_when_enabled`; L252 `test_kokoro_shaped_24k_source_renders_exact_n_beats` | All test removed Kokoro/Praat/base-TTS behavior. SoulX 24k->16k/fit behavior is covered by `test_soulx_renderer.py`; replace failure coverage with a fake renderer error test if desired. |
| `backend/tests/test_intoned_synthesis.py` | Adapt remaining 8 tests: L51, L64, L87, L117, L289, L307, L332, L340 | They should run with `FakeSoulXRenderer` and keep asserting contract duration/onsets/F0/verifier behavior. In L51-61 remove the `intoned_synthesis.T_BEAT_SECONDS` assertion if that unused constant is deleted (use `T_BEAT_MS / 1000.0` or `beat_ms_for_bpm`). |
| `backend/tests/conftest.py` | L22 import; L134-136 `synthetic_tts` fixture (unused elsewhere); L151-157 `client` fixture | Remove `SyntheticTts`, `TtsUnavailableError` import and unused `synthetic_tts` fixture (or replace with a SoulX fixture if useful). In `client`, replace `monkeypatch.setattr(phrases_module, "get_base_tts", lambda: SyntheticTts())` with patching `phrases_module.get_intoned_renderer` to return `FakeSoulXRenderer()`. This makes all phrase API tests run the real SoulX path in memory. |
| `backend/tests/test_phrases_api.py` | L9 import `TtsUnavailableError` | Remove import. |
| `backend/tests/test_phrases_api.py` | L53-61 `test_post_phrase_synthesis_unavailable_returns_503` patches `get_base_tts` | Delete or rewrite to make the injected renderer raise `SoulXDependencyError` / patch `get_intoned_renderer`; the L419-437 SoulX-sidecar-down test already covers 503 and no DB row. |
| `backend/tests/test_phrases_api.py` | L218-230 synthesis failure, L233-242 missing dependency | L218-230 works unchanged via monkeypatched `synthesize`. Update L233-242 expected 503 message if the router message is reworded to SoulX; otherwise keep. |
| `backend/tests/test_phrases_api.py` | L392-416, L419-436, L439-478 tests set `MIT_SYNTHESIS_ENGINE=soulx` | Remove env-setting lines; `get_intoned_renderer` patch is sufficient. Keep L439 `test_soulx_request_does_not_reuse_kokoro_cached_render` as the legacy-row isolation regression test (seeded `'kokoro'` row must trigger a new `'soulx'` row). |
| `backend/tests/test_phrases_api.py` | Other tests using `client` fixture | Verify unchanged behavior under `FakeSoulXRenderer` (calibration targets, metadata, upload, cleanup, persistence). Add/adjust a SoulX render failure test expecting 500 `SYNTHESIS_FAILED` if not already covered. |
| `backend/tests/test_attempts.py` | L21 import `SyntheticTts`; L27-30 `rendered_reference` | Replace with `IntonedSynthesisService(stress_service=SyllableStressService(...), renderer=FakeSoulXRenderer())`; remove import. |
| `backend/tests/test_evaluation.py` | L26 import; L33-36 `rendered_reference`; L195-198 calibrated test | Replace with FakeSoulXRenderer-based service; keep scoring assertions (metadata F0/timing remain contract-identical). |
| `backend/tests/test_pronunciation.py` | L22 import; L28-31 `rendered_reference` | Replace with FakeSoulXRenderer-based service; remove import. |
| `backend/tests/test_seed_premade_phrases.py` | L95 `SynthesisDependencyError("Kokoro unavailable")`; stubs/insert assertions | Change fixture message to SoulX wording (e.g. `"SoulX sidecar unavailable"`); update stub/insert assertions for persisted `synthesis_engine="soulx"` and `soulx_prompt_id` if `_insert_phrase` payload changes. |
| `backend/tests/test_soulx_renderer.py` | L59-65 `_service` passes `tts=object()` and `engine="soulx"` | Remove `tts` and `engine` arguments after constructor simplification; keep `stress_service` and `renderer`. All tests remain CI-safe with `FakeSoulXRenderer` / stubbed HTTP. |
| `backend/tests/test_soulx_score.py` | — | Keep unchanged; verifies SoulX score/metadata builder. |
| `backend/tests/test_comfortable_pitch.py`, `test_calibrations_api.py` | — | Verify unchanged; `VocalCalibration.kokoro_voice` removal should not affect existing assertions. Optionally assert calibration responses/logs no longer carry `kokoro_voice`. |
| `backend/tests/test_audio_utils.py` | — | Keep unchanged; resampling/WAV helpers are used by SoulX and evaluation. |

CI must remain free of GPU, network, and real Kokoro model downloads. Use `FakeSoulXRenderer` or
stubbed HTTP (`_FakeResponse` in `test_soulx_renderer.py`) for all tests.

## 8. Documentation cleanup

| File | Current Kokoro/Praat references | Action |
|---|---|---|
| `README.md` | Overview L6, tree L32 (`preview_kokoro_intoned.py`), prerequisite L72, env table L95-100, migrations L107, test note L127, seed/preview L132-149, API internals L263-264, implementation/architecture L270-313 | Update overview/prerequisites to SoulX-Singer GPU sidecar as sole renderer; remove `preview_kokoro_intoned.py` from tree and remove the Kokoro preview section; replace env table rows with retained `SOULX_*`/Supabase variables and remove Kokoro/engine/fallback vars; add new drop migration to migration list; update seed instructions to require SoulX sidecar; replace architecture sections with the preserved SoulX flow and error mapping; remove `KokoroTts`/voice/legato-Praat documentation. State that `praat-parselmouth` remains for verification/analysis, not synthesis. |
| `docs/improvement.md` | Title L1/L3 and 20 references framing Kokoro+Praat as current; 90+ lines of Kokoro/Praat optimization proposals | Mark as historical/superseded with a top banner pointing to SoulX-Singer docs, or remove from active docs. Do not follow its Kokoro/Praat recommendations; update README links so it is not presented as current runtime guidance. |
| `docs/soul-singerX.md` | Proposal framing L3, comparisons L34-44, env table L111-121, preview/tests L130, L219-221, L241, L260, deploy env L435-444, emergency revert L457, etc. | Update from proposal/default-Kokoro Phase 1-2 state to implemented SoulX-only state. Remove `MIT_SYNTHESIS_ENGINE=kokoro`/`SOULX_FALLBACK_TO_KOKORO` from env tables/snippets; remove the "Kokoro remains fallback" emergency revert and state that sidecar downtime returns 503 `SYNTHESIS_UNAVAILABLE`; keep SoulX metadata, renderer, score, and sidecar setup sections. |
| `docs/mit_intoned_speech_pipeline_architecture.md` | Comparison with "Current: Kokoro-82M + Praat" L3, L7-18; diagram branches fallback/Kokoro L47-51 | Rewrite the architecture diagram for SoulX-only flow and mark the Kokoro+Praat comparison/no-chaining discussion as historical rationale if retained. |
| `docs/f0-calibration-req.md` | Praat retarget references L20/L26, preview Kokoro reference L121, retarget implementation details L155/L180-181 | Keep calibration requirements, formulas, and F0 range constraints. Update implementation references to the SoulX metadata path and shared verifier; remove `preview_kokoro_intoned.py` and `render_retargeted_syllable`/Praat retarget instructions. |
| `docs/alternatives.md` | 10 references treating Kokoro-82M + Praat as current baseline and recommending Kokoro+Praat improvements (L3, L38, L60-69, L75, etc.) | Mark as comparative/historical research; relabel Kokoro+Praat as legacy/superseded and remove active recommendations to implement Kokoro+Praat improvements on this codebase. Keep alternatives comparison if useful. |
| `.agents/skills/soulxsinger-req/SKILL.md` | Description L3; principles L17-19 (`BaseTts` rule); architecture table L32; normalization L60; env L77/L83; tests L100; emergency revert L112 | Update skill to SoulX-only operation: remove Kokoro/Praat fallback guidance and `BaseTts` implementation seam (use `IntonedRenderer` in the SoulX path); remove `MIT_SYNTHESIS_ENGINE`/`SOULX_FALLBACK_TO_KOKORO`; update test guidance and replace emergency revert with sidecar-restart/503 behavior. Keep sidecar isolation (`soulx_service/` separate Python 3.10 GPU env) and SoulX validation guidance. |
| `soulx_service/README.md` | `MIT_SYNTHESIS_ENGINE=soulx` L176/L249, `SOULX_FALLBACK_TO_KOKORO=false` L255, emergency Kokoro revert L265 | Update documentation only; keep sidecar code/requirements/`.venv` untouched. Remove engine/fallback env lines and replace revert text with SoulX-only operation and 503 behavior when the sidecar is down. |
| `.gitignore` | L46 comment "generated Kokoro TTS smoke/preview output" | Reword to "generated intoned-synthesis preview/test output"; keep patterns `baseline_mit_*.wav` and `backend/tests/*.wav` if SoulX preview/tests still generate them. |
| `postman/collections/MIT Prototype API/.resources/definition.yaml` | L2 description "local Kokoro + Praat intoned phrase synthesis" | Change description to SoulX-Singer intoned phrase synthesis (plus phrase/session/attempt endpoints). |
| `docs/kokoro-clean-up.md` | This plan | Keep as the cleanup record/specification; update checkboxes/status after implementation if desired. |

## 9. Verification that SoulX-Singer remains functional

### 9.1 Architectural checks

After the cleanup, confirm the only synthesis path is:

```text
POST /api/v1/phrases
  -> IntonedSynthesisService.synthesize(stress_service + renderer)
  -> build_soulx_metadata(plan, targets, bpm)
  -> get_intoned_renderer().render(...)       # FakeSoulXRenderer in tests; HTTP sidecar in prod
  -> resample_to_sample_rate(24 kHz -> 16 kHz)
  -> fit_exact_beats(..., fade_ms=10)
  -> normalize_loudness(...)
  -> verify_rendered_phrase(...)              # shared F0/timing/coverage gate
  -> encode_wav_bytes(...)
  -> upload_intoned_audio(...)
  -> insert phrase with synthesis_engine='soulx', soulx_prompt_id=<resolved>
```

Verify these invariants:

- `backend/app/services/soulx_singer/renderer.py`, `score.py`, `phonemes.py` are unchanged.
- `backend/app/services/intoned_synthesis/intoned_synthesis.py` still contains and calls:
  `_resolve_soulx_prompt_id`, `_render_soulx_samples`, `fit_exact_beats`,
  `normalize_loudness`, `verify_rendered_phrase`, `_verify_f0`, and `upload_intoned_audio`.
- `backend/app/services/create_sentence/audio_utils.py` still provides
  `resample_to_sample_rate` and `encode_wav_bytes`.
- `phrases.py` still stores `synthesis_engine='soulx'` and `soulx_prompt_id`, and rejects cache
  reuse of legacy `'kokoro'` rows.
- Error mapping: fake renderer `SoulXDependencyError` -> API 503 `SYNTHESIS_UNAVAILABLE` with
  no DB row/upload; fake renderer `SoulXRenderError` -> API 500 `SYNTHESIS_FAILED`.
- `seed_premade_phrases.py` inserts `synthesis_engine='soulx'` and `soulx_prompt_id`, so rows
  created by the seed script are reusable by SoulX requests.

### 9.2 Static audit

```powershell
# No Kokoro runtime imports/config in app, requirements, or env example:
git grep -in "kokoro" -- backend/app backend/requirements.txt backend/.env.example
git grep -n "tts_base\|SyntheticTts\|KokoroTts\|get_base_tts\|TtsUnavailableError\|SOULX_FALLBACK_TO_KOKORO\|MIT_SYNTHESIS_ENGINE" -- backend/app backend/tests backend/.env.example

# Tests should contain Kokoro only in the intentional legacy-isolation regression
# test (function name + seeded "synthesis_engine": "kokoro" row in test_phrases_api.py).
git grep -in "kokoro" -- backend/tests

# Remaining Kokoro references across the repo should be intentional historical
# migrations/docs/legacy test data only.
git grep -in "kokoro" -- .
```

### 9.3 Test and dependency commands

```powershell
# SoulX-focused unit/API tests (CI-safe; no GPU/network):
backend\.venv\Scripts\python.exe -m pytest backend/tests/test_soulx_score.py backend/tests/test_soulx_renderer.py backend/tests/test_intoned_synthesis.py backend/tests/test_phrases_api.py

# Migrated service users and full suite:
backend\.venv\Scripts\python.exe -m pytest backend/tests/test_attempts.py backend/tests/test_evaluation.py backend/tests/test_pronunciation.py backend/tests/test_seed_premade_phrases.py
backend\.venv\Scripts\python.exe -m pytest

# Backend venv sanity after uninstalling the 72 Kokoro-chain packages:
backend\.venv\Scripts\python.exe -m pip check
backend\.venv\Scripts\python.exe -c "import importlib.util as u; mods=('kokoro','misaki','torch','torchaudio','transformers','spacy'); print({m: bool(u.find_spec(m)) for m in mods})"
backend\.venv\Scripts\python.exe -c "import numpy, scipy, librosa, parselmouth, cmudict, g2p_en; print('SoulX/DSP dependencies OK')"
```

Expected: all tests pass; `pip check` reports no broken requirements; removed module lookups are
all `False`; retained SoulX/DSP imports succeed.

### 9.4 Optional live sidecar smoke test

When the GPU sidecar is available:

- Start `soulx_service` and wait for `/health` with `model_loaded: true`.
- Run the existing preview script:
  `backend\.venv\Scripts\python.exe -m backend.app.scripts.preview_soulx_intoned --text "I want water" --bpm 55`
  (use `--fake` for a no-sidecar check; inspect `python -m backend.app.scripts.preview_soulx_intoned --help`
  for the current flag set).
- Create a phrase through `POST /api/v1/phrases`; verify 201, `synthesis_engine == "soulx"`,
  non-empty `soulx_prompt_id`, valid 16 kHz mono 16-bit WAV, exact N-beat duration, and the DB
  row/upload path.
- With a legacy row containing `synthesis_engine='kokoro'` for the same text, verify a SoulX
  request creates a new row instead of returning the legacy one.
- Stop the sidecar and verify `POST /api/v1/phrases` returns 503 `SYNTHESIS_UNAVAILABLE` and
  writes no phrase row or storage object (no automatic Kokoro fallback).

## 10. Suggested execution order

1. Add the new migration dropping `vocal_calibrations.kokoro_voice`; leave historical migrations
   and legacy phrase rows untouched.
2. Simplify `intoned_synthesis.py` to the SoulX-only service; remove Kokoro/Praat helpers,
   constants, fallback branches, and `tts_base` imports.
3. Update `phrases.py`, `seed_premade_phrases.py`, `preview_soulx_intoned.py`,
   `calibrations.py`, `comfortable_pitch.py`, `repository.py`, `schemas.py`, and
   `core/constants.py`.
4. Update/delete tests and `conftest.py`; run targeted SoulX/API tests, then the full suite.
5. Delete `backend/app/services/tts_base/`, `preview_kokoro_intoned.py`, and
   `test_tts_base.py`; remove Kokoro variables from `.env.example`/local `.env`.
6. Edit `backend/requirements.txt`, uninstall the 72 packages from `backend/.venv`, then run
   `pip check`, import checks, and the full test suite.
7. Update documentation and comments; run the `git grep` audits and confirm only intentional
   historical references remain.
8. Run the optional live sidecar smoke test if a GPU/SoulX environment is available.

Key regression traps to avoid:

- Do not remove `LEGATO_FILL_RATIO` (used by `soulx_singer/score.py`).
- Do not uninstall `soundfile` from the backend venv (`librosa` requires it).
- Do not remove `praat-parselmouth`, `cmudict`, `g2p-en`, `librosa`, `scipy`, or `numpy`.
- Do not remove `phrases.synthesis_engine` or `phrases.soulx_prompt_id`, and do not backfill
  legacy `'kokoro'` rows to `'soulx'`.
- Do not modify `soulx_service/` code, requirements, or `.venv`.
- Do not delete historical migration `20261221000000_legato_bpm_kokoro_voice.sql` because it also
  changes the `phrases.bpm` constraint.
