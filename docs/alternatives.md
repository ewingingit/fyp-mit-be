# Alternative Intoned Sentence Generation Technologies & Roadmap (Comparative / Historical Research)

> **Comparative / historical research only — not an active implementation plan.** This document records the evaluation of candidate synthesis technologies that led to the current design. **SoulX-Singer (GPU sidecar) is now the sole renderer** in this codebase; see [soul-singerX.md](soul-singerX.md) and [mit_intoned_speech_pipeline_architecture.md](mit_intoned_speech_pipeline_architecture.md). The former **Kokoro-82M + `praat-parselmouth`** pipeline is **legacy/superseded and removed**; do not implement Kokoro+Praat improvements on this codebase. When the SoulX sidecar is down, the API returns `503 SYNTHESIS_UNAVAILABLE` with no fallback.

## 1. Selection Criteria (MIT Clinical & Engineering Needs)

Based on lessons learned from trying **DiffSinger / OpenUTAU** (excessive per-voicebank setup, poor open-source voicebank quality), any replacement had to satisfy:

1. **Dynamic per-user F0 control**: Each syllable's pitch must accurately track arbitrary calibrated `PitchTargets(low_hz, high_hz)` across `[65, 330]` Hz (and up to ~`392.4` Hz high note).
2. **Low/zero voice setup**: No hours-long voicebank recording, manual phoneme labeling, or per-speaker fine-tuning.
3. **Clear pronunciation & natural sing-speaking**: Smooth, **strict legato** (90–95% beat-fill) singing-speech that sounds like a warm MIT clinician rather than a flat vocoder or pop singer with heavy vibrato.
4. **Adjustable tempo / BPM**: Controllable note/syllable durations (default `55` BPM / `1090.9` ms per beat, scaling to user-adjustable BPMs).
5. **Control paradigm**: Explicit **per-syllable / note-level control** (not purely vague text prompts that drift off pitch or rhythm).

---

## 2. Control Paradigm Overview

Understanding *how* F0 controls each syllable is the most important differentiator:

| Paradigm | How F0 & Duration Are Controlled | Precision | Naturalness | Examples |
| :--- | :--- | :--- | :--- | :--- |
| **Post-hoc DSP retargeting** (legacy, removed) | Generate normal speech, slice syllables, stretch & flatten F0 externally. | High (exact Hz target), brittle alignment | Low–Medium (vocoder/PSOLA artifacts) | Former Kokoro + Praat / WORLD |
| **Explicit Acoustic TTS ($F_0$ + duration arrays)** | Model takes phoneme tokens + per-phoneme **duration** & **frame-level $F_0$ tensor** directly inside synthesis. | High (exact Hz & ms per syllable) | Medium–High (neural vocoder renders target pitch natively) | NVIDIA NeMo **FastPitch** + HiFi-GAN |
| **Zero-Shot SVS (Score / MIDI or $F_0$)** | Trained on singing data; takes **lyrics + MIDI notes/durations (or $F_0$ contour)** + short reference clip (3–10 s). | Very High (true sung notes & exact BPM timing) | **Highest** (designed for legato singing, smooth transitions) | **SoulX-Singer** (implemented), **TCSinger 2**, **CoMelSinger** |
| **Zero-Shot SVC (Speech/Humming → Singing)** | Drive melody with a clean synthetic/guide vocal + target F0 contour; convert timbre to any clean voice clip. | High (locks to guide F0 & timing) | High (decouples melody control from voice naturalness) | **Seed-VC**, **Vevo** |
| **Cloud SSML Prosody / Singing** | XML markup (`<prosody pitch="..." contour="...">`) or specialized singing tags via API. | Low–Medium (often quantized/ignored or clumsy per syllable) | Medium–High (natural voices, weak clinical pitch precision) | **Azure AI Speech** |
| **Prompt-only Generative TTS / Song** | Natural-language instructions (e.g., *"sing slowly on C3 and Eb3"*). | **Very Low** (cannot guarantee Hz or BPM) | Very High (expressive, unpredictable) | **ElevenLabs**, **Google Gemini-TTS** |

---

## 3. Detailed Comparison Matrix

### A. Local-Hosted / Open-Source Options

| Technology | Deployment & Cost | How F0 Controls Each Syllable | Generation Mode | Sing-Speaking Naturalness | Setup Pain (vs. OpenUTAU) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Kokoro-82M + Praat** *(legacy baseline — superseded/removed)* | **CPU** (free, offline, fast). | Former post-hoc Praat `PitchTier` overwrite on sliced syllables. | Former programmatic per-syllable (after slicing). | Low–Medium (legato fixes improved it but DSP artifacts remained). | Minimal (was already deployed). | **Legacy; removed from this codebase.** See historical [improvement.md](improvement.md). |
| **NVIDIA NeMo FastPitch + HiFi-GAN** | **CPU (slow) or small GPU** (free, open-source). | Native **frame/phoneme-level $F_0$ vector** and **duration array** passed straight into spectrogram generation. | **Programmatic per-phoneme / per-syllable** — zero audio slicing needed. | Medium–High (cleaner than post-hoc pitch shifting because vocoder generates speech at target pitch natively; still speech-trained, so extreme slow legato notes may sound slightly flat/synthetic). | Low–Medium (pretrained checkpoints, no voicebank needed; heavier NeMo dependency footprint). | **Historically evaluated CPU/light-GPU alternative; not implemented.** |
| **SoulX-Singer** (`Soul-AILab/SoulX-Singer`, Apache 2.0) | **GPU required** (~8–12+ GB VRAM; serverless GPU e.g. Modal/RunPod cents per minute, or dedicated GPU). | Dual mode: **Score-conditioned (MIDI note + duration + lyric)** OR **melody-conditioned ($F_0$ contour)** extracted from audio/synthetic guide. | **Programmatic per-syllable MIDI JSON** (exact note Hz, exact BPM onset/duration) + 3–10 s reference voice prompt (zero-shot). | **Very High** — trained on 42,000+ hrs of singing data; smooth legato, natural vowel sustain, clear English/Mandarin/Cantonese enunciation. | **Low** compared to OpenUTAU (no voicebank training; just supply 1 clean 5–10 s therapist voice clip). Higher ops/infra setup (CUDA + GPU serving). | **Implemented — current sole renderer** (localhost GPU sidecar, melody mode). |
| **TCSinger 2** (`AaronZ345/TCSinger2`, research code) | **GPU required** (~8–12+ GB VRAM). | Flow-matching transformer with **$F_0$ supervision** and Blurred Boundary Content (BBC) encoder for smooth phoneme-to-note transitions. | Programmatic notes/lyrics + style/reference audio prompt. | High (designed specifically for smooth transitions and zero-shot style control). | Medium (academic repo, less production tooling than SoulX-Singer). | Research alternative; not implemented. |
| **Seed-VC** (`Plachtaa/seed-vc`) | **GPU recommended** (~8+ GB VRAM; real-time capable on GPU). | **Singing Voice Conversion (SVC)**: preserves exact $F_0$ contour and timing of a *source guide audio* (e.g., a legacy improved Kokoro+Praat guide) while transferring timbre to a 1–30 s reference voice. | Hybrid: generate exact-BPM, exact-F0 guide audio first → pass through Seed-VC to heal vocoder artifacts and unify timbre. | High — effectively removes legacy Praat metallic/robotic artifacts while keeping **exact guide pitch & timing**. | Low (clean Hugging Face/GitHub setup, no voicebank training). | **Historical pragmatic bridge idea** considered for the legacy guide pipeline; not implemented here. |
| **CoMelSinger / Vevo** | **GPU required** (~8–12+ GB VRAM). | Zero-shot discrete-token/disentangled $F_0$ + timbre control (prevents reference pitch leakage). | Lyrics + melody/MIDI or reference singing clip. | High (academic research frontier). | Medium–High (research-grade repos, evolving APIs). | Worth monitoring; not implemented. |

### B. Cloud / Commercial API Options

| Technology | Approx. Cost | How F0 Controls Each Syllable | Generation Mode | Sing-Speaking Naturalness | Limitations for MIT | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Microsoft Azure AI Speech (SSML)** | Free tier: 0.5M chars/mo Neural. Paid: **~$16 / 1M chars** (Standard ~$4/1M). | SSML `<prosody pitch="+XXHz" contour="...">` + optional singing voices/tags. | Declarative XML/SSML per word/phoneme. | Medium–High for speech; rigid/clumsy for sustained slow MIT legato singing. | Exact Hz targets and strict equal-beat legato timing (`55` BPM) are difficult to guarantee reliably across all voices; cloud vendor lock-in. | Most viable *traditional* cloud TTS API for prosody control, but weaker than SVS for exact clinical note accuracy; not adopted. |
| **Google Cloud TTS / Gemini-TTS** | WaveNet/Neural2: **~$4–$16 / 1M chars**; Gemini-TTS token-billed. | Basic SSML `<prosody>` (Neural2/WaveNet); prompt steering (Gemini-TTS). | SSML (limited contour points) or text prompt. | High for speech; poor for explicit sustained notes. | No per-syllable musical note/MIDI API; cannot guarantee exact calibrated `low_hz`/`high_hz` or BPM grid. | **Not recommended / not adopted.** |
| **ElevenLabs (v4 / Speech-to-Speech)** | Creator ~$11–$22/mo+; API **~$0.04–$0.09 / 1K chars** (~$40–$90 / 1M chars equivalent). | **Prompt/audio-tag steering** for TTS; or **Speech-to-Speech (S2S)** timbre conversion from an input guide audio. | Prompt-based (TTS) OR audio-guide conversion (S2S). | **Very High** voice realism. | TTS cannot accept MIDI/exact Hz per syllable. S2S works *conceptually* like Seed-VC (cloud version), but pitch-preservation fidelity and latency/cost per phrase are unverified. | **No** for pure text-to-intoned TTS; not adopted. |

> **Note on "DiffSinger / OpenUTAU"**: Both require high-effort voicebank creation or hunting for scarce, inconsistent open-source English voicebanks. **Zero-shot SVS (SoulX-Singer)** and **explicit-F0 TTS (FastPitch)** eliminate that bottleneck completely because you only need a single clean 5–10 s reference voice clip (for zero-shot SVS/SVC) or a standard pretrained checkpoint (for FastPitch).

---

## 4. Historical Evaluation & Migration Roadmap (Superseded)

### Stage 1 — Stabilize & Establish a Baseline (Historical, Not Active)
- At the time, the plan was to implement the P0/P1 improvements in [improvement.md](improvement.md) on **Kokoro-82M + Praat** (legato vowel stretching to 90–95% of beat, voice selection by calibrated F0, shaped `PitchTier`, anti-aliased resampling, parameterized `bpm`).
- **Outcome**: That pipeline was superseded and removed. The optimizations are retained only as historical analysis; do not implement them on this codebase.

### Stage 2 — Head-to-Head Prototype Bake-Off (Historical, Superseded)
At the time, the plan was to keep the `SyllableStressService` + `PitchTargets(low_hz, high_hz)` + `bpm` planner unchanged and only swap the audio renderer backend via a candidate `IntonedRenderer` protocol, testing the same 10 phrases across low (`100` Hz), mid (`130.8` Hz), and high (`240` Hz) calibrations and `45 / 55 / 75` BPM:

1. **Candidate A (CPU/Light-GPU, Exact F0 TTS)**: **NVIDIA NeMo FastPitch + HiFi-GAN** — evaluated whether explicit duration + $F_0$ arrays give cleaner vowels than legacy Kokoro+Praat at `1.0` s per syllable / 55 BPM. Not adopted.
2. **Candidate B (GPU, Hybrid Timbre Healer)**: **Improved Kokoro+Praat → Seed-VC** — evaluated whether Seed-VC eliminates legacy Praat robotic/metallic artifacts while keeping ±50 cents pitch lock and exact BPM alignment. Not adopted; the legacy Kokoro+Praat path was removed.
3. **Candidate C (GPU, True Zero-Shot SVS)**: **SoulX-Singer** — fed the `(syllable_text, target_hz, onset_ms, duration_ms)` plan into SoulX-Singer with clean 5–10 s clinician voice prompts (no voicebank training). **Selected and implemented** as the sole renderer (melody mode on a localhost GPU sidecar).

### Stage 3 — Production Integration Strategy (Historical Outcome)
- **Chosen path (implemented)**: **SoulX-Singer only** on a localhost GPU sidecar (Python 3.10 + CUDA, model loaded once at startup). The CPU-only backend keeps generating the deterministic score plan (`syllables`, `onsets_ms`, `target_hz`, `bpm`) and builds SoulX metadata (`services/soulx_singer/score.py`, `phonemes.py`), then delegates waveform rendering to the sidecar via `HttpSoulXRenderer` / `IntonedRenderer`.
- Render output is verified by the shared `verify_rendered_phrase()` gate, resampled to 16 kHz mono 16-bit PCM, and cached in Supabase Storage keyed by text/bpm/calibration/targets/prompt/engine/`soulx_prompt_id`; pre-generated starter phrases (`"I want water"`, `"Sleepy"`) give zero synthesis latency on repeat playback.
- The former CPU-only **Kokoro-82M + Praat** fallback option was rejected and its synthesis path removed. Sidecar downtime returns `503 SYNTHESIS_UNAVAILABLE`; there is no fallback renderer.
- **Cost sanity check (historical research note)**: Serverless GPU usage for short 3–8 second MIT phrases is typically fractions of a cent per generated phrase once cached, far cheaper and more pitch-accurate than per-character cloud TTS APIs like ElevenLabs.
