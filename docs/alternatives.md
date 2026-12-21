# Alternative Intoned Sentence Generation Technologies & Roadmap

This document compares local-hosted and cloud API alternatives to the current `Kokoro-82M` + `praat-parselmouth` pipeline (see [improvement.md](file:///c:/Users/User/Coding%20Projects/MITApp-be/docs/improvement.md) for in-place fixes).

## 1. Selection Criteria (MIT Clinical & Engineering Needs)

Based on lessons learned from trying **DiffSinger / OpenUTAU** (excessive per-voicebank setup, poor open-source voicebank quality), any replacement must satisfy:

1. **Dynamic per-user F0 control**: Each syllable's pitch must accurately track arbitrary calibrated `PitchTargets(low_hz, high_hz)` across `[65, 330]` Hz (and up to ~`392.4` Hz high note).
2. **Low/zero voice setup**: No hours-long voicebank recording, manual phoneme labeling, or per-speaker fine-tuning.
3. **Clear pronunciation & natural sing-speaking**: Smooth, **strict legato** (90–95% beat-fill) singing-speech that sounds like a warm MIT clinician rather than a flat vocoder or pop singer with heavy vibrato.
4. **Adjustable tempo / BPM**: Controllable note/syllable durations (currently `55` BPM / `1090.9` ms per beat, scaling to user-adjustable BPMs later).
5. **Control paradigm**: Explicit **per-syllable / note-level control** (not purely vague text prompts that drift off pitch or rhythm).

---

## 2. Control Paradigm Overview

Understanding *how* F0 controls each syllable is the most important differentiator:

| Paradigm | How F0 & Duration Are Controlled | Precision | Naturalness | Examples |
| :--- | :--- | :--- | :--- | :--- |
| **Post-hoc DSP retargeting** (current) | Generate normal speech, slice syllables, stretch & flatten F0 externally. | High (exact Hz target), brittle alignment | Low–Medium (vocoder/PSOLA artifacts) | Kokoro + Praat / WORLD |
| **Explicit Acoustic TTS ($F_0$ + duration arrays)** | Model takes phoneme tokens + per-phoneme **duration** & **frame-level $F_0$ tensor** directly inside synthesis. | High (exact Hz & ms per syllable) | Medium–High (neural vocoder renders target pitch natively) | NVIDIA NeMo **FastPitch** + HiFi-GAN |
| **Zero-Shot SVS (Score / MIDI or $F_0$)** | Trained on singing data; takes **lyrics + MIDI notes/durations (or $F_0$ contour)** + short reference clip (3–10 s). | Very High (true sung notes & exact BPM timing) | **Highest** (designed for legato singing, smooth transitions) | **SoulX-Singer**, **TCSinger 2**, **CoMelSinger** |
| **Zero-Shot SVC (Speech/Humming → Singing)** | Drive melody with a clean synthetic/guide vocal + target F0 contour; convert timbre to any clean voice clip. | High (locks to guide F0 & timing) | High (decouples melody control from voice naturalness) | **Seed-VC**, **Vevo** |
| **Cloud SSML Prosody / Singing** | XML markup (`<prosody pitch="..." contour="...">`) or specialized singing tags via API. | Low–Medium (often quantized/ignored or clumsy per syllable) | Medium–High (natural voices, weak clinical pitch precision) | **Azure AI Speech** |
| **Prompt-only Generative TTS / Song** | Natural-language instructions (e.g., *"sing slowly on C3 and Eb3"*). | **Very Low** (cannot guarantee Hz or BPM) | Very High (expressive, unpredictable) | **ElevenLabs**, **Google Gemini-TTS** |

---

## 3. Detailed Comparison Matrix

### A. Local-Hosted / Open-Source Options

| Technology | Deployment & Cost | How F0 Controls Each Syllable | Generation Mode | Sing-Speaking Naturalness | Setup Pain (vs. OpenUTAU) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Kokoro-82M + Praat** *(baseline)* | **CPU** (free, offline, fast). | Post-hoc Praat `PitchTier` overwrite on sliced syllables. | Programmatic per-syllable (after slicing). | Low–Medium (improves significantly with legato fixes). | Minimal (already deployed). | Best zero-GPU baseline; see [improvement.md](file:///c:/Users/User/Coding%20Projects/MITApp-be/docs/improvement.md). |
| **NVIDIA NeMo FastPitch + HiFi-GAN** | **CPU (slow) or small GPU** (free, open-source). | Native **frame/phoneme-level $F_0$ vector** and **duration array** passed straight into spectrogram generation. | **Programmatic per-phoneme / per-syllable** — zero audio slicing needed. | Medium–High (cleaner than post-hoc pitch shifting because vocoder generates speech at the target pitch natively; still speech-trained, so extreme slow legato notes may sound slightly flat/synthetic). | Low–Medium (pretrained checkpoints, no voicebank needed; NeMo dependency footprint is heavier than Kokoro). | **Strongest CPU/light-GPU native-F0 TTS upgrade** if you want exact programmatic pitch without SVS complexity. |
| **SoulX-Singer** (`Soul-AILab/SoulX-Singer`, Apache 2.0) | **GPU required** (~8–12+ GB VRAM; serverless GPU e.g. Modal/RunPod cents per minute, or dedicated GPU). | Dual mode: **Score-conditioned (MIDI note + duration + lyric)** OR **melody-conditioned ($F_0$ contour)** extracted from audio/synthetic guide. | **Programmatic per-syllable MIDI JSON** (exact note Hz, exact BPM onset/duration) + 3–10 s reference voice prompt (zero-shot). | **Very High** — trained on 42,000+ hrs of singing data; smooth legato, natural vowel sustain, clear English/Mandarin/Cantonese enunciation. | **Low** compared to OpenUTAU (no voicebank training; just supply 1 clean 5–10 s therapist voice clip). Higher ops/infra setup than Kokoro (CUDA + GPU serving). | **Top overall long-term candidate** for natural, note-accurate, BPM-adjustable MIT singing-speech. |
| **TCSinger 2** (`AaronZ345/TCSinger2`, research code) | **GPU required** (~8–12+ GB VRAM). | Flow-matching transformer with **$F_0$ supervision** and Blurred Boundary Content (BBC) encoder for smooth phoneme-to-note transitions. | Programmatic notes/lyrics + style/reference audio prompt. | High (designed specifically for smooth transitions and zero-shot style control). | Medium (academic repo, less production tooling than SoulX-Singer). | Strong research alternative to watch/benchmark alongside SoulX-Singer. |
| **Seed-VC** (`Plachtaa/seed-vc`) | **GPU recommended** (~8+ GB VRAM; real-time capable on GPU). | **Singing Voice Conversion (SVC)**: preserves exact $F_0$ contour and timing of a *source guide audio* (e.g., improved Kokoro+Praat or clean synthetic guide) while transferring timbre to a 1–30 s reference voice. | Hybrid: generate exact-BPM, exact-F0 guide audio first → pass through Seed-VC to heal vocoder artifacts and unify timbre. | High — effectively removes Praat metallic/robotic artifacts while keeping **exact guide pitch & timing**. | Low (clean Hugging Face/GitHub setup, no voicebank training). | **Excellent pragmatic bridge**: keeps your existing deterministic F0/BPM planner intact while dramatically improving vocal smoothness. |
| **CoMelSinger / Vevo** | **GPU required** (~8–12+ GB VRAM). | Zero-shot discrete-token/disentangled $F_0$ + timbre control (prevents reference pitch leakage). | Lyrics + melody/MIDI or reference singing clip. | High (academic research frontier). | Medium–High (research-grade repos, evolving APIs). | Worth monitoring; less mature than SoulX-Singer / Seed-VC for production backend use. |

### B. Cloud / Commercial API Options

| Technology | Approx. Cost | How F0 Controls Each Syllable | Generation Mode | Sing-Speaking Naturalness | Limitations for MIT | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Microsoft Azure AI Speech (SSML)** | Free tier: 0.5M chars/mo Neural. Paid: **~$16 / 1M chars** (Standard ~$4/1M). | SSML `<prosody pitch="+XXHz" contour="...">` + optional singing voices/tags. | Declarative XML/SSML per word/phoneme. | Medium–High for speech; rigid/clumsy for sustained slow MIT legato singing. | Exact Hz targets and strict equal-beat legato timing (`55` BPM) are difficult to guarantee reliably across all voices; cloud vendor lock-in. | Most viable *traditional* cloud TTS API for prosody control, but still weaker than SVS/FastPitch for exact clinical note accuracy. |
| **Google Cloud TTS / Gemini-TTS** | WaveNet/Neural2: **~$4–$16 / 1M chars**; Gemini-TTS token-billed. | Basic SSML `<prosody>` (Neural2/WaveNet); prompt steering (Gemini-TTS). | SSML (limited contour points) or text prompt. | High for speech; poor for explicit sustained notes. | No per-syllable musical note/MIDI API; cannot guarantee exact calibrated `low_hz`/`high_hz` or BPM grid. | **Not recommended** for core MIT intoned synthesis. |
| **ElevenLabs (v4 / Speech-to-Speech)** | Creator ~$11–$22/mo+; API **~$0.04–$0.09 / 1K chars** (~$40–$90 / 1M chars equivalent). | **Prompt/audio-tag steering** for TTS; or **Speech-to-Speech (S2S)** timbre conversion from an input guide audio. | Prompt-based (TTS) OR audio-guide conversion (S2S). | **Very High** voice realism. | TTS cannot accept MIDI/exact Hz per syllable. S2S works *conceptually* like Seed-VC (cloud version), but verify pitch-preservation fidelity and latency/cost per phrase. | **No** for pure text-to-intoned TTS; **optional test** only as a cloud S2S enhancer on top of a deterministic guide track. |

> **Note on "DiffSinger / OpenUTAU"**: Both require high-effort voicebank creation or hunting for scarce, inconsistent open-source English voicebanks. **Zero-shot SVS (SoulX-Singer)** and **explicit-F0 TTS (FastPitch)** eliminate that bottleneck completely because you only need a single clean 5–10 s reference voice clip (for zero-shot SVS/SVC) or a standard pretrained checkpoint (for FastPitch).

---

## 4. Recommended Evaluation & Migration Roadmap

### Stage 1 — Stabilize & Establish a Baseline (Immediate, Zero Infra Change)
- Implement the P0/P1 improvements in [improvement.md](file:///c:/Users/User/Coding%20Projects/MITApp-be/docs/improvement.md) on **Kokoro-82M + Praat** (legato vowel stretching to 90–95% of beat, voice selection by calibrated F0, shaped `PitchTier`, anti-aliased resampling, parameterized `bpm`).
- Why first: Keeps CPU-only free hosting, immediately eliminates short choppy syllables, and gives you a **clean reference benchmark** (both audio and evaluation metrics) to compare alternatives against.

### Stage 2 — Head-to-Head Prototype Bake-Off (1–2 Weeks, Offline Script)
Keep your existing `SyllableStressService` + `PitchTargets(low_hz, high_hz)` + `bpm` planner unchanged — only swap the audio renderer backend behind `BaseTts` / a new `IntonedRenderer` protocol! Test the same 10 phrases across low (`100` Hz), mid (`130.8` Hz), and high (`240` Hz) calibrations and `45 / 55 / 75` BPM:

1. **Candidate A (CPU/Light-GPU, Exact F0 TTS)**: **NVIDIA NeMo FastPitch + HiFi-GAN**
   - Test whether passing explicit duration + $F_0$ arrays directly gives noticeably cleaner vowels than Kokoro+Praat when stretched to `1.0` s per syllable at 55 BPM.
2. **Candidate B (GPU, Hybrid Timbre Healer)**: **Improved Kokoro+Praat → Seed-VC**
   - Test whether running the deterministic guide audio through zero-shot Seed-VC eliminates Praat robotic/metallic artifacts while keeping `±50` cents pitch lock and exact BPM alignment.
3. **Candidate C (GPU, True Zero-Shot SVS)**: **SoulX-Singer (MIDI Score Mode)**
   - Feed your existing `(syllable_text, target_midi_or_hz, onset_ms, duration_ms)` straight into SoulX-Singer's score-conditioned mode with **one clean 5–10 s clinician voice clip** (no voicebank training!).
   - Compare naturalness, consonant crispness, strict legato continuity, pitch error (cents), and generation latency on a serverless GPU (e.g., Modal/Replicate/RunPod).

### Stage 3 — Production Integration Strategy
- **If keeping infrastructure CPU-only / \$0**: Ship **Stage 1 (Improved Kokoro + Praat)** (or FastPitch ONNX if CPU latency is acceptable).
- **If willing to run a low-cost serverless GPU worker** (recommended for best clinical realism):
  - Keep `POST /api/v1/phrases` generating the deterministic **score plan** (`syllables`, `onsets_ms`, `target_hz`, `bpm`) identically.
  - Delegate actual waveform rendering to **SoulX-Singer (score mode)** (or **Seed-VC** fallback) on a GPU worker with cold-start caching / phrase caching keyed by `(text, bpm, low_hz, high_hz, voice_id)`.
  - Pre-generate common starter phrases (e.g., `"I want water"`, `"Sleepy"`) and cache custom calibrated outputs in Supabase Storage so patients hit **zero synthesis latency** on repeat playback.
- **Cost sanity check**: Serverless GPU usage for short 3–8 second MIT phrases is typically **fractions of a cent per generated phrase** once cached, making it far cheaper and more pitch-accurate than per-character cloud TTS APIs like ElevenLabs.
