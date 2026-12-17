-- ============================================================================
-- MIT prototype schema
-- Migration: 20261208000000_mit_prototype.sql
--
-- STATUS: NOT APPLIED. Schema SQL only. Validate on a disposable local
-- PostgreSQL / Supabase instance. Do not run supabase reset/db push against a
-- real project from this task.
--
-- Source contract: new-REQUIREMENTS.md v2.0.0 + docs/mit-api-contract.md
-- ============================================================================

BEGIN;

-- Supabase normally provides pgcrypto; PostgreSQL 13+ also has
-- gen_random_uuid() built in. This keeps disposable local validation simple.
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- --------------------------------------------------------------------------
-- 1. phrases
-- --------------------------------------------------------------------------
CREATE TABLE public.phrases (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    text TEXT NOT NULL,
    question_prompt TEXT NOT NULL,             -- API accepts optional prompt; backend supplies non-null default
    bpm INTEGER NOT NULL DEFAULT 55 CHECK (bpm = 55),  -- prototype: fixed 55 BPM
    syllables JSONB NOT NULL DEFAULT '[]'::jsonb,
        -- elements: { "text": string, "stress": "low"|"high", "onset_ms": number }
    syllable_onsets_ms JSONB NOT NULL DEFAULT '[]'::jsonb,
        -- requirement name; per-syllable onset_ms may duplicate these values
    reference_audio_path TEXT,                 -- private `phrases` bucket object path
        -- generated path: {phrase_id}/ref_55bpm.wav
    reference_f0_hz JSONB NOT NULL DEFAULT '[]'::jsonb,
        -- one target F0 per syllable; values are F_LOW_HZ (130.8) or F_HIGH_HZ (155.6)
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT phrases_syllables_is_array CHECK (jsonb_typeof(syllables) = 'array'),
    CONSTRAINT phrases_syllable_onsets_is_array CHECK (jsonb_typeof(syllable_onsets_ms) = 'array'),
    CONSTRAINT phrases_reference_f0_is_array CHECK (jsonb_typeof(reference_f0_hz) = 'array')
);

COMMENT ON TABLE public.phrases IS 'Therapeutic phrases plus generated 55 BPM two-note intoned-reference metadata.';
COMMENT ON COLUMN public.phrases.bpm IS 'Prototype check requires bpm = 55; default remains 55.';
COMMENT ON COLUMN public.phrases.syllables IS 'JSONB array of {text, stress: low|high, onset_ms}; onset_ms duplicates syllable_onsets_ms.';
COMMENT ON COLUMN public.phrases.syllable_onsets_ms IS 'JSONB array of per-syllable onsets in ms; normally one per syllable, syllable n at n * 1090.9 ms.';
COMMENT ON COLUMN public.phrases.reference_audio_path IS 'Private Supabase Storage object path in bucket `phrases`, or null until synthesis completes.';
COMMENT ON COLUMN public.phrases.reference_f0_hz IS 'JSONB array of target F0 Hz per syllable; low=130.8, high=155.6.';
COMMENT ON COLUMN public.phrases.question_prompt IS 'Required Phase 5 prompt. Backend supplies a non-null default when PhraseCreate.question_prompt is omitted.';

-- --------------------------------------------------------------------------
-- 2. therapy_sessions
-- --------------------------------------------------------------------------
CREATE TABLE public.therapy_sessions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    phrase_id UUID NOT NULL REFERENCES public.phrases(id) ON DELETE CASCADE,
    current_phase INTEGER NOT NULL DEFAULT 1 CHECK (current_phase BETWEEN 1 AND 5),
    status TEXT NOT NULL DEFAULT 'in_progress' CHECK (status IN ('in_progress', 'completed')),
    final_pronunciation_score REAL,            -- 0-100, arithmetic mean over available Phase 3/4/5 scores
    final_prosody_score REAL,                  -- 0-100, arithmetic mean over available Phase 3/4/5 scores
    final_pitch_score REAL,                    -- 0-100, arithmetic mean over available Phase 3/4 scores only
    next_steps_comment TEXT,                   -- deterministic hardcoded next-steps comment when complete
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ,

    CONSTRAINT therapy_sessions_final_pronunciation_range CHECK (
        final_pronunciation_score IS NULL OR final_pronunciation_score BETWEEN 0 AND 100
    ),
    CONSTRAINT therapy_sessions_final_prosody_range CHECK (
        final_prosody_score IS NULL OR final_prosody_score BETWEEN 0 AND 100
    ),
    CONSTRAINT therapy_sessions_final_pitch_range CHECK (
        final_pitch_score IS NULL OR final_pitch_score BETWEEN 0 AND 100
    )
);

COMMENT ON TABLE public.therapy_sessions IS 'One no-auth prototype therapy session for a selected phrase.';
COMMENT ON COLUMN public.therapy_sessions.final_pronunciation_score IS 'Session summary pronunciation clarity; null when no available Phase 3/4/5 scores.';
COMMENT ON COLUMN public.therapy_sessions.final_prosody_score IS 'Session summary prosodic rhythm; null when no available Phase 3/4/5 scores.';
COMMENT ON COLUMN public.therapy_sessions.final_pitch_score IS 'Session summary melodic pitch; Phase 3 + 4 only; Phase 5 pitch exempt/null/not gated.';

CREATE INDEX therapy_sessions_phrase_id_idx ON public.therapy_sessions(phrase_id);
CREATE INDEX therapy_sessions_status_idx ON public.therapy_sessions(status);

-- --------------------------------------------------------------------------
-- 3. phase_attempts
-- --------------------------------------------------------------------------
CREATE TABLE public.phase_attempts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id UUID NOT NULL REFERENCES public.therapy_sessions(id) ON DELETE CASCADE,
    phase_number INTEGER NOT NULL CHECK (phase_number BETWEEN 1 AND 5),
    attempt_number INTEGER NOT NULL DEFAULT 1 CHECK (attempt_number > 0),
    recording_path TEXT,                       -- private `recordings` bucket object path (Phases 3-5)
        -- generated path: {session_id}/phase_{phase_number}_attempt_{n}.wav
    tap_timestamps_ms JSONB,                   -- monotonic tap timestamps relative to phase T0
        -- JSONB array of milliseconds; supplied as AttemptMetadata.tap_timestamps_ms
    evaluation_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (evaluation_status IN ('pending', 'processing', 'completed', 'failed')),
    pronunciation_score REAL,                  -- 0-100; Phases 3-5 when evaluated; null otherwise
    prosody_score REAL,                        -- 0-100; Phases 3-5 when evaluated; null otherwise
    pitch_score REAL,                          -- 0-100; Phases 3-4 only; Phase 5 remains null/not gated
    passed BOOLEAN NOT NULL DEFAULT FALSE,
    overridden BOOLEAN NOT NULL DEFAULT FALSE, -- explicit Skip / Override; does not invent scores
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    -- Shared contract includes optional evaluation error fields.
    error_code TEXT,                           -- machine-readable failure code when evaluation_status='failed'
    error_message TEXT,                        -- human-readable failure detail; no invented scores

    -- Trim metadata supplied with AttemptMetadata; nullable for legacy/prototype rows.
    active_start_ms REAL,                      -- trim offset in uploaded recording
    active_end_ms REAL,                        -- trim end in uploaded recording
    recording_filename TEXT,                   -- original client filename, if supplied
    recording_content_type TEXT,               -- original client content type, if supplied

    CONSTRAINT phase_attempts_tap_timestamps_is_array CHECK (
        tap_timestamps_ms IS NULL OR jsonb_typeof(tap_timestamps_ms) = 'array'
    ),
    CONSTRAINT phase_attempts_pronunciation_range CHECK (
        pronunciation_score IS NULL OR pronunciation_score BETWEEN 0 AND 100
    ),
    CONSTRAINT phase_attempts_prosody_range CHECK (
        prosody_score IS NULL OR prosody_score BETWEEN 0 AND 100
    ),
    CONSTRAINT phase_attempts_pitch_range CHECK (
        pitch_score IS NULL OR pitch_score BETWEEN 0 AND 100
    ),
    CONSTRAINT phase_attempts_pitch_score_phase CHECK (
        pitch_score IS NULL OR phase_number IN (3, 4)
    ),
    CONSTRAINT phase_attempts_active_start_nonnegative CHECK (
        active_start_ms IS NULL OR active_start_ms >= 0
    ),
    CONSTRAINT phase_attempts_active_end_nonnegative CHECK (
        active_end_ms IS NULL OR active_end_ms >= 0
    ),
    CONSTRAINT phase_attempts_active_window_order CHECK (
        active_start_ms IS NULL OR active_end_ms IS NULL OR active_end_ms >= active_start_ms
    ),
    -- Recommended prototype contract: attempt numbering is per phase.
    CONSTRAINT phase_attempts_session_phase_attempt_unique UNIQUE (
        session_id, phase_number, attempt_number
    )
);

COMMENT ON TABLE public.phase_attempts IS 'Individual Phase 1-5 attempts; scored recordings are Phases 3-5. Evaluation failures use evaluation_status=failed and leave scores null.';
COMMENT ON COLUMN public.phase_attempts.attempt_number IS 'Per-phase attempt number; UNIQUE(session_id, phase_number, attempt_number).';
COMMENT ON COLUMN public.phase_attempts.recording_path IS 'Private Supabase Storage object path in `recordings`; normalized target is 16 kHz mono 16-bit PCM WAV.';
COMMENT ON COLUMN public.phase_attempts.pitch_score IS 'Only Phases 3 and 4; Phase 5 pitch exempt/null/not gated; Phase 5 pitch cannot affect final pitch accuracy.';
COMMENT ON COLUMN public.phase_attempts.overridden IS 'Skip / Override marks passed=true, overridden=true; it does not fabricate evaluation scores.';
COMMENT ON COLUMN public.phase_attempts.error_code IS 'Machine-readable evaluation error code when evaluation_status=failed.';
COMMENT ON COLUMN public.phase_attempts.error_message IS 'Evaluation error message when evaluation_status=failed.';
COMMENT ON COLUMN public.phase_attempts.active_start_ms IS 'AttemptMetadata.active_start_ms; trim offset in uploaded recording.';
COMMENT ON COLUMN public.phase_attempts.active_end_ms IS 'AttemptMetadata.active_end_ms; trim end in uploaded recording.';
COMMENT ON COLUMN public.phase_attempts.recording_filename IS 'AttemptMetadata.recording_filename original client filename, if supplied.';
COMMENT ON COLUMN public.phase_attempts.recording_content_type IS 'AttemptMetadata.recording_content_type original client content type, if supplied.';

CREATE INDEX phase_attempts_session_id_phase_number_idx
    ON public.phase_attempts(session_id, phase_number);
CREATE INDEX phase_attempts_session_id_idx
    ON public.phase_attempts(session_id);
CREATE INDEX phase_attempts_evaluation_status_idx
    ON public.phase_attempts(evaluation_status);
CREATE INDEX phase_attempts_status_idx
    ON public.phase_attempts(evaluation_status);  -- requirement-named status index

-- --------------------------------------------------------------------------
-- RLS / prototype policy
-- --------------------------------------------------------------------------
-- Prototype no-auth is not public production access. FastAPI uses server-side
-- SUPABASE_SERVICE_ROLE_KEY; service role can read/write. No anonymous writes.
ALTER TABLE public.phrases ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.therapy_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.phase_attempts ENABLE ROW LEVEL SECURITY;

-- Optional prototype read path for the phrase list. If direct Supabase reads
-- are required, permit SELECT on phrases only. No anonymous INSERT / UPDATE /
-- DELETE policies are created. Review + tighten before production.
CREATE POLICY phrases_anon_select
    ON public.phrases
    FOR SELECT
    TO anon
    USING (true);

-- RLS policies do not replace table privileges. Grant read only on phrases;
-- explicitly revoke anonymous mutations and all anonymous session/attempt access.
REVOKE ALL ON public.phrases FROM anon;
GRANT SELECT ON public.phrases TO anon;
REVOKE ALL ON public.therapy_sessions FROM anon;
REVOKE ALL ON public.phase_attempts FROM anon;
GRANT USAGE ON SCHEMA public TO anon;

-- No anon/authenticated policies are created for therapy_sessions,
-- phase_attempts, or storage.objects. All generated phrase writes, session
-- creation, attempt recording, evaluation updates, session summary updates,
-- and Storage object writes go through FastAPI with server-side credentials.

-- --------------------------------------------------------------------------
-- Supabase Storage buckets (private/prototype)
-- --------------------------------------------------------------------------
INSERT INTO storage.buckets (id, name, public)
VALUES
    ('phrases', 'phrases', FALSE),
    ('recordings', 'recordings', FALSE)
ON CONFLICT (id) DO UPDATE
SET name = EXCLUDED.name,
    public = FALSE;

COMMIT;
