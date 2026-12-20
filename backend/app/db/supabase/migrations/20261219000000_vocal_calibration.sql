-- ============================================================================
-- Vocal calibration → calibrated intoned phrases
-- Migration: 20261219000000_vocal_calibration.sql
--
-- Adds `public.vocal_calibrations` (comfortable-pitch measurements) and the
-- nullable calibration columns on `public.phrases`.  Service-role access only
-- via FastAPI, mirroring `therapy_sessions` / `phase_attempts`.
-- ============================================================================

BEGIN;

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- --------------------------------------------------------------------------
-- 1. vocal_calibrations
-- --------------------------------------------------------------------------
CREATE TABLE public.vocal_calibrations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    vowel TEXT NOT NULL DEFAULT 'aah' CHECK (vowel IN ('aah', 'uhh')),
        -- optional metadata label; does not affect DSP
    f0_hz REAL NOT NULL CHECK (f0_hz > 0),         -- measured comfortable pitch
    low_hz REAL NOT NULL CHECK (low_hz > 0),       -- comfortable F0 as low note
    high_hz REAL NOT NULL CHECK (high_hz > 0),     -- low_hz * 2^(3/12)
    interval_semitones REAL NOT NULL DEFAULT 3.0 CHECK (interval_semitones > 0),
    voiced_ratio REAL CHECK (voiced_ratio IS NULL OR voiced_ratio BETWEEN 0 AND 1),
    stability_semitones REAL CHECK (stability_semitones IS NULL OR stability_semitones >= 0),
        -- IQR of per-frame semitone deviation from the median
    voiced_frame_count INTEGER CHECK (voiced_frame_count IS NULL OR voiced_frame_count >= 0),
    recording_duration_ms REAL CHECK (recording_duration_ms IS NULL OR recording_duration_ms >= 0),
    recording_path TEXT,                            -- {calibration_id}/vowel.wav
    extractor_version TEXT,                         -- e.g. pyin-median-iqr-v1
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT vocal_calibrations_high_above_low CHECK (high_hz > low_hz)
);

COMMENT ON TABLE public.vocal_calibrations IS
    'Comfortable-pitch calibration from a sustained vowel; low/high melody targets derived from the measured F0.';
COMMENT ON COLUMN public.vocal_calibrations.vowel IS
    'Optional metadata label (aah/uhh); does not alter DSP.';
COMMENT ON COLUMN public.vocal_calibrations.f0_hz IS
    'Measured comfortable pitch (pyin median, log-Hz robust).';
COMMENT ON COLUMN public.vocal_calibrations.low_hz IS
    'Low melody target; equals f0_hz.';
COMMENT ON COLUMN public.vocal_calibrations.high_hz IS
    'High melody target; low_hz * 2^(interval_semitones/12).';
COMMENT ON COLUMN public.vocal_calibrations.recording_path IS
    'Private Supabase Storage object path in bucket `calibrations` ({calibration_id}/vowel.wav).';

-- --------------------------------------------------------------------------
-- 2. phrases — nullable calibration columns
-- --------------------------------------------------------------------------
ALTER TABLE public.phrases
    ADD COLUMN calibration_id UUID REFERENCES public.vocal_calibrations(id) ON DELETE SET NULL,
    ADD COLUMN target_low_hz REAL,
    ADD COLUMN target_high_hz REAL;

ALTER TABLE public.phrases
    ADD CONSTRAINT phrases_calibration_targets_paired CHECK (
        (target_low_hz IS NULL AND target_high_hz IS NULL)
        OR (
            target_low_hz IS NOT NULL
            AND target_high_hz IS NOT NULL
            AND target_low_hz > 0
            AND target_high_hz > target_low_hz
        )
    );

COMMENT ON TABLE public.phrases IS
    'Therapeutic phrases plus generated 55 BPM intoned-reference metadata. Reference F0 is per-syllable (default 130.8/155.6 when uncalibrated; calibrated otherwise).';
COMMENT ON COLUMN public.phrases.calibration_id IS
    'Optional vocal calibration this phrase was rendered with; ON DELETE SET NULL.';
COMMENT ON COLUMN public.phrases.target_low_hz IS
    'Low melody target used to render this phrase (null when uncalibrated).';
COMMENT ON COLUMN public.phrases.target_high_hz IS
    'High melody target used to render this phrase (null when uncalibrated).';
COMMENT ON COLUMN public.phrases.reference_f0_hz IS
    'JSONB array of per-syllable target F0 Hz. Default low=130.8, high=155.6; calibrated phrases use the calibration low/high targets.';

CREATE INDEX phrases_calibration_id_idx ON public.phrases(calibration_id);

-- --------------------------------------------------------------------------
-- RLS — service-role access only (no anon reads)
-- --------------------------------------------------------------------------
ALTER TABLE public.vocal_calibrations ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.vocal_calibrations FROM anon;

-- --------------------------------------------------------------------------
-- Supabase Storage — private calibrations bucket
-- --------------------------------------------------------------------------
INSERT INTO storage.buckets (id, name, public)
VALUES ('calibrations', 'calibrations', FALSE)
ON CONFLICT (id) DO UPDATE
SET name = EXCLUDED.name,
    public = FALSE;

COMMIT;
