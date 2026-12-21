-- Legato/BPM parameterization (docs/improvement.md):
-- * phrases.bpm is no longer pinned to 55; future tempos (45/55/75...) allowed.
-- * vocal_calibrations records the auto-selected Kokoro voice for debugging.

ALTER TABLE public.phrases DROP CONSTRAINT IF EXISTS phrases_bpm_check;
ALTER TABLE public.phrases ADD CONSTRAINT phrases_bpm_range CHECK (bpm >= 30 AND bpm <= 200);

ALTER TABLE public.vocal_calibrations ADD COLUMN IF NOT EXISTS kokoro_voice TEXT;
COMMENT ON COLUMN public.vocal_calibrations.kokoro_voice IS 'Kokoro voice auto-selected from calibrated F0 (male below 165 Hz low, else female).';
