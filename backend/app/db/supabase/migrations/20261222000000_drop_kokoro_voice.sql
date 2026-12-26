-- Drop Kokoro debug voice selection from vocal calibrations.
ALTER TABLE public.vocal_calibrations
    DROP COLUMN IF EXISTS kokoro_voice;
