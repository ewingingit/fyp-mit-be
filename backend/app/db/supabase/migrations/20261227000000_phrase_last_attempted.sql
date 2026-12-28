-- Track when the intoned sentence for a phrase was last attempted.
-- Nullable: null until the phrase's intoned sentence has been attempted at least once.

BEGIN;

ALTER TABLE public.phrases
    ADD COLUMN IF NOT EXISTS last_attempted TIMESTAMPTZ;

COMMENT ON COLUMN public.phrases.last_attempted IS
    'Timestamp of the most recent attempt at the phrase''s intoned sentence; null if never attempted.';

COMMIT;
