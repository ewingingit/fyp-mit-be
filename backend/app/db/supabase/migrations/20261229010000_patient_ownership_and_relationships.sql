-- Stage 2: patient ownership + explicit clinician access requests.
-- Review and validate on disposable local Supabase before any remote deploy.

BEGIN;

ALTER TABLE public.vocal_calibrations
    ADD COLUMN IF NOT EXISTS patient_id UUID REFERENCES public.user_profiles(user_id) ON DELETE CASCADE;

ALTER TABLE public.therapy_sessions
    ADD COLUMN IF NOT EXISTS patient_id UUID REFERENCES public.user_profiles(user_id) ON DELETE CASCADE;

ALTER TABLE public.phrases
    ADD COLUMN IF NOT EXISTS patient_id UUID REFERENCES public.user_profiles(user_id) ON DELETE CASCADE;

CREATE INDEX IF NOT EXISTS vocal_calibrations_patient_id_created_at_idx
    ON public.vocal_calibrations(patient_id, created_at DESC);
CREATE INDEX IF NOT EXISTS therapy_sessions_patient_id_started_at_idx
    ON public.therapy_sessions(patient_id, started_at DESC);
CREATE INDEX IF NOT EXISTS phrases_patient_id_created_at_idx
    ON public.phrases(patient_id, created_at DESC);

CREATE TABLE IF NOT EXISTS public.clinician_patient_requests (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    clinician_id UUID NOT NULL REFERENCES public.user_profiles(user_id) ON DELETE CASCADE,
    patient_id UUID NOT NULL REFERENCES public.user_profiles(user_id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'approved', 'rejected', 'revoked')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    responded_at TIMESTAMPTZ,
    CONSTRAINT clinician_patient_requests_not_self CHECK (clinician_id <> patient_id)
);

DROP INDEX IF EXISTS public.clinician_patient_requests_one_pending_idx;
DROP INDEX IF EXISTS public.clinician_patient_requests_one_approved_idx;
CREATE UNIQUE INDEX IF NOT EXISTS clinician_patient_requests_one_pending_or_approved_idx
    ON public.clinician_patient_requests(clinician_id, patient_id)
    WHERE status IN ('pending', 'approved');
CREATE INDEX IF NOT EXISTS clinician_patient_requests_patient_status_idx
    ON public.clinician_patient_requests(patient_id, status, created_at DESC);
CREATE INDEX IF NOT EXISTS clinician_patient_requests_clinician_status_idx
    ON public.clinician_patient_requests(clinician_id, status, created_at DESC);

CREATE OR REPLACE FUNCTION public.validate_clinician_patient_request_roles()
RETURNS trigger
LANGUAGE plpgsql
AS $$
DECLARE
    clinician_role TEXT;
    patient_role TEXT;
BEGIN
    IF TG_OP = 'INSERT' THEN
        SELECT role INTO clinician_role FROM public.user_profiles WHERE user_id = NEW.clinician_id;
        SELECT role INTO patient_role FROM public.user_profiles WHERE user_id = NEW.patient_id;
        IF clinician_role IS DISTINCT FROM 'clinician' OR patient_role IS DISTINCT FROM 'patient' THEN
            RAISE EXCEPTION 'Clinician-patient request requires clinician and patient accounts.'
                USING ERRCODE = '23514';
        END IF;
    ELSIF NEW.status = 'approved'
          OR NEW.clinician_id IS DISTINCT FROM OLD.clinician_id
          OR NEW.patient_id IS DISTINCT FROM OLD.patient_id THEN
        SELECT role INTO clinician_role FROM public.user_profiles WHERE user_id = NEW.clinician_id;
        SELECT role INTO patient_role FROM public.user_profiles WHERE user_id = NEW.patient_id;
        IF clinician_role IS DISTINCT FROM 'clinician' OR patient_role IS DISTINCT FROM 'patient' THEN
            RAISE EXCEPTION 'Clinician-patient request requires clinician and patient accounts.'
                USING ERRCODE = '23514';
        END IF;
    END IF;
    NEW.updated_at = now();
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS clinician_patient_requests_validate_roles ON public.clinician_patient_requests;
CREATE TRIGGER clinician_patient_requests_validate_roles
    BEFORE INSERT OR UPDATE OF clinician_id, patient_id, status
    ON public.clinician_patient_requests
    FOR EACH ROW EXECUTE FUNCTION public.validate_clinician_patient_request_roles();

ALTER TABLE public.clinician_patient_requests ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.clinician_patient_requests FROM PUBLIC, anon, authenticated;
GRANT ALL ON public.clinician_patient_requests TO service_role;
REVOKE ALL ON public.user_profiles FROM PUBLIC, anon, authenticated;

-- Client applications call FastAPI only. These tables must not become
-- directly readable through Supabase's anon/authenticated API roles.
REVOKE ALL ON public.vocal_calibrations FROM PUBLIC, anon, authenticated;
REVOKE ALL ON public.therapy_sessions FROM PUBLIC, anon, authenticated;
REVOKE ALL ON public.phase_attempts FROM PUBLIC, anon, authenticated;
REVOKE ALL ON public.phrases FROM PUBLIC, anon, authenticated;
GRANT SELECT ON public.phrases TO anon;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.phrases TO service_role;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.vocal_calibrations TO service_role;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.therapy_sessions TO service_role;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.phase_attempts TO service_role;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.user_profiles TO service_role;

-- Keep only truly shared, uncalibrated phrases readable to the anon role.
DROP POLICY IF EXISTS phrases_anon_select ON public.phrases;
CREATE POLICY phrases_anon_select
    ON public.phrases
    FOR SELECT TO anon
    USING (patient_id IS NULL AND calibration_id IS NULL
           AND target_low_hz IS NULL AND target_high_hz IS NULL);

COMMIT;
