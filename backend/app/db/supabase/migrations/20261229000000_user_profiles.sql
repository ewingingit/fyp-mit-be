-- Authentication profiles. Auth credentials + email remain authoritative in
-- Supabase Auth; this table stores only API authorization role and timestamps.
-- This migration is SQL source only. Validate on disposable local Supabase;
-- do not apply to any remote project without explicit deployment approval.

BEGIN;

CREATE TABLE IF NOT EXISTS public.user_profiles (
    user_id UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('patient', 'clinician')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE OR REPLACE FUNCTION public.set_user_profiles_updated_at()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS user_profiles_set_updated_at ON public.user_profiles;
CREATE TRIGGER user_profiles_set_updated_at
    BEFORE UPDATE ON public.user_profiles
    FOR EACH ROW
    EXECUTE FUNCTION public.set_user_profiles_updated_at();

ALTER TABLE public.user_profiles ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.user_profiles FROM PUBLIC, anon, authenticated;
GRANT ALL ON public.user_profiles TO service_role;

COMMENT ON TABLE public.user_profiles IS
    'FastAPI authorization profile keyed to Supabase Auth UUID; email remains authoritative in auth.users.';
COMMENT ON COLUMN public.user_profiles.role IS
    'Fixed account role allowlist: patient or clinician.';

COMMIT;
