-- Editable profile details. Auth email and role stay owned by Supabase Auth
-- and user_profiles.role; this migration only adds an optional display name.
-- SQL source only: validate on disposable local Supabase before remote deploy.

BEGIN;

ALTER TABLE public.user_profiles
    ADD COLUMN IF NOT EXISTS display_name TEXT;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'user_profiles_display_name_format_check'
          AND conrelid = 'public.user_profiles'::regclass
    ) THEN
        ALTER TABLE public.user_profiles
            ADD CONSTRAINT user_profiles_display_name_format_check
            CHECK (
                display_name IS NULL
                OR (
                    char_length(display_name) BETWEEN 1 AND 80
                    AND display_name = btrim(display_name)
                    AND display_name !~ '[[:cntrl:]]'
                )
            );
    END IF;
END;
$$;

COMMENT ON COLUMN public.user_profiles.display_name IS
    'Optional editable display name (1-80 printable characters, trimmed). Email remains in auth.users.';

COMMIT;
