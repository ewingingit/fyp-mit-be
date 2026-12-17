"""Server-side Supabase client factory.

Security boundary:

* FastAPI uses Supabase **service-role** credentials from server environment
  variables.  The service-role key bypasses RLS and must never be shipped to
  Expo, web bundles, mobile apps, logs, commits, or ``EXPO_PUBLIC_*`` variables.
* All writes for generated phrases, sessions, attempts, and recordings go
  through FastAPI.  Prototype anonymous reads, if enabled by migration RLS,
  are limited to ``SELECT`` on ``public.phrases``.
* Credentials are read lazily so importing this module does not require
  environment variables during contract checks.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Final

from supabase import Client, create_client

from .core.config import config

SUPABASE_URL_ENV: Final[str] = "SUPABASE_URL"
SUPABASE_SERVICE_ROLE_KEY_ENV: Final[str] = "SUPABASE_SERVICE_ROLE_KEY"

_REQUIRED_ENV_VARS: Final[tuple[str, str]] = (
    SUPABASE_URL_ENV,
    SUPABASE_SERVICE_ROLE_KEY_ENV,
)


class SupabaseConfigurationError(RuntimeError):
    """Raised when required server-side Supabase configuration is missing."""


def get_supabase_client() -> Client:
    """Return a process-wide Supabase client authenticated with service role.

    Reads ``SUPABASE_URL`` and ``SUPABASE_SERVICE_ROLE_KEY`` from centralized
    configuration.  Secret values are never included in error messages.

    Raises:
        SupabaseConfigurationError: if required credentials are not set.  The
            caller should return a structured API error; contract checks can
            import this module without Supabase configured.
    """

    return _get_cached_supabase_client()


@lru_cache(maxsize=1)
def _get_cached_supabase_client() -> Client:
    env: dict[str, str] = {
        SUPABASE_URL_ENV: config.supabase_url.strip(),
        SUPABASE_SERVICE_ROLE_KEY_ENV: config.supabase_service_role_key.strip(),
    }
    missing = [name for name, value in env.items() if not value]
    if missing:
        missing_names = ", ".join(missing)
        raise SupabaseConfigurationError(
            f"Missing required server environment variable(s): {missing_names}"
        )

    return create_client(env[SUPABASE_URL_ENV], env[SUPABASE_SERVICE_ROLE_KEY_ENV])


def reset_supabase_client_cache() -> None:
    """Clear the cached client (useful for tests or server-side reconfiguration)."""

    _get_cached_supabase_client.cache_clear()


# Conventional shorter alias for routers/services implemented by other agents.
get_supabase = get_supabase_client
