"""Supabase Auth orchestration and profile persistence.

Auth SDK instances are request-scoped: the Supabase client stores sessions on
the client object, so sharing one across concurrent requests risks crossing
credential boundaries. Service-role access is used only for profile/admin
operations; bearer tokens are verified with Supabase Auth's user endpoint.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from supabase import Client, create_client

from ..core.config import config
from ..models.dto import UserProfile
from ..supabase_client import get_supabase_client

Role = Literal["patient", "clinician"]
_PROFILE_COLUMNS = "user_id,role,display_name,created_at,updated_at"



class AuthServiceError(RuntimeError):
    """Safe, non-secret authentication operation failure."""


class InvalidCredentials(AuthServiceError):
    """Supabase rejected credentials or bearer token."""


class EmailNotConfirmed(AuthServiceError):
    """Supabase requires email confirmation before login."""


class AuthUnavailable(AuthServiceError):
    """Auth/profile storage is unavailable or inconsistent."""


class AuthConfigurationError(AuthServiceError):
    """Required Auth configuration is missing."""


@dataclass(frozen=True)
class AuthSession:
    access_token: str
    refresh_token: str
    token_type: str
    expires_in: int | None
    expires_at: int | None
    profile: UserProfile


def _new_auth_client() -> Client:
    url = config.supabase_url.strip()
    anon_key = config.supabase_anon_key.strip()
    if not url or not anon_key:
        raise AuthConfigurationError("Supabase Auth is not configured.")
    return create_client(url, anon_key)


def _close_auth_client(client: Client) -> None:
    try:
        client.auth.close()
    except Exception:
        pass
    try:
        close_postgrest = getattr(client.postgrest, "aclose", None)
        if close_postgrest is not None:
            close_postgrest()
    except Exception:
        pass


def _profile_from_row(row: Any, email: str | None = None) -> UserProfile:
    if isinstance(row, list):
        row = row[0] if row else None
    if not isinstance(row, Mapping):
        raise AuthUnavailable("Account profile is unavailable.")
    role = row.get("role")
    if role not in ("patient", "clinician"):
        raise AuthUnavailable("Account profile is unavailable.")
    user_id = str(row.get("user_id") or "")
    resolved_email = str(email or "")
    if not user_id or not resolved_email:
        raise AuthUnavailable("Account profile is unavailable.")
    raw_display_name = row.get("display_name")
    display_name = str(raw_display_name).strip() if raw_display_name is not None else None
    return UserProfile(
        user_id=user_id,
        email=resolved_email,
        role=role,
        display_name=display_name or None,
        created_at=str(row["created_at"]) if row.get("created_at") else None,
        updated_at=str(row["updated_at"]) if row.get("updated_at") else None,
    )


def _profile_for_user(user_id: str, email: str | None = None) -> UserProfile:
    try:
        query = (
            get_supabase_client()
            .from_("user_profiles")
            .select(_PROFILE_COLUMNS)
            .eq("user_id", user_id)
            .maybe_single()
            .execute()
        )
        row = query.data if query else None
    except Exception as exc:
        raise AuthUnavailable("Account profile is unavailable.") from exc
    return _profile_from_row(row, email=email)


def _session_from_response(response: Any) -> Any:
    session = getattr(response, "session", None)
    user = getattr(response, "user", None)
    if session is None or user is None:
        return None
    return session


def _profile_payload(user: Any, role: Role) -> dict[str, Any]:
    user_id = str(getattr(user, "id", "") or "")
    email = str(getattr(user, "email", "") or "")
    if not user_id or not email:
        raise AuthServiceError("Account profile could not be created.")
    return {"user_id": user_id, "role": role}


def _insert_profile(payload: Mapping[str, Any], *, email: str) -> UserProfile:
    try:
        result = (
            get_supabase_client()
            .from_("user_profiles")
            .insert(dict(payload))
            .select(_PROFILE_COLUMNS)
            .single()
            .execute()
        )
        row = result.data if result else None
        if not isinstance(row, Mapping) or str(row.get("user_id")) != str(payload["user_id"]):
            raise AuthUnavailable("Account profile could not be created.")
        return _profile_from_row(row, email=email)
    except Exception as exc:
        if isinstance(exc, AuthUnavailable):
            raise
        raise AuthUnavailable("Account profile could not be created.") from exc


def _delete_auth_user(user_id: str) -> None:
    try:
        get_supabase_client().auth.admin.delete_user(user_id)
    except Exception:
        # Do not leak the underlying failure. Alerting can be added separately
        # without ever including the user's password or token.
        pass


def _make_auth_session(session: Any, profile: UserProfile) -> AuthSession:
    access_token = str(getattr(session, "access_token", "") or "")
    refresh_token = str(getattr(session, "refresh_token", "") or "")
    if not access_token or not refresh_token:
        raise AuthServiceError("Authentication session was not returned.")
    return AuthSession(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type=str(getattr(session, "token_type", "bearer") or "bearer"),
        expires_in=getattr(session, "expires_in", None),
        expires_at=getattr(session, "expires_at", None),
        profile=profile,
    )


def _is_duplicate_error(exc: BaseException) -> bool:
    code = getattr(exc, "code", None)
    message = " ".join(
        str(getattr(exc, name, "")) for name in ("message", "msg", "details")
    ).casefold()
    text = (message + " " + str(exc)).casefold()
    return code == "23505" or any(
        marker in text
        for marker in ("already registered", "already exists", "duplicate", "23505")
    )


def _is_auth_rejection(exc: BaseException) -> bool:
    status_code = getattr(exc, "status", None) or getattr(exc, "status_code", None)
    return isinstance(status_code, int) and 400 <= status_code < 500


def _is_email_not_confirmed(exc: BaseException) -> bool:
    code = str(getattr(exc, "code", "") or "").casefold()
    message = str(getattr(exc, "message", "") or str(exc)).casefold()
    return code == "email_not_confirmed" or "email not confirmed" in message


def signup(email: str, password: str, role: Role) -> UserProfile | None:
    auth = _new_auth_client()
    normalized_email = email.strip().casefold()
    try:
        response = auth.auth.sign_up({"email": normalized_email, "password": password})
    except Exception as exc:
        if _is_duplicate_error(exc):
            # Match the generic accepted response below to avoid account
            # enumeration through signup.
            return None
        if _is_auth_rejection(exc):
            raise AuthServiceError("Signup could not be completed.") from exc
        raise AuthUnavailable("Authentication service is unavailable.") from exc
    finally:
        _close_auth_client(auth)

    user = getattr(response, "user", None)
    if user is None:
        raise AuthServiceError("Signup could not be completed.")
    if getattr(user, "identities", None) == []:
        # GoTrue may return an obfuscated successful-looking response for an
        # existing email. Do not create a role profile for that fake identity.
        return None
    payload = _profile_payload(user, role)
    try:
        profile = _insert_profile(payload, email=str(user.email or normalized_email))
    except AuthUnavailable:
        _delete_auth_user(payload["user_id"])
        raise
    except Exception as exc:
        _delete_auth_user(payload["user_id"])
        raise AuthUnavailable("Account profile could not be created.") from exc

    return profile


def login(email: str, password: str) -> AuthSession:
    auth = _new_auth_client()
    try:
        response = auth.auth.sign_in_with_password(
            {"email": email.strip().casefold(), "password": password}
        )
        session = _session_from_response(response)
        user = getattr(response, "user", None)
        if session is None or user is None:
            raise InvalidCredentials("Invalid email or password.")
        profile = _profile_for_user(str(user.id), str(user.email or ""))
        return _make_auth_session(session, profile)
    except InvalidCredentials:
        raise
    except AuthServiceError:
        raise
    except Exception as exc:
        if _is_email_not_confirmed(exc):
            raise EmailNotConfirmed("Confirm your email address before signing in.") from exc
        if _is_auth_rejection(exc):
            raise InvalidCredentials("Invalid email or password.") from exc
        raise AuthUnavailable("Authentication service is unavailable.") from exc
    finally:
        _close_auth_client(auth)


def refresh(refresh_token: str) -> AuthSession:
    auth = _new_auth_client()
    try:
        response = auth.auth.refresh_session(refresh_token)
        session = _session_from_response(response)
        user = getattr(response, "user", None)
        if session is None or user is None:
            raise InvalidCredentials("Refresh token is invalid or expired.")
        profile = _profile_for_user(str(user.id), str(user.email or ""))
        return _make_auth_session(session, profile)
    except InvalidCredentials:
        raise
    except AuthServiceError:
        raise
    except Exception as exc:
        if _is_auth_rejection(exc):
            raise InvalidCredentials("Refresh token is invalid or expired.") from exc
        raise AuthUnavailable("Authentication service is unavailable.") from exc
    finally:
        _close_auth_client(auth)


def authenticate(access_token: str) -> UserProfile:
    auth = _new_auth_client()
    try:
        response = auth.auth.get_user(access_token)
        user = getattr(response, "user", None) if response else None
        if user is None or not getattr(user, "id", None) or not getattr(user, "email", None):
            raise InvalidCredentials("A valid bearer token is required.")
        return _profile_for_user(str(user.id), str(user.email))
    except InvalidCredentials:
        raise
    except AuthServiceError:
        raise
    except Exception as exc:
        if _is_auth_rejection(exc):
            raise InvalidCredentials("A valid bearer token is required.") from exc
        raise AuthUnavailable("Authentication service is unavailable.") from exc
    finally:
        _close_auth_client(auth)


def logout(access_token: str) -> None:
    """Revoke this refresh session; access JWT remains valid until expiry."""

    auth = _new_auth_client()
    try:
        auth.auth.admin.sign_out(access_token, scope="local")
    except Exception as exc:
        # A rejected/expired token is already unusable for refresh; avoid
        # disclosing provider response details.
        status_code = getattr(exc, "status", None) or getattr(exc, "status_code", None)
        if status_code not in (401, 403, 404):
            raise AuthServiceError("Session could not be revoked.") from exc
    finally:
        _close_auth_client(auth)


def update_profile(user: UserProfile, display_name: str | None) -> UserProfile:
    """Persist the caller's editable profile fields without changing role or email."""

    try:
        result = (
            get_supabase_client()
            .from_("user_profiles")
            .update({"display_name": display_name})
            .eq("user_id", user.user_id)
            .select(_PROFILE_COLUMNS)
            .maybe_single()
            .execute()
        )
        row = result.data if result else None
        if row is None:
            raise AuthUnavailable("Account profile is unavailable.")
        return _profile_from_row(row, email=user.email)
    except AuthUnavailable:
        raise
    except Exception as exc:
        raise AuthUnavailable("Account profile could not be updated.") from exc


def seed_demo_user(email: str, password: str, role: Role) -> UserProfile:
    """Create or refresh one development fixture through Auth administration."""

    if config.app_environment.strip().casefold() in {"prod", "production"}:
        raise AuthConfigurationError("Demo seeding is disabled in production.")
    try:
        client = get_supabase_client()
        page = 1
        existing = None
        while existing is None:
            candidates = client.auth.admin.list_users(page=page, per_page=1000)
            existing = next(
                (
                    user
                    for user in candidates
                    if str(getattr(user, "email", "") or "").casefold() == email.casefold()
                ),
                None,
            )
            if len(candidates) < 1000:
                break
            page += 1
        if existing is None:
            user_response = client.auth.admin.create_user(
                {"email": email, "password": password, "email_confirm": True}
            )
        else:
            user_response = client.auth.admin.update_user_by_id(
                str(existing.id), {"password": password, "email_confirm": True}
            )
        user = getattr(user_response, "user", None) or user_response
        payload = _profile_payload(user, role)
        found = (
            client.from_("user_profiles")
            .select(_PROFILE_COLUMNS)
            .eq("user_id", payload["user_id"])
            .maybe_single()
            .execute()
        )
        row = found.data if found else None
        if row:
            updated = (
                client.from_("user_profiles")
                .update({"role": payload["role"]})
                .eq("user_id", payload["user_id"])
                .select(_PROFILE_COLUMNS)
                .single()
                .execute()
            )
            return _profile_from_row(
                updated.data if updated else None,
                email=str(getattr(user, "email", email)),
            )
        inserted = (
            client.from_("user_profiles")
            .insert(payload)
            .select(_PROFILE_COLUMNS)
            .single()
            .execute()
        )
        return _profile_from_row(
            inserted.data if inserted else None,
            email=str(getattr(user, "email", email)),
        )
    except AuthConfigurationError:
        raise
    except Exception as exc:
        raise AuthServiceError("Demo account seeding failed.") from exc
