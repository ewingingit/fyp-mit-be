"""Account authentication routes; clients communicate through FastAPI only."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status

from ..auth import get_bearer_token, get_current_user
from ..core.constants import API_V1_PREFIX
from ..models.dto import ApiResponse, AuthLogin, AuthRefresh, AuthResult, AuthSignup, UserProfile
from ..services.auth_service import (
    AuthConfigurationError,
    AuthUnavailable,
    AuthServiceError,
    AuthSession,
    EmailNotConfirmed,
    InvalidCredentials,
    login as auth_login,
    logout as auth_logout,
    refresh as auth_refresh,
    signup as auth_signup,
)

router = APIRouter(prefix=f"{API_V1_PREFIX}/auth", tags=["auth"])


def _service_error(exc: AuthServiceError) -> HTTPException:
    if isinstance(exc, EmailNotConfirmed):
        return HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": "EMAIL_NOT_CONFIRMED", "message": str(exc)},
        )
    if isinstance(exc, InvalidCredentials):
        return HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "INVALID_CREDENTIALS", "message": str(exc)},
            headers={"WWW-Authenticate": "Bearer"},
        )
    if isinstance(exc, (AuthConfigurationError, AuthUnavailable)):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "AUTH_UNAVAILABLE", "message": "Authentication service is unavailable."},
        )
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail={"code": "AUTH_REQUEST_FAILED", "message": str(exc)},
    )


def _result(session: AuthSession) -> dict[str, Any]:
    return AuthResult(
        authenticated=True,
        access_token=session.access_token,
        refresh_token=session.refresh_token,
        token_type=session.token_type,
        expires_in=session.expires_in,
        expires_at=session.expires_at,
        profile=session.profile,
    ).model_dump(mode="json")


@router.post("/signup", response_model=ApiResponse, status_code=status.HTTP_202_ACCEPTED)
def signup(body: AuthSignup) -> ApiResponse:
    try:
        auth_signup(str(body.email), body.password, body.role)
    except AuthServiceError as exc:
        raise _service_error(exc) from exc
    return ApiResponse(
        code=status.HTTP_202_ACCEPTED,
        message="If signup can be completed, confirm your email or log in.",
        data={"accepted": True},
    )


@router.post("/login", response_model=ApiResponse)
def login(body: AuthLogin) -> ApiResponse:
    try:
        session = auth_login(str(body.email), body.password)
    except AuthServiceError as exc:
        raise _service_error(exc) from exc
    return ApiResponse(code=200, message="Login successful.", data=_result(session))


@router.post("/refresh", response_model=ApiResponse)
def refresh(body: AuthRefresh) -> ApiResponse:
    try:
        session = auth_refresh(body.refresh_token)
    except AuthServiceError as exc:
        raise _service_error(exc) from exc
    return ApiResponse(code=200, message="Session refreshed successfully.", data=_result(session))


@router.post("/logout", response_model=ApiResponse)
def logout(
    token: Annotated[str, Depends(get_bearer_token)],
    user: Annotated[UserProfile, Depends(get_current_user)],
) -> ApiResponse:
    # Require a verified active account, then revoke the caller's refresh
    # session. Access JWT remains valid until expiry; client clears both tokens.
    del user  # Authentication dependency is the authorization gate.
    try:
        auth_logout(token)
    except AuthServiceError as exc:
        raise _service_error(exc) from exc
    return ApiResponse(code=200, message="Logout successful; discard local tokens.", data=None)


@router.get("/me", response_model=ApiResponse)
def me(user: Annotated[UserProfile, Depends(get_current_user)]) -> ApiResponse:
    return ApiResponse(
        code=200,
        message="Authenticated user retrieved successfully.",
        data=user.model_dump(mode="json"),
    )


__all__ = ["router"]
