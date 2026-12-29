"""FastAPI dependencies for verified bearer authentication."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .models.dto import UserProfile
from .services.auth_service import (
    AuthServiceError,
    InvalidCredentials,
    authenticate,
)

_bearer = HTTPBearer(auto_error=False)


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"code": "UNAUTHORIZED", "message": "A valid bearer token is required."},
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_bearer_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    if credentials is None or credentials.scheme.casefold() != "bearer":
        raise _unauthorized()
    token = credentials.credentials.strip()
    if not token:
        raise _unauthorized()
    return token


def get_current_user(token: Annotated[str, Depends(get_bearer_token)]) -> UserProfile:
    try:
        return authenticate(token)
    except InvalidCredentials as exc:
        raise _unauthorized() from exc
    except AuthServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "AUTH_UNAVAILABLE", "message": "Authentication service is unavailable."},
        ) from exc


def get_optional_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> UserProfile | None:
    if credentials is None:
        return None
    if credentials.scheme.casefold() != "bearer" or not credentials.credentials.strip():
        raise _unauthorized()
    try:
        return authenticate(credentials.credentials.strip())
    except InvalidCredentials as exc:
        raise _unauthorized() from exc
    except AuthServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "AUTH_UNAVAILABLE", "message": "Authentication service is unavailable."},
        ) from exc


def require_role(role: str):
    def dependency(user: Annotated[UserProfile, Depends(get_current_user)]) -> UserProfile:
        if user.role != role:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"code": "FORBIDDEN", "message": "This action is not permitted for this account."},
            )
        return user

    return dependency


__all__ = ["get_bearer_token", "get_current_user", "get_optional_current_user", "require_role"]
