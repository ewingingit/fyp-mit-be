"""Authenticated profile read and update routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from ..auth import get_current_user
from ..core.constants import API_V1_PREFIX
from ..models.dto import ApiResponse, ProfileUpdate, UserProfile
from ..services.auth_service import (
    AuthServiceError,
    AuthUnavailable,
    update_profile as persist_profile_update,
)

router = APIRouter(prefix=API_V1_PREFIX, tags=["profile"])


def _profile_error(exc: AuthServiceError) -> HTTPException:
    if isinstance(exc, AuthUnavailable):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "PROFILE_UNAVAILABLE", "message": "Profile service is unavailable."},
        )
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail={"code": "PROFILE_UPDATE_FAILED", "message": "Profile could not be updated."},
    )


@router.get("/profile", response_model=ApiResponse)
def get_profile(
    user: Annotated[UserProfile, Depends(get_current_user)],
) -> ApiResponse:
    return ApiResponse(
        code=status.HTTP_200_OK,
        message="Profile retrieved successfully.",
        data=user.model_dump(mode="json"),
    )


@router.patch("/profile", response_model=ApiResponse)
def update_profile(
    body: ProfileUpdate,
    user: Annotated[UserProfile, Depends(get_current_user)],
) -> ApiResponse:
    try:
        profile = persist_profile_update(user, body.display_name)
    except AuthServiceError as exc:
        raise _profile_error(exc) from exc
    return ApiResponse(
        code=status.HTTP_200_OK,
        message="Profile updated successfully.",
        data=profile.model_dump(mode="json"),
    )


__all__ = ["router"]
