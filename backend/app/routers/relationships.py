"""Patient-controlled clinician access request routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from ..auth import get_current_user
from ..core.constants import API_V1_PREFIX
from ..models.dto import (
    ApiResponse,
    ClinicianPatientRequestCreate,
    UserProfile,
)
from ..services import relationship_service

router = APIRouter(prefix=API_V1_PREFIX, tags=["clinician-patient access"])


def _forbidden(message: str) -> HTTPException:
    return HTTPException(status_code=403, detail={"code": "FORBIDDEN", "message": message})


@router.post("/clinician-patient-requests", response_model=ApiResponse, status_code=201)
def create_access_request(
    body: ClinicianPatientRequestCreate,
    user: Annotated[UserProfile, Depends(get_current_user)],
) -> ApiResponse:
    request = relationship_service.create_request(user, body.patient_id)
    return ApiResponse(code=201, message="Access request created.", data=request.model_dump(mode="json"))


@router.get("/clinician-patient-requests", response_model=ApiResponse)
def list_access_requests(
    user: Annotated[UserProfile, Depends(get_current_user)],
) -> ApiResponse:
    requests = relationship_service.list_requests(user)
    return ApiResponse(
        code=200,
        message="Access requests retrieved.",
        data=[request.model_dump(mode="json") for request in requests],
    )


@router.get("/patients", response_model=ApiResponse)
def list_assigned_patients(
    user: Annotated[UserProfile, Depends(get_current_user)],
) -> ApiResponse:
    if user.role != "clinician":
        raise _forbidden("Only clinicians can list assigned patients.")
    patients = relationship_service.patient_profiles_for_clinician(user.user_id)
    return ApiResponse(code=200, message="Assigned patients retrieved.", data=patients)


@router.post("/clinician-patient-requests/{request_id}/approve", response_model=ApiResponse)
def approve_access_request(
    request_id: str,
    user: Annotated[UserProfile, Depends(get_current_user)],
) -> ApiResponse:
    request = relationship_service.respond_to_request(user, request_id, "approved")
    return ApiResponse(code=200, message="Clinician access approved.", data=request.model_dump(mode="json"))


@router.post("/clinician-patient-requests/{request_id}/reject", response_model=ApiResponse)
def reject_access_request(
    request_id: str,
    user: Annotated[UserProfile, Depends(get_current_user)],
) -> ApiResponse:
    request = relationship_service.respond_to_request(user, request_id, "rejected")
    return ApiResponse(code=200, message="Clinician access rejected.", data=request.model_dump(mode="json"))


@router.delete("/clinician-patient-relationships/{clinician_id}", response_model=ApiResponse)
def revoke_access(
    clinician_id: str,
    user: Annotated[UserProfile, Depends(get_current_user)],
) -> ApiResponse:
    relationship_service.revoke_relationship(user, clinician_id)
    return ApiResponse(code=200, message="Clinician access revoked.", data=None)


__all__ = ["router"]
