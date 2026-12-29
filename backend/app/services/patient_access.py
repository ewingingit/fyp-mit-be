"""Server-side patient ownership and approved clinician relationship checks."""

from __future__ import annotations

from uuid import UUID

from fastapi import HTTPException, status

from ..models.dto import UserProfile
from ..supabase_client import SupabaseConfigurationError, get_supabase_client


def normalize_uuid(value: str) -> str | None:
    try:
        return str(UUID(value))
    except (ValueError, TypeError, AttributeError):
        return None


def has_approved_relationship(clinician_id: str, patient_id: str) -> bool:
    try:
        client = get_supabase_client()
        response = (
            client.from_("clinician_patient_requests")
            .select("id")
            .eq("clinician_id", clinician_id)
            .eq("patient_id", patient_id)
            .eq("status", "approved")
            .limit(1)
            .execute()
        )
        if not response or not response.data:
            return False
        profiles = (
            client.from_("user_profiles")
            .select("user_id,role")
            .in_("user_id", [clinician_id, patient_id])
            .execute()
        )
    except Exception as exc:
        if isinstance(exc, SupabaseConfigurationError):
            raise HTTPException(
                status_code=503,
                detail={"code": "AUTHORIZATION_UNAVAILABLE", "message": "Access control service is unavailable."},
            ) from exc
        raise HTTPException(
            status_code=503,
            detail={"code": "AUTHORIZATION_UNAVAILABLE", "message": "Access control service is unavailable."},
        ) from exc
    rows = profiles.data if profiles else None
    if isinstance(rows, dict):
        rows = [rows]
    if not isinstance(rows, list):
        raise HTTPException(
            status_code=503,
            detail={"code": "AUTHORIZATION_UNAVAILABLE", "message": "Access control service is unavailable."},
        )
    roles = {
        str(row.get("user_id")): row.get("role")
        for row in rows or []
        if isinstance(row, dict)
    }
    return roles.get(clinician_id) == "clinician" and roles.get(patient_id) == "patient"


def can_access_patient(user: UserProfile, patient_id: str, *, clinician_allowed: bool = True) -> bool:
    if user.role == "patient":
        return user.user_id == patient_id
    return clinician_allowed and has_approved_relationship(user.user_id, patient_id)


def require_patient_access(
    user: UserProfile,
    patient_id: str | None,
    *,
    clinician_allowed: bool = True,
) -> None:
    """Inaccessible and ownerless historical resources both resolve to 404."""

    if not patient_id or not can_access_patient(
        user, patient_id, clinician_allowed=clinician_allowed
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "RESOURCE_NOT_FOUND", "message": "The requested resource was not found."},
        )


__all__ = ["can_access_patient", "has_approved_relationship", "normalize_uuid", "require_patient_access"]
