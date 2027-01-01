"""Clinician-to-patient approval workflow backed by Supabase Postgres."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
import logging
from typing import Any
from uuid import UUID

from fastapi import HTTPException

from ..models.dto import ClinicianPatientRequest, UserProfile
from ..supabase_client import get_supabase_client

TABLE = "clinician_patient_requests"
_COLUMNS = "id,clinician_id,patient_id,status,created_at,updated_at,responded_at"
logger = logging.getLogger(__name__)


def _rows(data: Any) -> list[Mapping[str, Any]]:
    if isinstance(data, Mapping):
        return [data]
    return [row for row in data if isinstance(row, Mapping)] if isinstance(data, list) else []


def _request(
    row: Mapping[str, Any],
    *,
    clinician_display_name: str | None = None,
    patient_display_name: str | None = None,
) -> ClinicianPatientRequest:
    return ClinicianPatientRequest(
        id=str(row.get("id") or ""),
        clinician_id=str(row.get("clinician_id") or ""),
        patient_id=str(row.get("patient_id") or ""),
        status=row.get("status"),
        created_at=str(row.get("created_at") or ""),
        updated_at=str(row.get("updated_at") or ""),
        responded_at=str(row["responded_at"]) if row.get("responded_at") else None,
        clinician_display_name=clinician_display_name,
        patient_display_name=patient_display_name,
    )


def _display_names(user_ids: list[str]) -> dict[str, str | None]:
    normalized_ids = sorted({user_id for user_id in user_ids if user_id})
    if not normalized_ids:
        return {}
    try:
        result = (
            get_supabase_client().from_("user_profiles")
            .select("user_id,display_name").in_("user_id", normalized_ids).execute()
        )
    except Exception as exc:
        logger.exception("Profile display names could not be retrieved")
        raise _safe_error(
            "RELATIONSHIP_UNAVAILABLE", "Access requests could not be retrieved.", 503
        ) from exc
    names: dict[str, str | None] = {}
    for row in _rows(result.data if result else None):
        user_id = str(row.get("user_id") or "")
        if not user_id:
            continue
        raw = row.get("display_name")
        names[user_id] = str(raw).strip() if raw is not None else None
    return names


def _safe_error(code: str, message: str, status_code: int) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


def _uuid(value: str) -> str | None:
    try:
        return str(UUID(value))
    except (TypeError, ValueError, AttributeError):
        return None


def _role(user_id: str) -> str | None:
    try:
        result = (
            get_supabase_client().from_("user_profiles").select("role")
            .eq("user_id", user_id).maybe_single().execute()
        )
        row = result.data if result else None
        return str(row.get("role")) if isinstance(row, Mapping) else None
    except Exception as exc:
        raise _safe_error("AUTHORIZATION_UNAVAILABLE", "Access control service is unavailable.", 503) from exc


def create_request(user: UserProfile, patient_id: str) -> ClinicianPatientRequest:
    if user.role != "clinician":
        raise _safe_error("FORBIDDEN", "Only clinicians can request patient access.", 403)
    target_id = _uuid(patient_id)
    if target_id is None or target_id == user.user_id or _role(target_id) != "patient":
        raise _safe_error("PATIENT_NOT_FOUND", "No accessible patient account was found.", 404)
    try:
        result = (
            get_supabase_client().from_(TABLE)
            .insert({"clinician_id": user.user_id, "patient_id": target_id, "status": "pending"})
            .select(_COLUMNS).single().execute()
        )
        row = result.data if result else None
        if not isinstance(row, Mapping):
            raise RuntimeError("No request row")
        return _request(row)
    except Exception as exc:
        if getattr(exc, "code", None) == "23505" or any(
            part in str(exc).casefold() for part in ("23505", "duplicate", "unique")
        ):
            raise _safe_error("RELATIONSHIP_CONFLICT", "A pending or approved request already exists.", 409) from exc
        logger.exception("Clinician-patient access request creation failed")
        raise _safe_error("RELATIONSHIP_UNAVAILABLE", "Access request could not be created.", 503) from exc


def list_requests(user: UserProfile) -> list[ClinicianPatientRequest]:
    key = "patient_id" if user.role == "patient" else "clinician_id"
    try:
        result = get_supabase_client().from_(TABLE).select(_COLUMNS).eq(key, user.user_id).execute()
        rows = _rows(result.data if result else None)
        names = _display_names(
            [
                str(row.get(field) or "")
                for row in rows
                for field in ("clinician_id", "patient_id")
            ]
        )
        return [
            _request(
                row,
                clinician_display_name=names.get(str(row.get("clinician_id") or "")),
                patient_display_name=names.get(str(row.get("patient_id") or "")),
            )
            for row in rows
        ]
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Clinician-patient access request listing failed")
        raise _safe_error("RELATIONSHIP_UNAVAILABLE", "Access requests could not be retrieved.", 503) from exc


def respond_to_request(user: UserProfile, request_id: str, decision: str) -> ClinicianPatientRequest:
    if user.role != "patient":
        raise _safe_error("FORBIDDEN", "Only the addressed patient can respond to an access request.", 403)
    if decision not in {"approved", "rejected"}:
        raise _safe_error("INVALID_REQUEST_DECISION", "The requested decision is not valid.", 422)
    normalized_id = _uuid(request_id)
    if normalized_id is None:
        raise _safe_error("REQUEST_NOT_FOUND", "Access request was not found.", 404)
    try:
        current = (
            get_supabase_client().from_(TABLE).select("clinician_id")
            .eq("id", normalized_id).eq("patient_id", user.user_id)
            .eq("status", "pending").maybe_single().execute()
        )
        current_row = current.data if current else None
        if not isinstance(current_row, Mapping):
            raise _safe_error("REQUEST_NOT_FOUND", "Access request was not found.", 404)
        try:
            clinician_role = _role(str(current_row.get("clinician_id") or ""))
            patient_role = _role(user.user_id)
        except HTTPException as exc:
            if decision == "approved":
                raise
            clinician_role = patient_role = None
        if decision == "approved" and (clinician_role != "clinician" or patient_role != "patient"):
            raise _safe_error(
                "RELATIONSHIP_CONFLICT",
                "The clinician account is no longer eligible for access.",
                409,
            )
        result = (
            get_supabase_client().from_(TABLE)
            .update({"status": decision, "responded_at": datetime.now(UTC).isoformat()})
            .eq("id", normalized_id).eq("patient_id", user.user_id).eq("status", "pending")
            .select(_COLUMNS).maybe_single().execute()
        )
        rows = _rows(result.data if result else None)
        if not rows:
            raise _safe_error("REQUEST_NOT_FOUND", "Access request was not found.", 404)
        return _request(rows[0])
    except HTTPException:
        raise
    except Exception as exc:
        code = getattr(exc, "code", None)
        message = str(exc).casefold()
        if code == "23505" or "23505" in message or "unique" in message:
            raise _safe_error(
                "RELATIONSHIP_CONFLICT",
                "A pending or approved request already exists.",
                409,
            ) from exc
        if isinstance(exc, HTTPException):
            raise
        logger.exception("Clinician-patient access request update failed")
        raise _safe_error("RELATIONSHIP_UNAVAILABLE", "Access request could not be updated.", 503) from exc


def revoke_relationship(user: UserProfile, clinician_id: str) -> None:
    if user.role != "patient":
        raise _safe_error("FORBIDDEN", "Only patients can revoke clinician access.", 403)
    normalized_id = _uuid(clinician_id)
    if normalized_id is None:
        raise _safe_error("RELATIONSHIP_NOT_FOUND", "Active relationship was not found.", 404)
    try:
        result = (
            get_supabase_client().from_(TABLE)
            .update({"status": "revoked", "responded_at": datetime.now(UTC).isoformat()})
            .eq("patient_id", user.user_id).eq("clinician_id", normalized_id).eq("status", "approved")
            .select("id").execute()
        )
        if not _rows(result.data if result else None):
            raise _safe_error("RELATIONSHIP_NOT_FOUND", "Active relationship was not found.", 404)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Clinician-patient access revocation failed")
        raise _safe_error("RELATIONSHIP_UNAVAILABLE", "Clinician access could not be revoked.", 503) from exc


def patient_ids_for_clinician(clinician_id: str) -> list[str]:
    try:
        client = get_supabase_client()
        clinician = (
            client.from_("user_profiles").select("role")
            .eq("user_id", clinician_id).maybe_single().execute()
        )
        clinician_row = clinician.data if clinician else None
        if not isinstance(clinician_row, Mapping) or clinician_row.get("role") != "clinician":
            return []
        relationships = (
            client.from_(TABLE).select("patient_id")
            .eq("clinician_id", clinician_id).eq("status", "approved").execute()
        )
        requested_ids = [
            str(row["patient_id"])
            for row in _rows(relationships.data if relationships else None)
            if row.get("patient_id")
        ]
        if not requested_ids:
            return []
        patient_rows = (
            client.from_("user_profiles").select("user_id,role")
            .in_("user_id", requested_ids).eq("role", "patient").execute()
        )
        return [
            str(row["user_id"])
            for row in _rows(patient_rows.data if patient_rows else None)
            if row.get("user_id")
        ]
    except Exception as exc:
        logger.exception("Approved clinician-patient relationships could not be verified")
        raise _safe_error("AUTHORIZATION_UNAVAILABLE", "Access control service is unavailable.", 503) from exc


def patient_profiles_for_clinician(clinician_id: str) -> list[dict[str, str]]:
    """Return only profiles connected by an approved relationship."""

    patient_ids = patient_ids_for_clinician(clinician_id)
    if not patient_ids:
        return []
    try:
        result = (
            get_supabase_client().from_("user_profiles")
            .select("user_id,role,display_name,created_at,updated_at")
            .in_("user_id", patient_ids).eq("role", "patient").execute()
        )
        return [
            {
                key: str(row[key])
                for key in ("user_id", "role", "display_name", "created_at", "updated_at")
                if row.get(key) is not None
            }
            for row in _rows(result.data if result else None)
        ]
    except Exception as exc:
        logger.exception("Approved patient profiles could not be listed for clinician")
        raise _safe_error("AUTHORIZATION_UNAVAILABLE", "Access control service is unavailable.", 503) from exc


__all__ = [
    "create_request", "list_requests", "patient_ids_for_clinician",
    "patient_profiles_for_clinician", "respond_to_request", "revoke_relationship"
]
