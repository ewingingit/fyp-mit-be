"""Consolidated API router.

Every POST/GET endpoint is mounted in one place so the app entry point (and
any other caller) fetches a single router instead of importing individual
route modules.

Endpoints (prefix ``/api/v1``):

    * ``GET    /profile``
    * ``PATCH  /profile``
    * ``POST   /clinician-patient-requests``
    * ``GET    /clinician-patient-requests``
    * ``POST   /clinician-patient-requests/{request_id}/approve``
    * ``POST   /clinician-patient-requests/{request_id}/reject``
    * ``DELETE /clinician-patient-relationships/{clinician_id}``
    * ``GET    /patients``
    * ``POST   /sessions``
* ``GET    /sessions/{session_id}``
* ``POST   /sessions/{session_id}/attempts``
* ``GET    /attempts/{attempt_id}``
* ``POST   /attempts/{attempt_id}/override``
* ``POST   /phrases``
* ``POST   /phrases/preview``
* ``GET    /phrases``
* ``GET    /phrases/{phrase_id}/reference-audio``
* ``POST   /calibrations``
* ``GET    /calibrations``
* ``GET    /calibrations/{calibration_id}``
"""

from __future__ import annotations

from fastapi import APIRouter

from .attempts import router as attempts_router
from .auth import router as auth_router
from .calibrations import router as calibrations_router
from .phrases import router as phrases_router
from .profile import router as profile_router
from .relationships import router as relationships_router

router = APIRouter()
router.include_router(auth_router)
router.include_router(profile_router)
router.include_router(relationships_router)
router.include_router(attempts_router)
router.include_router(phrases_router)
router.include_router(calibrations_router)

__all__ = ["router"]
