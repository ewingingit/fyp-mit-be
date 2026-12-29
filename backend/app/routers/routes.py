"""Consolidated API router.

Every POST/GET endpoint is mounted in one place so the app entry point (and
any other caller) fetches a single router instead of importing individual
route modules.

Endpoints (prefix ``/api/v1``):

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
* ``GET    /calibrations/{calibration_id}``
"""

from __future__ import annotations

from fastapi import APIRouter

from .attempts import router as attempts_router
from .calibrations import router as calibrations_router
from .phrases import router as phrases_router

router = APIRouter()
router.include_router(attempts_router)
router.include_router(phrases_router)
router.include_router(calibrations_router)

__all__ = ["router"]
