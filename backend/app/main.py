"""FastAPI application skeleton.

All POST/GET endpoints are registered through the consolidated router in
:mod:`backend.app.routers.routes`.  Every JSON response (success or error)
is wrapped in the standard ``{code, message, data}`` envelope defined by
:class:`backend.app.models.dto.ApiResponse`.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .core.config import config
from .routers.routes import router as api_router

logger = logging.getLogger(__name__)

app = FastAPI(title=config.app_name, version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Render FastAPI ``HTTPException`` in the standard envelope."""
    detail = exc.detail
    if isinstance(detail, dict) and "code" in detail and "message" in detail:
        message = f"{detail['code']}: {detail['message']}"
    elif isinstance(detail, str):
        message = detail
    else:
        message = str(detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"code": exc.status_code, "message": message, "data": None},
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Render body/param validation errors in the standard envelope."""
    parts: list[str] = []
    for error in exc.errors():
        loc = ".".join(str(part) for part in error.get("loc", []))
        msg = str(error.get("msg", ""))
        parts.append(f"{loc}: {msg}" if loc else msg)
    message = "VALIDATION_ERROR: " + ("; ".join(parts) if parts else "Invalid request.")
    return JSONResponse(
        status_code=422,
        content={"code": 422, "message": message, "data": None},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Render any unhandled error in the standard envelope."""
    logger.exception("Unhandled error handling %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"code": 500, "message": "INTERNAL_ERROR: Internal server error.", "data": None},
    )


@app.get("/health")
def health():
    """Report process liveness; individual integrations have separate readiness checks."""
    return {"code": 200, "message": "Service is healthy.", "data": {"status": "ok"}}


# Consolidated router registration only; shared contracts + synthesis are unchanged.
app.include_router(api_router)
