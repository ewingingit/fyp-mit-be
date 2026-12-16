"""FastAPI application skeleton.

Routers are intentionally not registered here.  Agent integration can attach
phrase/session/attempt routers under ``app.api.v1`` or equivalent without
changing the shared contracts in :mod:`backend.app.contracts`.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routers import attempts as attempts_router
from .routers import phrases as phrases_router

# Server-side convenience only; real environment variables still work. Never
# expose backend/.env or service-role credentials to Expo.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

_DEFAULT_CORS_ALLOWED_ORIGINS = [
    "http://localhost:8081",
    "http://127.0.0.1:8081",
    "http://localhost:19006",
    "http://127.0.0.1:19006",
]


def _cors_allowed_origins() -> list[str]:
    configured = os.environ.get("CORS_ALLOWED_ORIGINS", "").strip()
    if not configured:
        return _DEFAULT_CORS_ALLOWED_ORIGINS.copy()
    return [origin.strip() for origin in configured.split(",") if origin.strip()]


app = FastAPI(title="MIT Prototype API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/health")
def health() -> dict[str, str]:
    """Report process liveness; individual integrations have separate readiness checks."""
    return {"status": "ok"}


# Additive router registration only; shared contracts + synthesis are unchanged.
app.include_router(phrases_router.router)
app.include_router(attempts_router.router)
