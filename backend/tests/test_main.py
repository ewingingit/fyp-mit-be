"""Tests for application-level middleware and operational routes."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app


def test_session_creation_cors_preflight_allows_expo_web_origin() -> None:
    client = TestClient(app)

    response = client.options(
        "/api/v1/sessions",
        headers={
            "Origin": "http://localhost:8081",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200, response.text
    assert response.headers["access-control-allow-origin"] == "http://localhost:8081"
    assert "POST" in response.headers["access-control-allow-methods"].split(", ")
    assert "Content-Type" in response.headers["access-control-allow-headers"].split(
        ", "
    )


def test_health_liveness_route() -> None:
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "code": 200,
        "message": "Service is healthy.",
        "data": {"status": "ok"},
    }
