"""Tests for the synthesis-job lifecycle (FR-06/08)."""

from __future__ import annotations


def test_job_lifecycle_list_and_get(client) -> None:
    created = client.post("/api/v1/phrases", json={"text": "Sleepy"})
    assert created.status_code == 202, created.text
    job_id = created.json()["job_id"]
    phrase_id = created.json()["phrase_id"]

    detail = client.get(f"/api/v1/synthesis-jobs/{job_id}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["status"] == "awaiting_render"
    assert detail.json()["job_id"] == job_id
    assert detail.json()["phrase_id"] == phrase_id

    listing = client.get("/api/v1/synthesis-jobs")
    assert listing.status_code == 200
    assert job_id in [job["job_id"] for job in listing.json()]


def test_get_unknown_job_returns_404(client) -> None:
    response = client.get("/api/v1/synthesis-jobs/11111111-1111-4111-8111-111111111111")
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "JOB_NOT_FOUND"
