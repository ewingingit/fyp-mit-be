"""Shared pytest fixtures for the MIT backend test suite."""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from backend.app.constants import API_V1_PREFIX, T_BEAT_MS  # noqa: E402
from backend.app.routers import phrases as phrases_router_module  # noqa: E402
from backend.app.services import synthesis_jobs as synthesis_jobs_module  # noqa: E402


class FakePostgrestResponse:
    def __init__(self, data: Any) -> None:
        self.data = data


class FakePhrasesQuery:
    def __init__(self, client: "FakeSupabaseClient", table: str) -> None:
        self.client = client
        self.table = table
        self.operation = "select"
        self.payload: Any = None
        self.filters: list[tuple[str, str, Any]] = []
        self.limit_value: int | None = None
        self.single_flag: bool = False

    def select(self, *args: Any, **kwargs: Any) -> "FakePhrasesQuery":
        return self

    def insert(self, payload: Any) -> "FakePhrasesQuery":
        self.operation = "insert"
        self.payload = payload
        return self

    def update(self, payload: Any) -> "FakePhrasesQuery":
        self.operation = "update"
        self.payload = payload
        return self

    def eq(self, column: str, value: Any) -> "FakePhrasesQuery":
        self.filters.append(("eq", column, value))
        return self

    def ilike(self, column: str, value: Any) -> "FakePhrasesQuery":
        self.filters.append(("ilike", column, value))
        return self

    def limit(self, count: int) -> "FakePhrasesQuery":
        self.limit_value = count
        return self

    def order(self, *args: Any, **kwargs: Any) -> "FakePhrasesQuery":
        return self

    def single(self) -> "FakePhrasesQuery":
        self.single_flag = True
        return self

    def maybe_single(self) -> "FakePhrasesQuery":
        self.single_flag = True
        return self

    def execute(self) -> FakePostgrestResponse:
        rows = list(self.client._table(self.table))
        if self.operation == "insert":
            row = dict(self.payload or {})
            row.setdefault("id", str(uuid4()))
            row.setdefault("created_at", datetime.now(UTC).isoformat())
            self.client._table(self.table).append(row)
            return FakePostgrestResponse(row if self.single_flag else [row])

        if self.operation == "update":
            matches = [
                row
                for row in self.client._table(self.table)
                if all(str(row.get(col)) == str(val) for _, col, val in self.filters)
            ]
            for row in matches:
                row.update(self.payload or {})
            return FakePostgrestResponse(matches if self.single_flag else matches)

        for operation, column, value in self.filters:
            if operation == "eq":
                rows = [row for row in rows if str(row.get(column)) == str(value)]
            elif operation == "ilike":
                rows = [
                    row
                    for row in rows
                    if str(row.get(column, "")).strip().lower() == str(value).strip().lower()
                ]
        if self.limit_value is not None:
            rows = rows[: self.limit_value]
        if self.single_flag:
            return FakePostgrestResponse(rows[0] if rows else None)
        return FakePostgrestResponse(rows)


class FakeStorage:
    def __init__(self) -> None:
        self.uploads: dict[str, bytes] = {}
        self.removed: list[list[str]] = []

    def from_(self, bucket: str) -> "FakeStorage":
        return self

    def upload(self, path: str, file: Any, options: Any = None) -> dict:
        self.uploads[path] = bytes(file) if not isinstance(file, (bytes, bytearray)) else bytes(file)
        return {"ok": True}

    def remove(self, paths: list[str]) -> list[bool]:
        self.removed.append(list(paths))
        if paths:
            self.uploads.pop(paths[0], None)
        return [True]

    def download(self, path: str) -> bytes:
        if path not in self.uploads:
            raise RuntimeError("Storage object not found.")
        return self.uploads[path]


class FakeSupabaseClient:
    def __init__(self) -> None:
        self.tables: dict[str, list[dict]] = {}
        self.storage = FakeStorage()

    def _table(self, table: str) -> list[dict]:
        return self.tables.setdefault(table, [])

    def from_(self, table: str) -> FakePhrasesQuery:
        return FakePhrasesQuery(self, table)


@pytest.fixture
def app() -> FastAPI:
    application = FastAPI()
    application.include_router(phrases_router_module.router)
    return application


@pytest.fixture
def client(app: FastAPI, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    fake_client = FakeSupabaseClient()
    monkeypatch.setattr(phrases_router_module, "get_supabase_client", lambda: fake_client)
    monkeypatch.setattr(synthesis_jobs_module, "get_supabase_client", lambda: fake_client)
    monkeypatch.setenv("OPENUTAU_SINGER", "test-voicebank")
    monkeypatch.setenv("OPENUTAU_PHONEMIZER", "en")
    monkeypatch.setenv("OPENUTAU_RENDERER", "DIFFSINGER")
    monkeypatch.setenv("OPENUTAU_PROJECT_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("OPENUTAU_AUDIO_IMPORT_DIR", str(tmp_path / "audio"))
    return TestClient(app)
