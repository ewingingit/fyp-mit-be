"""Supabase persistence for vocal calibrations (service-role access only)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Final, Protocol

from ...core.constants import AUDIO_MIME_TYPE, CALIBRATIONS_BUCKET
from ...db.schemas import VocalCalibration
from ...supabase_client import get_supabase_client

CALIBRATION_TABLE: Final[str] = "vocal_calibrations"

CALIBRATION_SELECT_COLUMNS: Final[str] = (
    "id,patient_id,vowel,f0_hz,low_hz,high_hz,interval_semitones,voiced_ratio,"
    "stability_semitones,voiced_frame_count,recording_duration_ms,"
    "recording_path,extractor_version,created_at"
)


class CalibrationRepositoryError(RuntimeError):
    """Safe calibration repository failure; raw DB details are not returned."""


class CalibrationRepositoryUnavailable(CalibrationRepositoryError):
    """Supabase/storage is unavailable or returned an invalid row."""


class CalibrationRepository(Protocol):
    def get_calibration(self, calibration_id: str) -> VocalCalibration | None: ...
    def list_calibrations(self, patient_ids: Sequence[str]) -> list[VocalCalibration]: ...
    def insert_calibration(self, payload: Mapping[str, Any]) -> VocalCalibration: ...
    def upload_calibration_recording(self, object_path: str, wav_bytes: bytes) -> None: ...
    def remove_calibration_recording(self, object_path: str) -> None: ...


def calibration_from_row(row: Mapping[str, Any]) -> VocalCalibration:
    """Shape a Supabase vocal_calibrations row into a VocalCalibration model."""

    vowel_raw = str(row.get("vowel") or "aah")
    vowel = vowel_raw if vowel_raw in ("aah", "uhh") else "aah"
    return VocalCalibration(
        id=str(row.get("id") or ""),
        patient_id=_optional_str(row.get("patient_id")),
        vowel=vowel,  # type: ignore[arg-type]
        f0_hz=float(row.get("f0_hz") or 0.0),
        low_hz=float(row.get("low_hz") or 0.0),
        high_hz=float(row.get("high_hz") or 0.0),
        interval_semitones=_optional_float(row.get("interval_semitones"), 3.0),
        voiced_ratio=_optional_float(row.get("voiced_ratio")),
        stability_semitones=_optional_float(row.get("stability_semitones")),
        voiced_frame_count=_optional_int(row.get("voiced_frame_count")),
        recording_duration_ms=_optional_float(row.get("recording_duration_ms")),
        recording_path=_optional_str(row.get("recording_path")),
        extractor_version=_optional_str(row.get("extractor_version")),
        created_at=str(row.get("created_at") or datetime.now(UTC).isoformat()),
    )


class SupabaseCalibrationRepository:
    """Thin validated Supabase client wrapper for vocal calibrations."""

    def __init__(self, client: Any | None = None) -> None:
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            return get_supabase_client()
        except Exception as exc:
            raise CalibrationRepositoryUnavailable(
                "Supabase persistence is unavailable."
            ) from exc

    def get_calibration(self, calibration_id: str) -> VocalCalibration | None:
        try:
            response = (
                self.client.from_(CALIBRATION_TABLE)
                .select(CALIBRATION_SELECT_COLUMNS)
                .eq("id", calibration_id)
                .maybe_single()
                .execute()
            )
            data = response.data if response else None
        except Exception as exc:
            raise CalibrationRepositoryUnavailable(
                "Supabase persistence is unavailable."
            ) from exc
        if data is None:
            return None
        if isinstance(data, list):
            return calibration_from_row(data[0]) if data else None
        if isinstance(data, Mapping):
            return calibration_from_row(data)
        raise CalibrationRepositoryUnavailable(
            "Supabase returned an invalid calibration row."
        )

    def list_calibrations(self, patient_ids: Sequence[str]) -> list[VocalCalibration]:
        ids = [str(patient_id) for patient_id in patient_ids if patient_id]
        if not ids:
            return []
        try:
            response = (
                self.client.from_(CALIBRATION_TABLE)
                .select(CALIBRATION_SELECT_COLUMNS)
                .in_("patient_id", ids)
                .order("created_at", desc=True)
                .execute()
            )
            data = response.data if response else None
        except Exception as exc:
            raise CalibrationRepositoryUnavailable(
                "Supabase persistence is unavailable."
            ) from exc
        return [calibration_from_row(row) for row in _rows(data)]

    def insert_calibration(self, payload: Mapping[str, Any]) -> VocalCalibration:
        try:
            response = (
                self.client.from_(CALIBRATION_TABLE)
                .insert(dict(payload))
                .select(CALIBRATION_SELECT_COLUMNS)
                .single()
                .execute()
            )
            data = response.data if response else None
        except Exception as exc:
            raise CalibrationRepositoryUnavailable(
                "Supabase persistence is unavailable."
            ) from exc
        row = _single_row(data)
        if row is None:
            raise CalibrationRepositoryUnavailable(
                "Supabase returned no created calibration."
            )
        return calibration_from_row(row)

    def upload_calibration_recording(self, object_path: str, wav_bytes: bytes) -> None:
        if not wav_bytes:
            raise CalibrationRepositoryUnavailable(
                "Cannot upload an empty calibration recording."
            )
        try:
            self.client.storage.from_(CALIBRATIONS_BUCKET).upload(  # type: ignore[call-arg]
                object_path,
                wav_bytes,
                {"content-type": AUDIO_MIME_TYPE, "x-upsert": "false"},
            )
        except Exception as exc:
            raise CalibrationRepositoryUnavailable(
                "Supabase storage upload failed."
            ) from exc

    def remove_calibration_recording(self, object_path: str) -> None:
        try:
            self.client.storage.from_(CALIBRATIONS_BUCKET).remove([object_path])
        except Exception:  # noqa: BLE001,S110 - best-effort cleanup
            pass


class InMemoryCalibrationRepository:
    """Contract-compatible in-memory repository for tests + local mocking."""

    def __init__(self) -> None:
        self.calibrations: dict[str, dict[str, Any]] = {}
        self.recordings: dict[str, bytes] = {}

    def get_calibration(self, calibration_id: str) -> VocalCalibration | None:
        row = self.calibrations.get(calibration_id)
        return calibration_from_row(row) if row is not None else None

    def list_calibrations(self, patient_ids: Sequence[str]) -> list[VocalCalibration]:
        ids = {str(patient_id) for patient_id in patient_ids if patient_id}
        if not ids:
            return []
        rows = [
            row
            for row in self.calibrations.values()
            if str(row.get("patient_id") or "") in ids
        ]
        rows.sort(key=lambda row: str(row.get("created_at") or ""), reverse=True)
        return [calibration_from_row(row) for row in rows]

    def insert_calibration(self, payload: Mapping[str, Any]) -> VocalCalibration:
        row = dict(payload)
        self.calibrations[str(row["id"])] = row
        return calibration_from_row(row)

    def upload_calibration_recording(self, object_path: str, wav_bytes: bytes) -> None:
        if not wav_bytes:
            raise CalibrationRepositoryUnavailable("Cannot upload empty recording.")
        self.recordings[object_path] = bytes(wav_bytes)

    def remove_calibration_recording(self, object_path: str) -> None:
        self.recordings.pop(object_path, None)


def _single_row(data: Any) -> dict[str, Any] | None:
    if isinstance(data, list):
        return data[0] if data and isinstance(data[0], dict) else None
    return data if isinstance(data, dict) else None


def _rows(data: Any) -> list[Mapping[str, Any]]:
    if isinstance(data, Mapping):
        return [data]
    return [row for row in data if isinstance(row, Mapping)] if isinstance(data, list) else []


def _optional_str(value: Any) -> str | None:
    return str(value) if value else None


def _optional_float(value: Any, default: float | None = None) -> float | None:
    if value is None or isinstance(value, bool):
        return default
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    if not (numeric == numeric) or numeric in (float("inf"), float("-inf")):
        return default
    return numeric


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


__all__ = [
    "CALIBRATION_SELECT_COLUMNS",
    "CALIBRATION_TABLE",
    "CalibrationRepository",
    "CalibrationRepositoryError",
    "CalibrationRepositoryUnavailable",
    "InMemoryCalibrationRepository",
    "SupabaseCalibrationRepository",
    "calibration_from_row",
]
