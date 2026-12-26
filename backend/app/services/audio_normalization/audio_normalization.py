"""Secure ffmpeg normalization + trim for patient attempt recordings.

All processing happens in per-attempt temporary directories outside the source
repository.  ffmpeg is invoked with argument arrays, never a shell string, and
with a hard timeout.  Original recordings are not logged or printed.  Callers
remove temporary directories after evaluation.

Normalization target: 16 kHz, mono, signed 16-bit PCM WAV
(``pcm_s16le``), matching Agent 1 shared constants.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from ...core.constants import (
    AUDIO_CHANNELS,
    AUDIO_ENCODING,
    AUDIO_SAMPLE_RATE_HZ,
    AUDIO_SAMPLE_WIDTH_BITS,
)

FFMPEG_BINARY_ENV: Final[str] = "FFMPEG_BINARY"
FFPROBE_BINARY_ENV: Final[str] = "FFPROBE_BINARY"
FFMPEG_TIMEOUT_SECONDS: Final[int] = 60
MAX_UPLOAD_BYTES: Final[int] = 32 * 1024 * 1024
MAX_TOTAL_DURATION_MS: Final[float] = 120_000.0
MIN_TOTAL_DURATION_MS: Final[float] = 200.0
MIN_ACTIVE_DURATION_MS: Final[float] = 250.0
MIN_MFCC_FRAMES: Final[int] = 3
TRIM_CLAMP_TOLERANCE_MS: Final[float] = 250.0

SUPPORTED_RECORDING_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".m4a", ".aac", ".webm", ".wav"}
)
SUPPORTED_RECORDING_CONTENT_TYPES: Final[frozenset[str]] = frozenset(
    {
        "audio/m4a",
        "audio/mp4",
        "audio/aac",
        "audio/aacp",
        "audio/webm",
        "audio/webm;codecs=opus",
        "audio/wav",
        "audio/wave",
        "audio/x-wav",
        "audio/vnd.wave",
    }
)

SHARED_TEMP_DIR: Final[Path] = Path(
    os.environ.get("MIT_TEMP_DIR") or Path(tempfile.gettempdir()) / "mit-app"
).resolve()


class AudioNormalizationError(RuntimeError):
    """Safe audio validation/conversion error with a stable machine code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.safe_message = message


@dataclass(frozen=True)
class NormalizedAudio:
    """Validated 16 kHz mono PCM WAV output + duration."""

    path: Path
    duration_ms: float
    sample_count: int
    peak_rms: float


@dataclass(frozen=True)
class TrimWindow:
    """Clamped trim offsets in the *uploaded* recording, in milliseconds."""

    active_start_ms: float
    active_end_ms: float
    original_active_start_ms: float
    original_active_end_ms: float
    clamped: bool

    @property
    def duration_ms(self) -> float:
        return self.active_end_ms - self.active_start_ms


def shared_temp_directory() -> Path:
    """Return a shared temp/upload directory; never create temp files in repo."""

    SHARED_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    return SHARED_TEMP_DIR


def new_attempt_temp_directory(prefix: str = "mit-attempt-") -> Path:
    """Create a secure per-attempt temporary directory in shared temp space."""

    return Path(tempfile.mkdtemp(prefix=prefix, dir=shared_temp_directory()))


def ffmpeg_binary() -> str:
    """Resolve ffmpeg from explicit config or PATH; raise safe if unavailable."""

    configured = os.environ.get(FFMPEG_BINARY_ENV, "").strip()
    if configured:
        return configured
    found = shutil.which("ffmpeg")
    if not found:
        raise AudioNormalizationError(
            "FFMPEG_UNAVAILABLE",
            "Audio normalization requires ffmpeg, which is not available.",
        )
    return found


def ffprobe_binary() -> str | None:
    configured = os.environ.get(FFPROBE_BINARY_ENV, "").strip()
    if configured:
        return configured
    return shutil.which("ffprobe")


def suffix_for_recording(filename: str | None, content_type: str | None = None) -> str:
    """Validate source extension/MIME hints; actual decodability is tested later."""

    suffix = Path(filename or "").suffix.lower()
    if suffix in SUPPORTED_RECORDING_SUFFIXES:
        return suffix
    if suffix:
        raise AudioNormalizationError(
            "UNSUPPORTED_RECORDING",
            "Unsupported recording format; use .m4a/AAC, .webm/Opus, or .wav.",
        )

    cleaned_type = (content_type or "").split(";", 1)[0].strip().lower()
    if cleaned_type in {"audio/webm", "video/webm"}:
        return ".webm"
    if cleaned_type in {
        "audio/m4a",
        "audio/mp4",
        "audio/aac",
        "audio/aacp",
        "audio/x-m4a",
    }:
        return ".m4a"
    if cleaned_type in {
        "audio/wav",
        "audio/wave",
        "audio/x-wav",
        "audio/vnd.wave",
        "audio/pcm",
    }:
        return ".wav"
    raise AudioNormalizationError(
        "UNSUPPORTED_RECORDING",
        "Unsupported recording format; use .m4a/AAC, .webm/Opus, or .wav.",
    )


def safe_upload_size(size_bytes: int) -> None:
    if size_bytes <= 0:
        raise AudioNormalizationError("EMPTY_AUDIO", "Recording is empty.")
    if size_bytes > MAX_UPLOAD_BYTES:
        raise AudioNormalizationError(
            "AUDIO_TOO_LARGE",
            f"Recording exceeds the {MAX_UPLOAD_BYTES}-byte prototype upload limit.",
        )


def resolve_trim_window(
    active_start_ms: float,
    active_end_ms: float,
    recording_duration_ms: float,
    *,
    min_active_duration_ms: float = MIN_ACTIVE_DURATION_MS,
    clamp_tolerance_ms: float = TRIM_CLAMP_TOLERANCE_MS,
    reject_impossible: bool = True,
) -> TrimWindow:
    """Validate + safely clamp active trim bounds against actual duration.

    Raw metadata must satisfy ``0 <= active_start_ms <= active_end_ms``.
    Bounds slightly beyond measured duration are clamped; a start at/after EOF,
    an end at/before the start, non-finite values, or a window shorter than
    ``min_active_duration_ms`` after clamping is impossible and rejected.

    No scheduled pre-playback/post-buffer times are invented here; Phase 3/4
    callers pass Agent 2's verified ``active_start_ms`` / ``active_end_ms``.
    Phase 5 uses the same fields only as actual response start/end trim.
    """

    if not (math.isfinite(active_start_ms) and math.isfinite(active_end_ms)):
        raise AudioNormalizationError("INVALID_TRIM", "Trim offsets must be finite.")
    if not math.isfinite(recording_duration_ms) or recording_duration_ms < 0:
        raise AudioNormalizationError(
            "INVALID_AUDIO", "Could not determine recording duration."
        )
    if active_start_ms < 0 or active_end_ms < active_start_ms:
        raise AudioNormalizationError(
            "INVALID_TRIM",
            "active_end_ms must be greater than or equal to active_start_ms; offsets cannot be negative.",
        )

    original_start = float(active_start_ms)
    original_end = float(active_end_ms)
    duration = float(recording_duration_ms)
    clamped_start = original_start
    clamped_end = original_end
    changed = False

    if clamped_start > duration:
        if clamped_start - duration > clamp_tolerance_ms or reject_impossible:
            raise AudioNormalizationError(
                "INVALID_TRIM", "active_start_ms is beyond recording duration."
            )
        clamped_start = duration
        changed = True
    if clamped_end > duration:
        # Client monotonic stop time can slightly overshoot measured container
        # duration. Clamp safely to EOF, not to an invented later sample.
        clamped_end = duration
        changed = True
    if clamped_start > duration:
        clamped_start = duration
        changed = True
    clamped_start = max(0.0, min(clamped_start, duration))
    clamped_end = max(0.0, min(clamped_end, duration))
    if clamped_start != original_start or clamped_end != original_end:
        changed = True

    window_duration = clamped_end - clamped_start
    if reject_impossible and window_duration + 1e-6 < min_active_duration_ms:
        raise AudioNormalizationError(
            "AUDIO_TOO_SHORT",
            "Requested active recording window is empty or too short.",
        )
    if reject_impossible and original_start > duration + clamp_tolerance_ms:
        raise AudioNormalizationError(
            "INVALID_TRIM", "active_start_ms is beyond recording duration."
        )
    if reject_impossible and original_start >= duration:
        raise AudioNormalizationError(
            "INVALID_TRIM", "active_start_ms is at or beyond recording duration."
        )
    if reject_impossible and clamped_end - clamped_start <= 0:
        raise AudioNormalizationError(
            "INVALID_TRIM", "Requested trim range contains no audio."
        )

    return TrimWindow(
        active_start_ms=float(clamped_start),
        active_end_ms=float(clamped_end),
        original_active_start_ms=original_start,
        original_active_end_ms=original_end,
        clamped=changed,
    )


def normalize_audio(
    input_path: Path,
    output_path: Path,
    *,
    trim_start_ms: float | None = None,
    trim_end_ms: float | None = None,
    trim_start_seconds: float | None = None,  # compatibility alias
    trim_duration_seconds: float | None = None,
) -> NormalizedAudio:
    """Convert to 16 kHz mono 16-bit PCM WAV, optionally trimming first.

    ``trim_start_ms`` / ``trim_end_ms`` are offsets in the original upload.
    The caller is responsible for clamping them with :func:`resolve_trim_window`.
    Conversion + trim happens once; this function does not recursively trim an
    already trimmed output.
    """

    input_path = Path(input_path)
    output_path = Path(output_path)
    if not input_path.is_file() or input_path.stat().st_size <= 0:
        raise AudioNormalizationError("EMPTY_AUDIO", "Recording is empty.")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if trim_start_seconds is not None and trim_start_ms is None:
        trim_start_ms = trim_start_seconds * 1000.0
    if (
        trim_duration_seconds is not None
        and trim_end_ms is None
        and trim_start_ms is not None
    ):
        trim_end_ms = trim_start_ms + trim_duration_seconds * 1000.0

    command: list[str] = [
        ffmpeg_binary(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        os.fspath(input_path),
    ]

    if trim_start_ms is not None or trim_end_ms is not None:
        start_ms = max(0.0, float(trim_start_ms or 0.0))
        if trim_end_ms is None:
            raise AudioNormalizationError(
                "INVALID_TRIM", "trim_end_ms is required when trim_start_ms is set."
            )
        end_ms = float(trim_end_ms)
        if not (math.isfinite(start_ms) and math.isfinite(end_ms)) or end_ms < start_ms:
            raise AudioNormalizationError(
                "INVALID_TRIM", "Requested trim range is invalid."
            )
        duration_ms = max(0.0, end_ms - start_ms)
        command.extend(
            ["-ss", f"{start_ms / 1000.0:.6f}", "-t", f"{duration_ms / 1000.0:.6f}"]
        )

    command.extend(
        [
            "-vn",
            "-sn",
            "-dn",
            "-ac",
            str(AUDIO_CHANNELS),
            "-ar",
            str(AUDIO_SAMPLE_RATE_HZ),
            "-acodec",
            AUDIO_ENCODING,
            "-f",
            "wav",
            os.fspath(output_path),
        ]
    )

    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
            shell=False,
        )
    except FileNotFoundError as exc:
        raise AudioNormalizationError(
            "FFMPEG_UNAVAILABLE", "ffmpeg is not available."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioNormalizationError(
            "FFMPEG_TIMEOUT", "Audio normalization timed out."
        ) from exc
    except OSError as exc:
        raise AudioNormalizationError(
            "FFMPEG_FAILED", "Audio normalization could not run."
        ) from exc

    if completed.returncode != 0:
        # ffmpeg stderr may contain local paths; never return it to clients/logs.
        raise AudioNormalizationError(
            "INVALID_AUDIO", "Recording could not be decoded by ffmpeg."
        )
    return validate_normalized_wav(output_path)


def validate_normalized_wav(
    path: Path, *, min_duration_ms: float = 0.0
) -> NormalizedAudio:
    """Verify PCM format, sample rate, channels, non-empty finite duration."""

    path = Path(path)
    if not path.is_file() or path.stat().st_size <= 0:
        raise AudioNormalizationError(
            "EMPTY_OUTPUT", "Audio normalization produced no output."
        )

    try:
        with wave.open(os.fspath(path), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            frame_count = wav_file.getnframes()
            raw = wav_file.readframes(frame_count)
    except (wave.Error, OSError, EOFError) as exc:
        raise AudioNormalizationError(
            "INVALID_OUTPUT", "Audio normalization produced invalid WAV."
        ) from exc

    if channels != AUDIO_CHANNELS or sample_rate != AUDIO_SAMPLE_RATE_HZ:
        raise AudioNormalizationError(
            "INVALID_OUTPUT", "Normalized audio format does not match contract."
        )
    if sample_width != AUDIO_SAMPLE_WIDTH_BITS // 8:
        raise AudioNormalizationError(
            "INVALID_OUTPUT", "Normalized audio is not 16-bit PCM."
        )
    if frame_count <= 0 or not raw:
        raise AudioNormalizationError(
            "EMPTY_OUTPUT", "Audio normalization produced empty audio."
        )

    ints = np.frombuffer(raw, dtype="<i2")
    if ints.size == 0:
        raise AudioNormalizationError(
            "EMPTY_OUTPUT", "Audio normalization produced empty audio."
        )
    floats = ints.astype(np.float64) / float(2**15)
    if not np.all(np.isfinite(floats)):
        raise AudioNormalizationError(
            "INVALID_OUTPUT", "Normalized audio contains non-finite samples."
        )

    duration_ms = frame_count / float(sample_rate) * 1000.0
    if duration_ms + 1e-6 < min_duration_ms:
        raise AudioNormalizationError("AUDIO_TOO_SHORT", "Audio output is too short.")
    if duration_ms > MAX_TOTAL_DURATION_MS + 1000.0:
        raise AudioNormalizationError(
            "AUDIO_TOO_LONG", "Audio output exceeds prototype duration limit."
        )

    frame_len = max(1, int(0.025 * sample_rate))
    if ints.size >= frame_len:
        windows = floats[: ints.size - (ints.size % frame_len)].reshape(-1, frame_len)
        rms = (
            np.sqrt(np.mean(np.square(windows), axis=1))
            if windows.size
            else np.asarray([])
        )
    else:
        rms = np.asarray([float(np.sqrt(np.mean(np.square(floats))))])
    peak_rms = float(np.max(rms)) if rms.size else 0.0
    return NormalizedAudio(
        path=path,
        duration_ms=float(duration_ms),
        sample_count=int(frame_count),
        peak_rms=peak_rms,
    )


def read_normalized_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read validated PCM WAV into mono float samples + sample rate."""

    validate_normalized_wav(Path(path))
    with wave.open(os.fspath(path), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        raw = wav_file.readframes(wav_file.getnframes())
    ints = np.frombuffer(raw, dtype="<i2")
    return ints.astype(np.float64) / float(2**15), sample_rate


def source_duration_ms(input_path: Path) -> float | None:
    """Best-effort duration check using ffprobe when installed."""

    probe = ffprobe_binary()
    if probe is None:
        return None
    try:
        completed = subprocess.run(
            [
                probe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                os.fspath(input_path),
            ],
            check=False,
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
            shell=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    try:
        payload = json.loads(completed.stdout.decode("utf-8", errors="replace"))
        value = float(payload.get("format", {}).get("duration"))
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    return value * 1000.0 if math.isfinite(value) else None
