from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from backend.app.services.audio_normalization.audio_normalization import (
    AudioNormalizationError,
    normalize_audio,
    read_normalized_wav,
    resolve_trim_window,
    validate_normalized_wav,
)

SR = 16_000


def write_wav(
    path: Path, samples: np.ndarray, sample_rate: int = SR, channels: int = 1
) -> Path:
    pcm = np.clip(samples, -1, 1)
    if channels == 2:
        pcm = np.column_stack([pcm, pcm])
    wavfile.write(path, sample_rate, (pcm * 32767).astype("<i2"))
    return path


def tone(duration_s: float, f0: float = 220.0) -> np.ndarray:
    t = np.arange(int(duration_s * SR)) / SR
    return 0.2 * np.sin(2 * np.pi * f0 * t)


def test_real_ffmpeg_generated_wav_to_16k_mono_16bit_and_duration(
    tmp_path: Path,
) -> None:
    source_rate = 44_100
    t = np.arange(int(0.6 * source_rate)) / source_rate
    stereo = np.column_stack(
        [0.2 * np.sin(2 * np.pi * 220 * t), 0.2 * np.sin(2 * np.pi * 220 * t)]
    )
    source = tmp_path / "generated_stereo.wav"
    wavfile.write(source, source_rate, (stereo * 32767).astype("<i2"))
    output = tmp_path / "normalized.wav"
    result = normalize_audio(source, output)
    assert output.is_file()
    samples, sample_rate = read_normalized_wav(output)
    assert sample_rate == SR
    assert samples.ndim == 1
    assert result.duration_ms == pytest.approx(600, abs=25)
    with output.open("rb") as handle:
        assert handle.read(4) == b"RIFF"
    checked = validate_normalized_wav(output, min_duration_ms=500)
    assert checked.sample_count > 0


@pytest.mark.parametrize("extension,codec", [(".m4a", "aac"), (".webm", "libopus")])
def test_real_ffmpeg_synthetic_m4a_webm_shapes_if_tools_available(
    tmp_path: Path, extension: str, codec: str
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg not installed")
    source_wav = write_wav(tmp_path / "source.wav", tone(0.7), sample_rate=SR)
    source = tmp_path / f"android_or_web_recording{extension}"
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source_wav),
        "-vn",
        "-acodec",
        codec,
        str(source),
    ]
    completed = subprocess.run(
        command, check=False, capture_output=True, timeout=60, shell=False
    )
    if completed.returncode != 0:
        pytest.skip(
            f"ffmpeg cannot generate test {extension}; codec may be unavailable"
        )
    output = tmp_path / f"normalized{extension}.wav"
    result = normalize_audio(source, output)
    assert result.duration_ms == pytest.approx(700, abs=80)
    assert result.path.is_file()


def test_invalid_empty_short_output_and_unsupported_trim_fail_safely(
    tmp_path: Path,
) -> None:
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(AudioNormalizationError):
        normalize_audio(empty, tmp_path / "empty_out.wav")
    invalid = tmp_path / "invalid.wav"
    invalid.write_bytes(b"not really audio")
    with pytest.raises(AudioNormalizationError):
        normalize_audio(invalid, tmp_path / "invalid_out.wav")

    with pytest.raises(AudioNormalizationError):
        validate_normalized_wav(tmp_path / "does_not_exist.wav")


def test_trim_clamp_and_reject_impossible_ranges_leading_trailing() -> None:
    # 1000ms lead-in + 500ms active + 2000ms trailing/post buffer.
    trim = resolve_trim_window(1000, 1500, 3500, min_active_duration_ms=250)
    assert trim.active_start_ms == 1000
    assert trim.active_end_ms == 1500
    leading = resolve_trim_window(0, 500, 1000, min_active_duration_ms=250)
    assert leading.active_start_ms == 0
    trailing = resolve_trim_window(500, 1000, 1000, min_active_duration_ms=250)
    assert trailing.active_end_ms == 1000
    clamped = resolve_trim_window(500, 1100, 1000, min_active_duration_ms=250)
    assert clamped.active_end_ms == 1000
    assert clamped.clamped is True

    for start, end in [(-1, 500), (500, 499), (1100, 1200), (0, 100), (900, 1000)]:
        with pytest.raises(AudioNormalizationError):
            resolve_trim_window(start, end, 1000, min_active_duration_ms=250)
    with pytest.raises(AudioNormalizationError):
        resolve_trim_window(float("nan"), 500, 1000)
    with pytest.raises(AudioNormalizationError):
        resolve_trim_window(0, float("inf"), 1000)


def test_real_ffmpeg_trim_removes_leading_and_trailing_not_inside(
    tmp_path: Path,
) -> None:
    lead = np.zeros(int(0.4 * SR))
    active_part1 = tone(0.2)
    inside_gap = np.zeros(int(0.1 * SR))
    active_part2 = tone(0.2, f0=330.0)
    trailing = np.zeros(int(0.4 * SR))
    source = write_wav(
        tmp_path / "lead_inside_trailing.wav",
        np.concatenate([lead, active_part1, inside_gap, active_part2, trailing]),
    )
    output = tmp_path / "trimmed.wav"
    normalize_audio(source, output, trim_start_ms=400, trim_end_ms=900)
    samples, _sr = read_normalized_wav(output)
    assert len(samples) / SR * 1000 == pytest.approx(500, abs=40)
    # Inside-syllable/inter-syllable silence remains in output; only outer
    # leading + trailing regions were removed.
    assert np.max(np.abs(samples[int(0.21 * SR) : int(0.24 * SR)])) < 0.03


def test_web_android_upload_shapes_and_filenames_are_not_extension_only(
    tmp_path: Path,
) -> None:
    from backend.app.services.audio_normalization.audio_normalization import suffix_for_recording

    assert suffix_for_recording("android_recording.m4a", "audio/mp4") == ".m4a"
    assert (
        suffix_for_recording("web_recording.webm", "audio/webm;codecs=opus") == ".webm"
    )
    assert suffix_for_recording("recorder.wav", "audio/wav") == ".wav"
    with pytest.raises(AudioNormalizationError):
        suffix_for_recording("recording.txt", "text/plain")
    # Content type alone can identify actual web/android formats when filename
    # lacks a supported suffix, but actual ffmpeg decoding still must succeed.
    assert suffix_for_recording("recording", "audio/webm") == ".webm"
    assert suffix_for_recording("recording", "audio/mp4") == ".m4a"
