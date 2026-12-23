"""PCM WAV encoding and muxing generated audio into an existing video stream."""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
import uuid
import wave
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _ffmpeg_executable(ffmpeg: str | None = None) -> str:
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        found = shutil.which("ffmpeg")
        if found:
            return found
        raise


def encode_wav(*, waveform: Any, sample_rate: int) -> bytes:
    import numpy as np

    value = waveform.detach().cpu().numpy() if hasattr(waveform, "detach") else np.asarray(waveform)
    if value.ndim != 2 or not np.isfinite(value).all() or sample_rate <= 0:
        raise ValueError("WAV waveform must be finite [channels,samples] at positive sample rate")
    pcm = np.rint(value.clip(-1, 1).T * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(value.shape[0])
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(pcm.tobytes())
    return buffer.getvalue()


def mux_audio_file(
    *,
    video_path: Path,
    wav_path: Path,
    output_path: Path | None = None,
    ffmpeg: str | None = None,
) -> Path:
    target = video_path if output_path is None else output_path
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f".{target.stem}.{uuid.uuid4().hex}.mux.mp4")
    try:
        subprocess.run(
            [
                _ffmpeg_executable(ffmpeg),
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-i",
                str(video_path),
                "-i",
                str(wav_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                str(part),
            ],
            check=True,
            capture_output=True,
        )
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target


def mux_audio(*, video: bytes, wav: bytes) -> bytes:
    """Retain all video frames even when audio ends slightly earlier."""
    with tempfile.TemporaryDirectory(prefix="solar-av-") as directory:
        root = Path(directory)
        video_path = root / "video.mp4"
        wav_path = root / "audio.wav"
        output_path = root / "output.mp4"
        video_path.write_bytes(video)
        wav_path.write_bytes(wav)
        mux_audio_file(video_path=video_path, wav_path=wav_path, output_path=output_path)
        return output_path.read_bytes()


def publish_audio_artifacts(
    *, artifacts: Mapping[str, bytes], destination: Path, slot: int, run_root: Path
) -> dict[str, str]:
    """Retain joint audio outside disposable validation staging."""
    from solar.runtime.create_only import write_file_create_only

    names = ("generated.wav", "generated-audio.safetensors")
    selected = {name: artifacts[name] for name in names if name in artifacts}
    if not selected:
        return {}
    directory = destination / "audio" / f"slot-{slot:06d}"
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, payload in selected.items():
        target = directory / name
        write_file_create_only(target, payload, error_type=RuntimeError, label="audio artifact")
        paths[name] = target.relative_to(run_root).as_posix()
    return paths
