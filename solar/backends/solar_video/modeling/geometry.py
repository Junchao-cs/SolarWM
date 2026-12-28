"""MiniMax-H3 VisualVAE / AudioVAE geometry and native 3D MM-RoPE grids.

Pure NumPy module so geometry and layout inspection never materialize PyTorch
or the 33B transformer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VideoAudioGeometry:
    """MiniMax-H3 joint video/audio codec and transformer patch geometry."""

    pixel_frames_per_chunk: int = 17
    latent_frames_per_chunk: int = 5
    latent_prefix_frames: int = 2
    vae_spatial_compression: int = 16
    transformer_patch: tuple[int, int, int] = (1, 2, 2)
    canvas_multiple: int = 32
    semantic_fps: int = 24
    audio_latents_per_second: int = 40
    audio_channels: int = 2
    rope_frame_rescale: float = 5.0 / 3.0
    rope_frames_per_latent: tuple[int, ...] = (1, 4, 4, 4, 4)


DEFAULT_GEOMETRY = VideoAudioGeometry()


def align_pixel_frames(
    num_frames: int,
    geometry: VideoAudioGeometry = DEFAULT_GEOMETRY,
) -> int:
    """Round ``num_frames`` up to the next valid ``17n + 5`` VisualVAE length."""

    if num_frames < 1:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    frames = int(num_frames)
    while frames % geometry.pixel_frames_per_chunk != geometry.latent_frames_per_chunk:
        frames += 1
    return frames


def pixel_frames_to_latent_frames(
    num_frames: int,
    geometry: VideoAudioGeometry = DEFAULT_GEOMETRY,
) -> int:
    """Map an exact ``17n + 5`` pixel clip length to ``5n + 2`` video latents."""

    fpc = geometry.pixel_frames_per_chunk
    lpc = geometry.latent_frames_per_chunk
    if num_frames < lpc or num_frames % fpc != lpc:
        raise ValueError(f"num_frames must have form {fpc}*n+{lpc}, got {num_frames}")
    return (num_frames - lpc) // fpc * lpc + geometry.latent_prefix_frames


def latent_frames_to_pixel_frames(
    num_latent_frames: int,
    geometry: VideoAudioGeometry = DEFAULT_GEOMETRY,
) -> int:
    """Map ``5n + 2`` video latents back to ``17n + 5`` decoded pixel frames."""

    prefix = geometry.latent_prefix_frames
    lpc = geometry.latent_frames_per_chunk
    if num_latent_frames < prefix or (num_latent_frames - prefix) % lpc != 0:
        raise ValueError(
            f"num_latent_frames must have form {lpc}*n+{prefix}, got {num_latent_frames}"
        )
    chunks = (num_latent_frames - prefix) // lpc
    return chunks * geometry.pixel_frames_per_chunk + lpc


def audio_latents_for_video(
    num_frames: int,
    *,
    fps: float = DEFAULT_GEOMETRY.semantic_fps,
    latents_per_second: int = DEFAULT_GEOMETRY.audio_latents_per_second,
) -> int:
    """Return per-channel AudioVAE steps for ``num_frames`` at 24 fps / 40 Hz (158f -> 263)."""

    if num_frames < 1 or fps <= 0 or latents_per_second <= 0:
        raise ValueError("num_frames, fps, and latents_per_second must be positive")
    return round(num_frames / fps * latents_per_second)


def audio_edge(chunk: int) -> int:
    """Cumulative audio steps at 5-latent video ``chunk`` boundary (28/28/29 cadence)."""

    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 0:
        raise ValueError(f"audio chunk index must be a non-negative int, got {chunk!r}")
    return chunk * 85 // 3


def audio_chunk_sizes(chunks: int) -> tuple[int, ...]:
    """Per-chunk audio step counts across ``chunks`` 5-latent streaming blocks."""

    return tuple(audio_edge(k + 1) - audio_edge(k) for k in range(chunks))


def chunk_clock_span() -> float:
    """Exact MM-RoPE rotary clock span of one 5-latent video / 28.33-step audio chunk."""

    return 85.0 / 3.0


def validate_canvas(height: int, width: int, *, multiple: int = 32) -> tuple[int, int]:
    if height <= 0 or width <= 0 or height % multiple != 0 or width % multiple != 0:
        raise ValueError(
            f"height and width must be positive multiples of {multiple}, got {(height, width)}"
        )
    return int(height), int(width)


def spatial_position_axis(dim: int, patch: int, sqrt_area: float) -> np.ndarray:
    """Endpoint-excluded spatial MM-RoPE coordinate axis scaled to 32."""

    if dim <= 0 or patch <= 0 or dim % patch != 0:
        raise ValueError(f"dim={dim} must be positive and divisible by patch={patch}")
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    return np.linspace(left, left + ratio, dim // patch, endpoint=False) * 32.0


def frame_position_grid(
    latent_height: int,
    latent_width: int,
    patch_h: int = 2,
    patch_w: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return flattened ``(h, w)`` coordinates ``[rows_per_frame, 2]`` and width axis."""

    sqrt_area = math.sqrt(latent_height * latent_width)
    height_grid = spatial_position_axis(latent_height, patch_h, sqrt_area)
    width_grid = spatial_position_axis(latent_width, patch_w, sqrt_area)
    grid_h, grid_w = np.meshgrid(height_grid, width_grid, indexing="ij")
    return np.stack((grid_h.reshape(-1), grid_w.reshape(-1)), axis=-1), width_grid


def temporal_position_grid(num_latent_frames: int, origin: float = 0.0) -> np.ndarray:
    """Return MiniMax-H3's ``5/3 * (1, 4, 4, 4, 4)`` non-uniform rotary time grid."""

    if num_latent_frames < 0:
        raise ValueError(f"num_latent_frames must be non-negative, got {num_latent_frames}")
    if num_latent_frames == 0:
        return np.empty((0,), dtype=np.float64)
    spans = np.asarray(
        [
            DEFAULT_GEOMETRY.rope_frame_rescale
            * DEFAULT_GEOMETRY.rope_frames_per_latent[
                idx % len(DEFAULT_GEOMETRY.rope_frames_per_latent)
            ]
            for idx in range(num_latent_frames)
        ],
        dtype=np.float64,
    )
    result = np.empty(num_latent_frames, dtype=np.float64)
    result[0] = float(origin)
    if num_latent_frames > 1:
        result[1:] = float(origin) + np.cumsum(spans[:-1])
    return result


__all__ = [
    "DEFAULT_GEOMETRY",
    "VideoAudioGeometry",
    "align_pixel_frames",
    "audio_chunk_sizes",
    "audio_edge",
    "audio_latents_for_video",
    "chunk_clock_span",
    "frame_position_grid",
    "latent_frames_to_pixel_frames",
    "pixel_frames_to_latent_frames",
    "spatial_position_axis",
    "temporal_position_grid",
    "validate_canvas",
]
