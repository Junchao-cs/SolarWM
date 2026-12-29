"""Prepare per-window image conditioning while writing a SolarVideo shard."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from solar.errors import DataContractError

from .segments import window_start_frames


def encode_window_anchors(
    meta: Mapping[str, Any],
    *,
    data_cfg: Mapping[str, Any],
    num_latents: int,
    read_frame: Callable[[int], Any],
    encode_frame: Callable[[Any], Any],
) -> dict[str, Any]:
    """Read only noninitial RGB frames and independently encode each as a still image.

    read_frame receives a zero-based source index on the preencoder's 24 Hz grid
    and must apply the same spatial transform as the video. encode_frame accepts
    a uint8 HWC tensor and returns a [C, 1, H/16, W/16] latent.
    """
    import torch

    starts = window_start_frames(meta, data_cfg=data_cfg, num_latents=num_latents)
    if not starts:
        return {}
    frames, anchors = [], []
    with torch.inference_mode():
        for i in starts:
            frame = torch.as_tensor(read_frame(i))
            if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != torch.uint8:
                raise DataContractError(f"Frame {i} must be an HWC uint8 RGB image")
            h, w = frame.shape[:2]
            if h < 32 or w < 32 or h % 32 or w % 32 or (frames and frame.shape != frames[0].shape):
                raise DataContractError(f"Invalid or inconsistent canvas at frame {i}")
            anchor = torch.as_tensor(encode_frame(frame))
            if anchor.shape != (int(data_cfg.get("latent_channels", 24)), 1, h // 16, w // 16):
                raise DataContractError(
                    f"Unexpected anchor shape at frame {i}: {tuple(anchor.shape)}"
                )
            # A streaming decoder may reuse its output buffers.
            frames.append(frame.to(device="cpu", copy=True))
            anchors.append(anchor.to(device="cpu", dtype=torch.bfloat16, copy=True))
    return {
        "window_start_frames": torch.tensor(starts, dtype=torch.long),
        "window_first_frames": torch.stack(frames),
        "window_anchor_latents": torch.stack(anchors),
    }
