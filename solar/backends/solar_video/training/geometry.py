"""Bind a packed forward pass to its latent grid without changing generation defaults."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import copy
from functools import wraps
from typing import Any, TypeVar, cast

from solar.backends.solar_video.data.contracts import PreencodedSample
from solar.backends.solar_video.data.packing import PackedSampleBatch

_Loss = TypeVar("_Loss", bound=Callable[..., Any])


def packed_grid(samples: Sequence[PreencodedSample]) -> tuple[int, int]:
    """Return the common latent grid and reject inconsistent targets or anchors."""
    if not samples:
        raise ValueError("forward_packed_loss requires at least one sample")
    grid = None
    for sample in samples:
        if sample.target_latents is None:
            raise ValueError(f"Training sample {sample.sample_id!r} missing target_latents")
        height, width = sample.target_latents.shape[-2:]
        if grid is not None and grid != (height, width):
            raise ValueError("All samples in a pack must have the same latent height and width")
        grid = (height, width)
        if sample.has_anchor and sample.anchor_latents.shape[-2:] != grid:
            raise ValueError(f"Anchor and target grids differ for {sample.sample_id!r}")
    assert grid is not None
    return grid


def use_packed_grid(loss: _Loss) -> _Loss:
    """Share the model and bounded, grid-keyed caches across different pack sizes."""

    @wraps(loss)
    def forward(core: Any, batch: PackedSampleBatch | Sequence[PreencodedSample], **kwargs: Any):
        samples = batch.samples if isinstance(batch, PackedSampleBatch) else batch
        grid = packed_grid(samples)
        if grid == (core.latent_height, core.latent_width):
            return loss(core, batch, **kwargs)
        # A shallow view leaves validation geometry intact even if the forward raises.
        view = copy(core)
        view.latent_height, view.latent_width = grid
        result = loss(view, batch, **kwargs)
        core.last_losses = view.last_losses
        return result

    return cast(_Loss, forward)
