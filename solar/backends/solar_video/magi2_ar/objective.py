"""AV flow matching with full-window normalization across sequence shards."""

from __future__ import annotations

import torch

from ..training.objectives import scheduled_inverse_cfg


def local_losses(prediction, blank, batch, rank, cfg):
    start = len(prediction) * rank
    index = slice(start, start + len(prediction))
    losses = []
    for modality, width, key in ((0, 48, "scale"), (1, 64, "audio_scale")):
        valid = (batch.mod == modality) & (batch.sigma > 0)
        pred = prediction[:, :width]
        if blank is not None:
            pred = scheduled_inverse_cfg(
                pred,
                blank[:, :width],
                batch.sigma[index, None],
                scale=cfg[key],
                sigma_min=cfg["sigma_min"],
            )
        error = (pred.float() - batch.target[index, :width]).square().mean(-1)
        losses.append((error * valid[index]).sum() / valid.sum().clamp_min(1))
    return torch.stack(losses)
