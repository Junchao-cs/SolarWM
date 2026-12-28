"""Data-ward Flow Matching, Inverse CFG, and masked audio-video objectives."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from solar.backends.solar_video.modeling.flow import shift_sigma


def slice_image_only_prompt(
    prompt: torch.Tensor, tags: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice Qwen3-VL prompt embeddings up through the final vision token (`tag == 0`).

    Because Qwen3-VL uses strictly causal self-attention and sequential 3D position IDs,
    hidden states up through `<|vision_end|>` are invariant to trailing caption text,
    producing the exact empty-caption image-conditioned prompt without re-running Qwen3-VL.
    """

    if tags.ndim != 1:
        raise ValueError(f"text_token_tags must be 1D, got shape {tuple(tags.shape)}")
    if prompt.ndim not in (2, 3) or prompt.shape[-2] != tags.shape[0]:
        raise ValueError(
            f"prompt shape {tuple(prompt.shape)} does not align with tags {tuple(tags.shape)}"
        )
    vision_indices = torch.nonzero(tags == 0, as_tuple=False).reshape(-1)
    if vision_indices.numel() == 0:
        raise ValueError("image_only inverse_cfg requires vision tokens (tag == 0) in prompt")
    first_vision = int(vision_indices[0].item())
    last_vision = int(vision_indices[-1].item())
    if last_vision - first_vision + 1 != int(vision_indices.numel()):
        raise ValueError("vision token span (tag == 0) must be contiguous for image_only uc")
    end = last_vision + 1
    if prompt.ndim == 2:
        return prompt[:end, :].contiguous(), tags[:end].contiguous()
    return prompt[:, :end, :].contiguous(), tags[:, :end].contiguous() if tags.ndim == 2 else tags[
        :end
    ].contiguous()


def inverse_cfg_velocity(
    cond_velocity: torch.Tensor,
    uncond_velocity: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """Compute Inverse CFG velocity in FP32: ``v_tilde = (v_c + (s - 1) * sg(v_uc)) / s``.

    Stop-gradient on ``uncond_velocity`` prevents pushing the unconditional branch away,
    while dividing by ``s`` keeps loss scale and gradient norm matched to standard FM.
    """

    s = float(scale)
    cond_f = cond_velocity.float()
    if s <= 1.0:
        return cond_f
    return (cond_f + (s - 1.0) * uncond_velocity.detach().float()) / s


def masked_feature_mse(
    *,
    prediction: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor | None,
) -> torch.Tensor:
    """Compute weighted feature-mean MSE over valid audio steps; returns 0 when weights sum to 0."""

    diff_sq = (prediction.float() - target.float()).square()
    if weights is None:
        return diff_sq.mean()
    w = weights.to(device=diff_sq.device, dtype=torch.float32)
    while w.ndim < diff_sq.ndim:
        w = w.unsqueeze(-1)
    w_expanded = w.expand_as(diff_sq)
    denom = w_expanded.sum()
    if float(denom.detach().item()) <= 0.0:
        return diff_sq.sum() * 0.0
    return (diff_sq * w_expanded).sum() / denom


def supervised_mean_scale(*, sample_count: float, supervised_weight: float) -> float:
    """Rescale global-batch audio gradient when only a subset of samples carry audio."""

    if supervised_weight <= 0.0 or sample_count <= 0.0:
        return 0.0
    return float(sample_count) / float(supervised_weight)


def joint_flow_matching_loss(
    *,
    velocity_fn: Callable[
        [tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        tuple[torch.Tensor, torch.Tensor],
    ],
    clean: tuple[torch.Tensor, torch.Tensor],
    noise: tuple[torch.Tensor, torch.Tensor],
    base_sigmas: tuple[torch.Tensor, torch.Tensor],
    audio_valid: torch.Tensor | None,
    audio_scale: float = 1.0,
    audio_weight: float = 0.3,
    shifts: tuple[float, float] = (12.0, 3.0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Standard joint data-ward Flow Matching loss for video + masked stereo audio."""

    sigmas = tuple(
        shift_sigma(s.float(), shift) for s, shift in zip(base_sigmas, shifts, strict=True)
    )
    noisy = tuple((1.0 - s) * c + s * n for s, c, n in zip(sigmas, clean, noise, strict=True))
    model_times = tuple(1.0 - s for s in sigmas)
    pred_v, pred_a = velocity_fn(noisy, model_times)
    targets = tuple(c.float() - n.float() for c, n in zip(clean, noise, strict=True))

    video_loss = F.mse_loss(pred_v.float(), targets[0])
    audio_loss = masked_feature_mse(prediction=pred_a, target=targets[1], weights=audio_valid)
    total = video_loss + float(audio_weight) * float(audio_scale) * audio_loss
    return total, video_loss, audio_loss


__all__ = [
    "inverse_cfg_velocity",
    "joint_flow_matching_loss",
    "masked_feature_mse",
    "slice_image_only_prompt",
    "supervised_mean_scale",
]
