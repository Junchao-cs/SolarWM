"""Joint conditional flow matching with modality-specific noise schedules.

Follows Flow Matching, arXiv:2210.02747v2, Section 4.1, equations 20-23:
linear noise-to-data paths and a data-ward velocity target. Both modalities
share a base noise time; fractional audio validity excludes missing supervision.
There is exactly one model call, with no endpoint-time conditioning.
"""

from __future__ import annotations

from typing import Any

from solar.training.anyflow import apply_timestep_shift
from solar.training.masked_objective import masked_feature_mse


def joint_flow_matching_loss(
    *,
    velocity: Any,
    clean: tuple[Any, Any],
    noise: tuple[Any, Any],
    time: Any,
    audio_valid: Any,
    audio_scale: float,
    audio_weight: float,
    shifts: tuple[float, float] = (12.0, 3.0),
) -> tuple[Any, Any, Any]:
    """Return total, video and unscaled valid-audio losses for one logical sample.

    ``time`` is a shared scalar or two tensors broadcastable to their modalities,
    allowing matched chunk times with different video/audio temporal lengths.
    """

    import math

    if len(shifts) != 2 or any(not math.isfinite(s) or s <= 0 for s in shifts):
        raise ValueError("joint flow requires two positive finite modality shifts")
    times = time if isinstance(time, tuple) else (time, time)
    sigmas = tuple(apply_timestep_shift(t, shift) for t, shift in zip(times, shifts, strict=True))
    noisy = tuple((1 - s) * c + s * n for s, c, n in zip(sigmas, clean, noise, strict=True))
    predicted = velocity(noisy, tuple(1 - s for s in sigmas))
    targets = tuple(c - n for c, n in zip(clean, noise, strict=True))
    video = (predicted[0].float() - targets[0].float()).square().mean()
    audio = masked_feature_mse(prediction=predicted[1], target=targets[1], weights=audio_valid)
    return video + audio_weight * audio_scale * audio, video, audio
