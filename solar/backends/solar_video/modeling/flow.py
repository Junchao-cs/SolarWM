"""Data-ward Rectified Flow math and shifted sigma schedules for MiniMax-H3.

Convention:
- Forward interpolation: ``x_t = t * x_0 + (1 - t) * noise``, with ``t = 1 - sigma``.
  ``t = 1`` (``sigma = 0``) is clean data; ``t = 0`` (``sigma = 1``) is pure Gaussian noise.
- Data-ward velocity target: ``v = x_0 - noise``.
- Clean sample prediction: ``x_0_hat = x_t + (1 - t) * v = x_t + sigma * v``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FlowSchedule:
    """Descending shifted sigma grid ``[N+1]`` (ending at 0) and model timesteps ``[N]``."""

    sigmas: Any
    timesteps: Any


def _is_torch(x: Any) -> bool:
    return type(x).__module__.startswith("torch")


def _broadcast_time(value: Any, sample: Any) -> Any:
    if _is_torch(sample):
        import torch

        t = torch.as_tensor(value, device=sample.device, dtype=sample.dtype)
        while t.ndim < sample.ndim:
            t = t.unsqueeze(-1)
        return t
    import numpy as np

    arr = np.asarray(sample)
    t_np = np.asarray(value, dtype=arr.dtype)
    while t_np.ndim < arr.ndim:
        t_np = np.expand_dims(t_np, axis=-1)
    return t_np


def shift_sigma(sigma: Any, shift: float) -> Any:
    """Apply rational timestep shift ``s * sigma / (1 + (s - 1) * sigma)``."""

    if shift <= 0 or not (shift < float("inf")):
        raise ValueError(f"shift must be finite and positive, got {shift}")
    if shift == 1.0:
        return sigma
    return float(shift) * sigma / (1.0 + (float(shift) - 1.0) * sigma)


def scale_noise(clean: Any, noise: Any, timestep: Any) -> Any:
    """Forward flow ``x_t = t * clean + (1 - t) * noise`` where ``t = 1 - sigma``."""

    if clean.shape != noise.shape:
        raise ValueError(f"clean/noise shapes must match, got {clean.shape} vs {noise.shape}")
    t = _broadcast_time(timestep, clean)
    return t * clean + (1.0 - t) * noise


def velocity_target(clean: Any, noise: Any) -> Any:
    """Data-ward velocity target ``clean - noise``."""

    if clean.shape != noise.shape:
        raise ValueError(f"clean/noise shapes must match, got {clean.shape} vs {noise.shape}")
    return clean - noise


def predict_clean_sample(noisy: Any, velocity: Any, timestep: Any) -> Any:
    """Recover ``x_0 = x_t + (1 - t) * velocity``."""

    if noisy.shape != velocity.shape:
        raise ValueError(f"noisy/velocity shapes must match, got {noisy.shape} vs {velocity.shape}")
    sigma = 1.0 - _broadcast_time(timestep, noisy)
    return noisy + sigma * velocity


def sample_shifted_timestep(
    shape: int | tuple[int, ...],
    *,
    shift: float,
    device: Any,
    dtype: Any = None,
    generator: Any = None,
    min_sigma: float = 0.0,
    max_sigma: float = 1.0,
) -> Any:
    """Sample ``t = 1 - shift_sigma(U(min_sigma, max_sigma), shift)`` in PyTorch."""

    import torch

    if dtype is None:
        dtype = torch.float32
    norm_shape = (shape,) if isinstance(shape, int) else tuple(shape)
    u = torch.rand(norm_shape, device=device, dtype=dtype, generator=generator)
    if min_sigma > 0.0 or max_sigma < 1.0:
        u = float(min_sigma) + (float(max_sigma) - float(min_sigma)) * u
    return 1.0 - shift_sigma(u, shift)


def make_shifted_schedule(
    num_grid_points: int,
    *,
    shift: float = 12.0,
    device: Any = None,
) -> FlowSchedule:
    """Build a descending shifted sigma grid with ``num_grid_points`` points (``N-1`` steps)."""

    if num_grid_points < 2:
        raise ValueError(f"num_grid_points must be >= 2, got {num_grid_points}")
    import torch

    base = torch.linspace(1.0, 0.0, int(num_grid_points), dtype=torch.float32)
    sigmas = torch.unique_consecutive(shift_sigma(base, shift))
    if device is not None:
        sigmas = sigmas.to(device=device)
    return FlowSchedule(sigmas=sigmas, timesteps=1.0 - sigmas[:-1])


def euler_step(
    sample: Any,
    velocity: Any,
    timestep: Any,
    sigma: Any,
    sigma_next: Any,
) -> Any:
    """Deterministic FP32-accumulated Euler step along ``x_t -> x_{t_next}``."""

    import torch

    denoised = predict_clean_sample(sample, velocity, timestep)
    compute_dtype = (
        torch.float32 if sample.dtype in (torch.float16, torch.bfloat16) else sample.dtype
    )
    s_cur = torch.as_tensor(sigma, device=sample.device, dtype=compute_dtype)
    s_nxt = torch.as_tensor(sigma_next, device=sample.device, dtype=compute_dtype)
    ratio = s_nxt / s_cur
    updated = ratio * sample.to(compute_dtype) + (1.0 - ratio) * denoised.to(compute_dtype)
    return updated.to(sample.dtype)


__all__ = [
    "FlowSchedule",
    "euler_step",
    "make_shifted_schedule",
    "predict_clean_sample",
    "sample_shifted_timestep",
    "scale_noise",
    "shift_sigma",
    "velocity_target",
]
