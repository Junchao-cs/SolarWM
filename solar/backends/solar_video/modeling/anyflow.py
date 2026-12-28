"""AnyFlow v1.5 dual-time conditioning and forward-map objective for Stage 1."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from typing import Any, NamedTuple

from .flow import shift_sigma


class AnyFlowTimePairs(NamedTuple):
    """Normalized ``(t, r)`` pairs and deterministic global-DP sample type masks."""

    t: Any
    r: Any
    is_diffusion: Any
    is_consistency: Any


def sample_anyflow_time_pairs(
    batch_size: int,
    *,
    logical_dp_rank: int = 0,
    logical_dp_world_size: int = 1,
    diffusion_ratio: float = 0.5,
    consistency_ratio: float = 0.25,
    generator: Any = None,
    device: Any = "cpu",
) -> AnyFlowTimePairs:
    """Sample normalized ``(t, r)`` in ``[0, 1]`` with ``0 <= r <= t`` across DP ranks."""

    import torch

    if batch_size < 1 or logical_dp_world_size < 1:
        raise ValueError("batch_size and logical_dp_world_size must be >= 1")
    if not (0.0 <= diffusion_ratio <= 1.0 and 0.0 <= consistency_ratio <= 1.0):
        raise ValueError("diffusion_ratio and consistency_ratio must lie in [0, 1]")
    if diffusion_ratio + consistency_ratio > 1.0:
        raise ValueError("diffusion_ratio + consistency_ratio must not exceed 1.0")

    u1 = torch.rand(batch_size, dtype=torch.float32, device=device, generator=generator)
    u2 = torch.rand(batch_size, dtype=torch.float32, device=device, generator=generator)
    t = u1.clamp(1e-4, 1.0)
    r = u2 * t

    global_bsz = batch_size * logical_dp_world_size
    global_idx = (
        torch.arange(batch_size, dtype=torch.long, device=device) + logical_dp_rank * batch_size
    )
    n_diff = round(diffusion_ratio * global_bsz)
    n_cons = round(consistency_ratio * global_bsz)
    is_diff = global_idx < n_diff
    is_cons = (global_idx >= n_diff) & (global_idx < n_diff + n_cons)
    is_fmap = ~(is_diff | is_cons)

    r = torch.where(is_diff, t, r)
    r = torch.where(is_cons, torch.zeros_like(r), r)
    r = torch.where(is_fmap & (r >= t), torch.nextafter(t, torch.zeros_like(t)), r)
    return AnyFlowTimePairs(t=t, r=r, is_diffusion=is_diff, is_consistency=is_cons)


class AnyFlowConditioningMixin:
    """Target-time ``r_timestep`` conditioning mixed into MiniMax-H3's time MLP."""

    @property
    def uses_anyflow(self) -> bool:
        return hasattr(self, "delta_embedding") and hasattr(self, "anyflow_gate_buffer")

    def enable_anyflow_conditioning(self, *, gate: float = 0.25) -> bool:
        import torch

        gate = float(gate)
        if not math.isfinite(gate) or not (0.0 <= gate <= 1.0):
            raise ValueError(f"AnyFlow gate must lie in [0, 1], got {gate}")
        if self.uses_anyflow:
            return False
        self.delta_embedding = copy.deepcopy(self.time_embedder)
        self.register_buffer(
            "anyflow_gate_buffer",
            torch.tensor(gate, dtype=torch.float32),
            persistent=False,
        )
        return True

    def _time_condition(
        self,
        timestep: Any,
        r_timestep: Any = None,
        *,
        parameter_dtype: Callable[[Any], Any],
    ) -> Any:
        if self.uses_anyflow:
            if r_timestep is None:
                raise ValueError("AnyFlow forward requires r_timestep")
            if r_timestep.shape != timestep.shape:
                raise ValueError("r_timestep shape must match timestep shape")
        elif r_timestep is not None:
            raise ValueError("r_timestep supplied to a model without AnyFlow conditioning")

        temb = self.time_proj(timestep)
        temb = self.time_embedder(temb.to(parameter_dtype(self.time_embedder)))
        if not self.uses_anyflow:
            return temb
        remb = self.time_proj(r_timestep)
        remb = self.delta_embedding(remb.to(parameter_dtype(self.delta_embedding)))
        gate = self.anyflow_gate_buffer.to(device=temb.device, dtype=temb.dtype)
        return (1.0 - gate) * temb + gate * remb


def joint_anyflow_loss(
    velocity_fn: Callable[..., tuple[Any, Any]],
    clean: tuple[Any, Any],
    noise: tuple[Any, Any],
    t_norm: Any,
    r_norm: Any,
    is_diffusion: Any,
    *,
    audio_valid: Any,
    audio_scale: float = 1.0,
    audio_weight: float = 0.3,
    shifts: tuple[float, float] = (12.0, 3.0),
    epsilon: float = 5.0,
) -> tuple[Any, Any, Any]:
    """Dual-stream AnyFlow v1.5 forward-map loss with finite-difference target derivative."""

    import torch

    from solar.backends.solar_video.training.objectives import masked_feature_mse

    t_s = float(t_norm.reshape(-1)[0].item())
    r_s = float(r_norm.reshape(-1)[0].item())
    diff_sample = bool(is_diffusion.reshape(-1)[0].item())

    sig_t = tuple(
        shift_sigma(torch.tensor(t_s, device=clean[0].device, dtype=torch.float32), s)
        for s in shifts
    )
    sig_r = tuple(
        shift_sigma(torch.tensor(r_s, device=clean[0].device, dtype=torch.float32), s)
        for s in shifts
    )
    noisy_t = tuple((1.0 - st) * c + st * n for st, c, n in zip(sig_t, clean, noise, strict=True))
    inst_vel = tuple(c.float() - n.float() for c, n in zip(clean, noise, strict=True))

    if diff_sample or abs(t_s - r_s) < 1e-6:
        targets = inst_vel
    else:
        dt = min(1.0 / max(float(epsilon) * 100.0, 20.0), 0.5 * (t_s - r_s))
        t_plus = min(1.0, t_s + dt)
        t_minus = max(r_s, t_s - dt)
        actual_span = max(t_plus - t_minus, 1e-5)
        with torch.no_grad():
            v_cur = velocity_fn(
                noisy_t,
                tuple(1.0 - st for st in sig_t),
                tuple(1.0 - sr for sr in sig_r),
            )
            sig_p = tuple(
                shift_sigma(torch.tensor(t_plus, device=clean[0].device, dtype=torch.float32), s)
                for s in shifts
            )
            sig_m = tuple(
                shift_sigma(torch.tensor(t_minus, device=clean[0].device, dtype=torch.float32), s)
                for s in shifts
            )
            # Tangent step along instantaneous flow x_t - ds * v(x_t, t, t):
            x_p = tuple(
                xt + (sp - st) * (-vc.float())
                for xt, sp, st, vc in zip(noisy_t, sig_p, sig_t, v_cur, strict=True)
            )
            x_m = tuple(
                xt + (sm - st) * (-vc.float())
                for xt, sm, st, vc in zip(noisy_t, sig_m, sig_t, v_cur, strict=True)
            )
            u_p = velocity_fn(x_p, tuple(1.0 - sp for sp in sig_p), tuple(1.0 - sr for sr in sig_r))
            u_m = velocity_fn(x_m, tuple(1.0 - sm for sm in sig_m), tuple(1.0 - sr for sr in sig_r))
            targets = tuple(
                (vc.float() - (st - sr) * (up.float() - um.float()) / actual_span).detach()
                for vc, st, sr, up, um in zip(v_cur, sig_t, sig_r, u_p, u_m, strict=True)
            )

    pred_v, pred_a = velocity_fn(
        noisy_t,
        tuple(1.0 - st for st in sig_t),
        tuple(1.0 - sr for sr in sig_r),
    )
    # Adaptive pseudo-Huber / Gaussian weighting keeping gradients stable near finite differences:
    err_v = (pred_v.float() - targets[0].float()).square()
    weight_v = 1.0 / (err_v.detach().mean() + 1e-3)
    video_loss = (weight_v * err_v).mean()
    audio_loss = masked_feature_mse(
        prediction=pred_a.float(), target=targets[1].float(), weights=audio_valid
    )
    total = video_loss + float(audio_weight) * float(audio_scale) * audio_loss
    return total, video_loss, audio_loss


__all__ = [
    "AnyFlowConditioningMixin",
    "AnyFlowTimePairs",
    "joint_anyflow_loss",
    "sample_anyflow_time_pairs",
]
