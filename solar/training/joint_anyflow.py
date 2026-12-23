"""Joint AnyFlow with modality-specific time warps and a shared base time.

For sigma_m=g_m(s), the finite-map residual is
u_m + (g_m(s)-g_m(r))/g'_m(s) * d_s u_m - (noise_m-clean_m).
Finite differences advance both modalities along their own diagonal flow,
so the derivative includes cross-modal dependence. This is the chain-rule
form of the AnyFlow identity (arXiv:2605.13724). Modality layouts and
conditions are supplied by the caller; no backbone is imported here.
"""

from __future__ import annotations

from typing import Any

from solar.training.anyflow import (
    adaptive_rescale_non_diffusion_losses,
    apply_timestep_shift,
    bounded_difference_timesteps,
    gaussian_timestep_weights,
)


def joint_anyflow_loss(
    velocity: Any,
    clean: tuple[Any, Any],
    noise: tuple[Any, Any],
    t: Any,
    r: Any,
    is_diffusion: Any,
    *,
    audio_valid: Any,
    audio_scale: float,
    audio_weight: float,
    epsilon: float,
    process_group: Any = None,
    shifts: tuple[float, float] = (12.0, 3.0),
) -> tuple[Any, Any, Any]:
    import math

    import torch

    if len(shifts) != 2 or any(not math.isfinite(shift) or shift <= 0 for shift in shifts):
        raise ValueError("joint flow requires two positive finite modality shifts")

    def warped(s):
        return tuple(apply_timestep_shift(s, shift) for shift in shifts)

    sigmas = warped(t)
    ends = warped(r)
    noisy = tuple((1 - s) * c + s * n for s, c, n in zip(sigmas, clean, noise, strict=True))

    def nv(state, s, endpoint):
        a, b = warped(s), warped(endpoint)
        return tuple(
            -v.float() for v in velocity(state, tuple(1 - x for x in a), tuple(1 - x for x in b))
        )

    with torch.no_grad():
        diagonal = nv(noisy, t, t)
        plus, minus = bounded_difference_timesteps(
            t * 1000, r * 1000, epsilon=epsilon, num_train_timesteps=1000
        )
        plus, minus = plus / 1000, minus / 1000
        pstate = tuple(
            x + v * (p - s)
            for x, v, p, s in zip(noisy, diagonal, warped(plus), sigmas, strict=True)
        )
        mstate = tuple(
            x + v * (m - s)
            for x, v, m, s in zip(noisy, diagonal, warped(minus), sigmas, strict=True)
        )
        pv, mv = nv(pstate, plus, r), nv(mstate, minus, r)
        derivatives = tuple(
            (p - m) / (plus - minus).clamp_min(1e-6) for p, m in zip(pv, mv, strict=True)
        )
    prediction = nv(noisy, t, r)
    losses = []
    for index, (pred, deriv, c, n, shift, s, e) in enumerate(
        zip(prediction, derivatives, clean, noise, shifts, sigmas, ends, strict=True)
    ):
        gp = shift / (1 + (shift - 1) * t).square()
        residual = pred + (s - e) / gp * deriv - (n - c)
        if index == 0:
            per = residual.square().flatten(1).mean(1)
            valid = None
        else:
            weight = audio_valid.to(device=residual.device, dtype=torch.float32).expand_as(residual)
            denominator = weight.sum()
            per = (torch.where(weight > 0, residual, 0.0).square() * weight).sum().reshape(
                1
            ) / torch.where(denominator > 0, denominator, 1.0)
            valid = (denominator > 0).reshape(1)
        per = adaptive_rescale_non_diffusion_losses(
            per,
            is_diffusion,
            process_group=process_group,
            **({"valid_samples": valid} if valid is not None else {}),
        )
        losses.append((per * gaussian_timestep_weights(s * 1000, shift=shift)).mean())
    return losses[0] + audio_weight * audio_scale * losses[1], losses[0], losses[1]
