"""Unit tests for VisualVAE/AudioVAE geometry, shifted flow matching, and Inverse CFG math."""

from __future__ import annotations

import pytest
import torch

from solar.backends.solar_video.modeling.flow import (
    euler_step,
    make_shifted_schedule,
    predict_clean_sample,
    scale_noise,
    shift_sigma,
    velocity_target,
)
from solar.backends.solar_video.modeling.geometry import (
    align_pixel_frames,
    audio_chunk_sizes,
    audio_edge,
    audio_latents_for_video,
    latent_frames_to_pixel_frames,
    pixel_frames_to_latent_frames,
    temporal_position_grid,
)
from solar.backends.solar_video.training.objectives import (
    inverse_cfg_velocity,
    slice_image_only_prompt,
)


def test_visual_and_audio_vae_geometry_identities() -> None:
    assert pixel_frames_to_latent_frames(158) == 47
    assert latent_frames_to_pixel_frames(47) == 158
    assert pixel_frames_to_latent_frames(957) == 282
    assert latent_frames_to_pixel_frames(282) == 957
    assert align_pixel_frames(150) == 158
    assert audio_latents_for_video(158) == 263
    assert audio_chunk_sizes(3) == (28, 28, 29)
    assert audio_edge(9) == 255
    assert audio_edge(10) == 283

    t_grid = temporal_position_grid(6, origin=10.0)
    # 5 latents span 85/3 rotary clock units:
    assert pytest.approx(float(t_grid[5] - t_grid[0]), rel=1e-9) == 85.0 / 3.0


def test_flow_matching_exact_euler_integration() -> None:
    torch.manual_seed(0)
    clean = torch.randn(1, 24, 5, 4, 4)
    noise = torch.randn_like(clean)
    v_exact = velocity_target(clean, noise)

    sched = make_shifted_schedule(5, shift=12.0)
    assert sched.sigmas[0].item() == pytest.approx(1.0)
    assert sched.sigmas[-1].item() == pytest.approx(0.0)

    sample = scale_noise(clean, noise, sched.timesteps[0])
    assert torch.allclose(sample, noise, atol=1e-6)
    for i in range(4):
        x0_hat = predict_clean_sample(sample, v_exact, sched.timesteps[i])
        assert torch.allclose(x0_hat, clean, atol=1e-5)
        sample = euler_step(
            sample, v_exact, sched.timesteps[i], sched.sigmas[i], sched.sigmas[i + 1]
        )
    assert torch.allclose(sample, clean, atol=1e-5)
    assert float(shift_sigma(torch.tensor(0.5), 12.0).item()) > 0.9


def test_slice_image_only_prompt_and_inverse_cfg_gradients() -> None:
    # [TEXT label (2), VISION tokens (4), TEXT caption (5)]
    tags = torch.tensor([1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=torch.long)
    prompt = torch.arange(11 * 8, dtype=torch.float32).reshape(1, 11, 8)
    uc_prompt, uc_tags = slice_image_only_prompt(prompt, tags)
    assert tuple(uc_prompt.shape) == (1, 6, 8)
    assert uc_tags.tolist() == [1, 1, 0, 0, 0, 0]
    assert torch.equal(uc_prompt, prompt[:, :6])

    cond_v = torch.tensor([4.0, -2.0], requires_grad=True)
    uncond_v = torch.tensor([1.0, 1.0], requires_grad=True)
    v_tilde = inverse_cfg_velocity(cond_v, uncond_v, scale=3.5)
    expected = (cond_v.detach() + 2.5 * uncond_v.detach()) / 3.5
    assert torch.allclose(v_tilde, expected)

    v_tilde.sum().backward()
    assert cond_v.grad is not None and torch.allclose(cond_v.grad, torch.full((2,), 1.0 / 3.5))
    assert uncond_v.grad is None
