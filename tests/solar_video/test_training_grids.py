"""One training core must handle multiple pack resolutions without stale spatial layouts."""

from dataclasses import replace

import pytest
import torch

from solar.backends.solar_video.data import (
    PackedSampleBatch,
    PreencodedSample,
    compute_sample_bidirectional_tokens,
    compute_sample_causal_tokens,
)
from solar.backends.solar_video.modeling.layout import SegmentSpec
from solar.backends.solar_video.training import Stage0p5Core, Stage1Core, trainer
from tests.solar_video.test_stage1_forcing_modes_and_packing import _make_fp32_stage1_model


def _sample(h, w, anchor=True):
    return PreencodedSample(
        sample_id="image" if anchor else "text",
        prompt_embeds=torch.randn(6, 32),
        text_token_tags=torch.tensor([1, 0, 0, 1, 1, 1]) if anchor else torch.ones(6).long(),
        anchor_latents=torch.randn(24, 1, h, w) if anchor else None,
        target_latents=torch.randn(24, 7, h, w),
        has_audio=True,
        audio_latents=torch.randn(2, 32, 37),
        audio_valid_fraction=torch.ones(37),
        cond_mode="i2va" if anchor else "t2va",
        segments=SegmentSpec((3, 7), (17, 37), (4, 2), anchor),
    )


@pytest.mark.parametrize(
    "stage,mode",
    [
        ("stage0p5", None),
        ("stage1", "upgraded_df"),
        ("stage1", "parallel_tf"),
        ("stage1", "single_chunk_tf"),
        ("stage1p5", "upgraded_df"),
    ],
)
def test_alternating_grids_match_fixed_geometry_and_keep_validation_grid(stage, mode):
    model, lora = _make_fp32_stage1_model()

    def make_core(h, w):
        args = (model, torch.zeros(2, 32, 37), torch.device("cpu"))
        kwargs = dict(
            latent_height=h,
            latent_width=w,
            uncond_prompt_embeds=torch.zeros(1, 32),
            uncond_text_token_tags=torch.ones(1, dtype=torch.long),
        )
        if stage == "stage0p5":
            return Stage0p5Core(*args, **kwargs, inverse_cfg_enabled=True)
        cfg = dict(stage=stage, forcing_mode=mode, inverse_cfg={"enabled": True})
        if stage == "stage1p5":
            cfg["resampling_forcing"] = dict(
                enabled=True, num_steps=2, timestep_mode="per_chunk", resampling_prob=1.0
            )
        return Stage1Core(*args, cfg, **kwargs)

    core = make_core(4, 4)
    validation = _sample(4, 4)
    before = core.generate(validation, num_inference_steps=1)
    # Transposed shapes have the same token count but different spatial RoPE coordinates.
    for h, w in ((4, 4), (4, 6), (6, 4)):
        samples = (_sample(h, w), _sample(h, w, anchor=False))
        chunk = None if mode in (None, "parallel_tf") else 1
        costs = tuple(
            compute_sample_bidirectional_tokens(s, latent_height=h, latent_width=w)
            if mode is None
            else compute_sample_causal_tokens(
                s, latent_height=h, latent_width=w, forcing_mode=mode, sampled_chunk=chunk
            )
            for s in samples
        )
        pack = PackedSampleBatch(
            samples, costs, sum(costs), sum(costs) + 8, sampled_chunks=(chunk, chunk)
        )
        model.zero_grad(set_to_none=True)
        loss = core.forward_loss(pack, noise_seed=123)
        assert loss.isfinite() and core.last_losses["packed_active_tokens"] == sum(costs)
        loss.backward()
        grads = [p.grad.clone() for p in lora.parameters]
        model.zero_grad(set_to_none=True)
        expected = make_core(h, w).forward_loss(pack, noise_seed=123)
        torch.testing.assert_close(loss, expected)
        expected.backward()
        for gradient, param in zip(grads, lora.parameters, strict=True):
            torch.testing.assert_close(gradient, param.grad)
    assert (core.latent_height, core.latent_width) == (4, 4)
    after = core.generate(validation, num_inference_steps=1)
    torch.testing.assert_close(before.video, after.video)
    torch.testing.assert_close(before.audio, after.audio)


def test_packed_grid_rejects_inconsistent_shapes():
    sample = _sample(4, 6)
    with pytest.raises(ValueError, match="same latent"):
        trainer.packed_grid([sample, _sample(6, 4)])
    with pytest.raises(ValueError, match="Anchor"):
        trainer.packed_grid([replace(sample, anchor_latents=torch.randn(24, 1, 6, 4))])


def test_sample_metrics_reduce_across_data_ranks_and_remove_sp_duplicates(monkeypatch):
    samples = (_sample(4, 6), _sample(4, 6, anchor=False))
    pack = PackedSampleBatch(samples, (121, 115), 236, 256)

    def reduce(counts):
        assert counts.tolist() == [1, 2, 2, 0]
        counts.add_(torch.tensor([1, 3, 0, 3])).mul_(2)

    monkeypatch.setattr(trainer, "get_sp_size", lambda: 2)
    monkeypatch.setattr(trainer.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(trainer.dist, "all_reduce", reduce)
    metrics = trainer._sample_metrics(
        t2va_count=1,
        total_samples=2,
        resolutions=[dict(height=64, width=96), dict(height=64, width=128)],
        packs=[pack],
        device="cpu",
    )
    assert metrics == {
        "global_samples_96x64": 2,
        "global_samples_128x64": 3,
        "t2va_ratio": pytest.approx(2 / 5),
    }
