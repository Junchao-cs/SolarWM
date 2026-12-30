"""Gradient, mask, sampling and resume invariants for H3."""

from __future__ import annotations

from datetime import timedelta
from itertools import pairwise

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from solar.backends.solar_video.config import validate_config
from solar.backends.solar_video.data.segments import plan_segments
from solar.backends.solar_video.distributed.sp import (
    init_sequence_parallel,
    reset_sequence_parallel,
    sync_lora_gradients,
)
from solar.backends.solar_video.modeling.layout import (
    SegmentSpec,
    build_causal_joint_layout,
    build_packed_causal_joint_layout,
)
from solar.backends.solar_video.training import (
    FP32MasterAdamW,
    Stage1Core,
    resume_full_checkpoint,
    save_checkpoint,
)
from solar.backends.solar_video.training.trainer import checked_backward, update_factors
from solar.config import load_config
from solar.errors import CheckpointError
from tests.solar_video import test_stage1_forcing_modes_and_packing as fixtures
from tests.solar_video.recipes import H3_WHOLE_GROUP, SIGMA_OVERRIDES


def _gradients(rank, world, sp, token_mean=False):
    init_sequence_parallel(sp if world == 2 else 1)
    try:
        torch.manual_seed(42)
        model, lora = fixtures._make_fp32_stage1_model()
        samples = fixtures._make_stage1_variable_samples()[:2]
        core = Stage1Core(
            model,
            torch.zeros(2, 32, 263),
            torch.device("cpu"),
            dict(
                stage="stage1",
                causal_mode="teacher_forcing",
                forcing_mode="upgraded_df",
                objective="flow_matching",
                audio_loss_weight=1.0,
                audio_loss_normalization="sample_mean",
                inverse_cfg=dict(enabled=True, uncond_mode="image_only", scale=3.5, sigma_min=0.15),
            ),
            train_target_latents=45,
            latent_height=4,
            latent_width=4,
            max_prior_clean_chunks=8,
        )
        seeds = [701, 702]
        if sp == 1:
            samples.append(samples[1])
            seeds.append(703)
            if world == 2:
                part = slice(0, 1) if rank == 0 else slice(1, 3)
                samples, seeds = samples[part], seeds[part]
        n = len(samples)
        factors, audio_scale = update_factors(
            [n], n, sum(s.has_audio for s in samples), core.device
        )
        assert audio_scale == (2 if sp == 2 else 3)
        cuts = None
        if token_mean:
            # Different supervised lengths and a completely silent second rank.
            from solar.backends.solar_video.data.packing import PackedSampleBatch
            from solar.backends.solar_video.training.trainer import plan_supervision

            core.loss_reduction = "token_mean"
            core.audio_loss_normalization = "supervised_mean"
            core.update_audio_scale = audio_scale
            pack = PackedSampleBatch(tuple(samples), (1,) * n, n, 4096, sampled_chunks=(0,) * n)
            _, mass, _ = plan_supervision(pack, core, 0)
            weights, _ = update_factors([mass], n, 0, core.device)
            core.pack_audio_factor = factors[0] / weights[0]
            factors = weights
            cuts = pack.sampled_chunks
        loss = core.forward_packed_loss(samples, sample_noise_seeds=seeds, presampled_chunks=cuts)
        checked_backward(loss, factors[0], 1)
        sync_lora_gradients(lora.parameters)
        return float(loss.detach()), torch.cat([p.grad.detach().flatten() for p in lora.parameters])
    finally:
        reset_sequence_parallel()


def _worker(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        for sp in (1, 2):
            value = _gradients(rank, 2, sp)
            if rank == 0:
                torch.save(value, root / f"sp{sp}.pt")
        _, grad = _gradients(rank, 2, 1, token_mean=True)
        if rank == 0:
            torch.save(grad, root / "tokens.pt")
        for bad in (float("nan"), float("inf")):
            probe = torch.tensor(bad if rank else 1.0, requires_grad=True)
            with pytest.raises(FloatingPointError, match="before backward"):
                checked_backward(probe, 1.0, 42)
            assert probe.grad is None
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_actual_sp_and_unequal_dp_gradients(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    # SP1 on a single replica is the reference in both cases. The DP control
    # has a third (silent) sample to make its rank-local split exactly 1 + 2.
    references = {strategy: _gradients(0, 1, strategy) for strategy in (1, 2)}
    _, tokens = _gradients(0, 1, 1, token_mean=True)
    mp.spawn(_worker, args=(tmp_path,), nprocs=2)
    actual_tokens = torch.load(tmp_path / "tokens.pt", weights_only=True)
    error = float((actual_tokens - tokens).norm() / tokens.norm())
    print(f"DP2 token_mean with supervised_mean audio, relative error={error:.9g}")
    assert error < 1e-5
    for sp, (base_loss, base) in references.items():
        loss, actual = torch.load(tmp_path / f"sp{sp}.pt", weights_only=True)
        if sp == 2:
            assert loss == pytest.approx(base_loss, rel=1e-5)
        err = float((base - actual).norm() / base.norm())
        ratio = float(actual.norm() / base.norm())
        print(f"SP{sp} DP{2 // sp} norm ratio={ratio:.9g}, relative error={err:.9g}")
        assert err < 1e-5 and ratio == pytest.approx(1, rel=1e-5)


def test_missing_lora_optimizer_is_fatal(tmp_path):
    _, weights = fixtures._make_fp32_stage1_model()
    opt = FP32MasterAdamW(weights.parameters)
    for p in weights.parameters:
        p.grad = torch.ones_like(p)
    opt.step()
    path = save_checkpoint(
        tmp_path,
        step=1,
        stage="stage1",
        causal_mode="teacher_forcing",
        objective="flow_matching",
        lora=weights,
        optimizer=opt,
    )
    new = FP32MasterAdamW(weights.parameters)
    assert resume_full_checkpoint(path, lora=weights, optimizer=new)[0] == 1
    assert len(new.state) == len(opt.state) > 0
    (path / "optimizer.pt").unlink()
    with pytest.raises(CheckpointError, match=r"optimizer\.pt"):
        resume_full_checkpoint(path, lora=weights, optimizer=FP32MasterAdamW(weights.parameters))


def test_full_group_plan_and_ptf_guard():
    spec = SegmentSpec((3, 7, 12), (12, 26, 65), (1, 2, 3), False)
    tags = torch.ones(6, dtype=torch.long)
    kw = dict(chunks=3, segments=spec, height=4, width=4, whole_group_causal=True)
    for rollout in (False, True):
        args = (
            {"current_only": True} if rollout else {"lower_triangular": True, "num_clean_chunks": 2}
        )
        layout = build_causal_joint_layout(tags, **kw, **args).to("cpu")
        ids = layout.chunks
        visible = torch.zeros(len(ids), len(ids), dtype=torch.bool)
        for i, j, spans, _, _ in layout.plan.segments:
            for start, stop in spans:
                visible[i:j, start:stop] = True
        torch.testing.assert_close(visible, ids[:, None] >= ids[None, :])
        for k in range(3):
            for index in (layout.video_indices, layout.audio_indices, layout.text_indices):
                assert (ids[index] == k).any()
    with pytest.raises(ValueError, match="single target"):
        build_causal_joint_layout(tags, **kw)
    with pytest.raises(ValueError, match="Whole-group"):
        build_packed_causal_joint_layout(
            [(tags, 3, None, spec)],
            forcing_mode="parallel_tf",
            whole_group_causal=True,
            height=4,
            width=4,
        )


def test_guidance_overrides_only_change_inverse_cfg():
    control = load_config(H3_WHOLE_GROUP).values
    sigma = load_config(H3_WHOLE_GROUP, SIGMA_OVERRIDES).values
    validate_config(control)
    validate_config(sigma)
    original = control["train"].pop("inverse_cfg")
    guided = sigma["train"].pop("inverse_cfg")
    assert control == sigma
    assert original["schedule"] == "constant"
    assert original["scale"] == 3.5 and original["audio_scale"] is None
    assert original["drop_text_prob"] == 0.0
    assert guided == dict(original, schedule="sigma", scale=4.0, drop_text_prob=0.1)


def test_no_shot_count_limit():
    data = load_config(H3_WHOLE_GROUP).values["data"]
    assert data["window_sampling"] == "prefix"
    assert data["chunking"]["mode"] == "variable"
    assert data["chunking"]["min_duration_sec"] == 15.0
    assert data["chunking"]["max_duration_sec"] == 20.0
    # 242 latents = 821 frames. The first group contains nine shots, the second one.
    times = [*range(0, 18, 2), 18, 821 / 24]
    meta = dict(
        global_caption="A street",
        shots=[dict(start_sec=a, end_sec=b, caption=str(a)) for a, b in pairwise(times)],
    )
    spec = plan_segments(meta, data_cfg=data, num_latents=242, has_anchor=False)
    assert spec.audio_ends == (720, round(821 / 24 * 40))


def test_zero_based_supervision_keeps_full_history_and_isolates_documents():
    from dataclasses import replace

    from solar.backends.solar_video.data.contracts import PreencodedSample
    from solar.backends.solar_video.data.packing import PackedPreencodedStream, PackedSampleBatch
    from solar.backends.solar_video.training.trainer import plan_supervision

    model, lora = fixtures._make_fp32_stage1_model()
    train = load_config(H3_WHOLE_GROUP, SIGMA_OVERRIDES).values["train"]
    core = Stage1Core(
        model,
        torch.zeros(2, 32, 263),
        torch.device("cpu"),
        train,
        latent_width=4,
        latent_height=4,
        causal_training_history="full",
        uncond_prompt_embeds=torch.zeros(1, 32),
        uncond_text_token_tags=torch.ones(1, dtype=torch.long),
    )
    assert core.inverse_cfg_scale == core.inverse_cfg_audio_scale == 4.0
    assert core.inverse_cfg_schedule == "sigma" and core.inverse_cfg_drop_text_prob == 0.1
    spec = SegmentSpec((*range(5, 60, 5), 62), tuple(range(28, 337, 28)), (2,) * 12, False)
    sample = PreencodedSample(
        "test",
        torch.randn(24, 32),
        torch.ones(24, dtype=torch.long),
        target_latents=torch.randn(24, 62, 4, 4),
        has_audio=True,
        audio_latents=torch.randn(2, 32, 336),
        audio_valid_fraction=torch.cat([torch.zeros(28), torch.ones(308)]),
        segments=spec,
        cond_mode="t2va",
    )
    stream = PackedPreencodedStream(
        None,
        token_budget=4096,
        stage="stage1",
        forcing_mode="single_chunk_tf",
        latent_height=4,
        latent_width=4,
    )
    assert {stream._next_sampled_chunk(12) for _ in range(256)} == set(range(12))
    first, _ = core._prepare_sample(sample, None, presampled_chunk=0)
    assert first.clean_part is None and first.inputs.tags.numel() == 2
    assert not first.has_supervised_audio
    last, _ = core._prepare_sample(sample, None, presampled_chunk=10)
    assert last.inputs.tags.numel() == 22 and last.num_noisy_chunks == 1
    assert torch.equal(last.clean_part[0][0], sample.target_latents[:, :50])
    assert torch.equal(last.clean_part[1][0], sample.audio_latents[:, :, :280].transpose(1, 2))
    assert torch.equal(last.noisy_target[0][0], sample.target_latents[:, 50:55])
    pack = PackedSampleBatch((sample, sample), (1, 1), 2, 4096, sampled_chunks=(0, 10))
    _, tokens, audible = plan_supervision(pack, core, 42)
    assert (tokens, audible) == (40, 1)
    seeds = [100, 101]

    def combined(data):
        return core.forward_packed_loss(data, sample_noise_seeds=seeds, presampled_chunks=[0, 10])

    loss = combined(pack.samples)
    loss.backward()
    original = [p.grad.clone() for p in lora.parameters]
    model.zero_grad(set_to_none=True)
    # Alter future text and future media of both documents.
    changed = []
    for end, cut in [(5, 2), (55, 22)]:
        video = sample.target_latents.clone()
        prompt = sample.prompt_embeds.clone()
        video[:, end:] += 100
        prompt[cut:] += 100
        changed.append(replace(sample, target_latents=video, prompt_embeds=prompt))
    torch.testing.assert_close(loss, combined(changed), rtol=0, atol=0)
    separate = torch.stack(
        [
            core.forward_loss(sample, noise_seed=seed, presampled_chunk=k)
            for seed, k in zip(seeds, (0, 10), strict=True)
        ]
    ).mean()
    separate.backward()
    torch.testing.assert_close(loss, separate)
    for param, ref in zip(lora.parameters, original, strict=True):
        torch.testing.assert_close(param.grad, ref, rtol=1e-4, atol=1e-4)
    core.inverse_cfg_drop_text_prob = 1.0
    null = combined(pack.samples)
    assert core.last_losses["dropped_prompts"] == 2
    altered = replace(sample, prompt_embeds=sample.prompt_embeds + 10)
    torch.testing.assert_close(null, combined([altered, altered]), rtol=0, atol=0)
