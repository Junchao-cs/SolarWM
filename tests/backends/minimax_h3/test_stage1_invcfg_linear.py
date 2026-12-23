"""Unit tests for Stage1 TF Inverse CFG, linear_d32 PRoPE, and mixed AV."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from solar.backends.minimax_h3.config import validate_h3_config
from solar.backends.minimax_h3.stage1_audio import H3JointStage1Core
from solar.config import load_config
from solar.errors import ConfigurationError
from tests.backends.minimax_h3.audio_recipes import EVENT, MEMORY, STAGE1


def _base_stage1_tf_config() -> dict:
    return load_config(STAGE1).mutable_copy()


def test_validate_stage1_tf_invcfg_config_accepts_clean_recipe():
    cfg = _base_stage1_tf_config()
    assert cfg["model"]["max_prior_clean_chunks"] == 8
    contract = validate_h3_config(cfg)
    assert contract.stage == "stage1"
    assert contract.camera_translation_transform == "linear_d32"

    cfg_w6 = copy.deepcopy(cfg)
    cfg_w6["model"]["max_prior_clean_chunks"] = 5
    assert validate_h3_config(cfg_w6).stage == "stage1"

    for bad in (4, 6, 7, 9, True):
        bad_cfg = copy.deepcopy(cfg)
        bad_cfg["model"]["max_prior_clean_chunks"] = bad
        with pytest.raises(ConfigurationError, match="max_prior_clean_chunks"):
            validate_h3_config(bad_cfg)


def test_validate_stage1_anyflow_rejects_inverse_cfg():
    cfg = _base_stage1_tf_config()
    cfg["train"]["objective"] = "anyflow_forward_map"
    cfg["train"].pop("coupled_av_timesteps", None)
    cfg["train"].pop("timestep_min_sigma", None)
    cfg["train"].pop("timestep_max_sigma", None)
    cfg["validation"]["num_inference_steps"] = 4
    cfg["train"].update(
        anyflow_gate=0.25,
        deltatime_type="r",
        finite_difference_epsilon=5.0,
        diffusion_ratio=0.5,
        consistency_ratio=0.25,
        weight_type="gaussian",
    )
    with pytest.raises(ConfigurationError, match="inverse_cfg"):
        validate_h3_config(cfg)


class _DummyStage1Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.v_weight = torch.nn.Parameter(torch.tensor(1.0))
        self.a_weight = torch.nn.Parameter(torch.tensor(1.0))
        self.calls: list[dict] = []

    def forward(
        self,
        *,
        hidden_states,
        audio_hidden_states,
        encoder_hidden_states,
        prope_kwargs=None,
        **kwargs,
    ):
        text_len = int(encoder_hidden_states.shape[1])
        self.calls.append(
            {
                "grad": torch.is_grad_enabled(),
                "text_len": text_len,
                "prope_kwargs": prope_kwargs,
                "attention_mask": kwargs.get("attention_mask"),
            }
        )
        # Differentiate cond vs uncond velocity deterministically by prompt length
        scale = 2.0 if text_len > 4 else 0.5
        vp = hidden_states * (self.v_weight * scale)
        ap = audio_hidden_states * (self.a_weight * scale)
        return vp, ap


def _make_tiny_batch(*, has_audio: bool):
    # Tiny patchable 2x2 grid (rows_per_frame = 1)
    tags = torch.tensor([1, 0, 0, 0, 1, 1], dtype=torch.long)  # image_only slice -> len 4
    prompt = torch.randn(6, 8, dtype=torch.bfloat16)
    anchor = torch.randn(24, 1, 2, 2, dtype=torch.float32)
    target = torch.randn(24, 47, 2, 2, dtype=torch.float32)
    views = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(47, 1, 1)
    K = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(47, 1, 1)
    audio = torch.randn(2, 32, 263, dtype=torch.bfloat16) if has_audio else None
    valid = torch.ones(263, dtype=torch.float32) if has_audio else None
    return SimpleNamespace(
        anchor_latents=anchor,
        target_latents=target,
        prompt_embeds=prompt,
        text_token_tags=tags,
        camera_viewmats=views,
        camera_K=K,
        has_audio=has_audio,
        audio_latents=audio,
        audio_valid_fraction=valid,
        event_hidden=None,
        event_chunk=None,
    )


def test_stage1_tf_invcfg_forward_order_prope_and_video_only_skip():
    model = _DummyStage1Model()
    silence = torch.zeros(2, 32, 263, dtype=torch.bfloat16)
    train_cfg = {"objective": "flow_matching", "audio_loss_weight": 1.0}
    core = H3JointStage1Core(
        model,
        silence,
        torch.device("cpu"),
        train_cfg,
        latent_height=2,
        latent_width=2,
        camera_translation_transform="linear_d32",
        inverse_cfg_enabled=True,
        inverse_cfg_scale=3.5,
        inverse_cfg_audio_scale=3.5,
        inverse_cfg_sigma_min=0.15,
        inverse_cfg_uncond_mode="image_only",
    )

    # 1. Audio-present batch
    batch_av = _make_tiny_batch(has_audio=True)
    loss_av = core.forward_loss(batch_av, noise_seed=123)
    assert torch.isfinite(loss_av)
    assert len(model.calls) == 2
    # Uncond pass MUST run first with no_grad and sliced image_only prompt (len 4)
    assert model.calls[0]["grad"] is False
    assert model.calls[0]["text_len"] == 4
    assert model.calls[0]["prope_kwargs"] == {"camera_translation_transform": "linear_d32"}
    # Cond pass MUST run second with grad enabled and full prompt (len 6)
    assert model.calls[1]["grad"] is True
    assert model.calls[1]["text_len"] == 6
    assert model.calls[1]["prope_kwargs"] == {"camera_translation_transform": "linear_d32"}
    loss_av.backward()
    assert model.v_weight.grad is not None and torch.isfinite(model.v_weight.grad)
    assert model.a_weight.grad is not None and torch.isfinite(model.a_weight.grad)
    assert core.last_losses["has_audio"] == 1.0
    assert core.last_losses["audio_loss"] > 0.0

    # 2. Video-only batch (missing-audio sample): zero audio loss & zero audio grad
    model.zero_grad()
    model.calls.clear()
    batch_vo = _make_tiny_batch(has_audio=False)
    loss_vo = core.forward_loss(batch_vo, noise_seed=456)
    assert torch.isfinite(loss_vo)
    loss_vo.backward()
    assert core.last_losses["has_audio"] == 0.0
    assert core.last_losses["audio_loss"] == 0.0
    assert model.a_weight.grad is None or float(model.a_weight.grad.abs()) == 0.0

    # 3. Validation rollout also passes linear_d32 prope_kwargs
    model.calls.clear()
    out = core.generate(batch_av, noise_seed=7, num_inference_steps=30)
    assert tuple(out.video.shape) == (1, 24, 47, 2, 2)
    assert tuple(out.audio_rows.shape) == (1, 526, 32)
    assert all(
        c["prope_kwargs"] == {"camera_translation_transform": "linear_d32"} for c in model.calls
    )


def _plan_dense_mask(plan) -> torch.Tensor:
    mask = torch.zeros((plan.sequence_length, plan.sequence_length), dtype=torch.bool)
    for start, stop, spans, _, _ in plan.segments:
        for a, b in spans:
            mask[start:stop, a:b] = True
    return mask


def test_stage1_w9_full_training_window_and_w9_validation_rollout():
    from solar.backends.minimax_h3.joint_layout import (
        CLEAN,
        CONDITION,
        NOISY,
        build_joint_layout,
    )
    from solar.backends.minimax_h3.runtime import _checkpoint_contract

    full_w9 = build_joint_layout(
        [1, 0, 1], chunks=9, current_only=False, height=2, width=2, window_chunks=9
    )
    vis = _plan_dense_mask(full_w9.plan).numpy()
    roles, chunks = full_w9.roles, full_w9.chunks
    q, k = roles[:, None], roles[None, :]
    qc, kc = chunks[:, None], chunks[None, :]
    expected_w9 = (
        (k == CONDITION)
        | ((q == CLEAN) & (k == CLEAN) & (kc <= qc))
        | ((q == NOISY) & (k == CLEAN) & (kc >= 0) & (kc < qc))
        | ((q == NOISY) & (k == NOISY) & (qc == kc))
    )
    assert (vis == expected_w9).all()

    c9_layout = build_joint_layout(
        [1, 0, 1], chunks=10, current_only=True, height=2, width=2, window_chunks=9
    )
    c9_vis = _plan_dense_mask(c9_layout.plan).numpy()
    c9_noisy_row = int((c9_layout.roles == NOISY).nonzero()[0][0])
    visible_clean_chunks = sorted(
        set(c9_layout.chunks[c9_vis[c9_noisy_row] & (c9_layout.roles == CLEAN)].tolist())
    )
    assert visible_clean_chunks == [1, 2, 3, 4, 5, 6, 7, 8]

    model = _DummyStage1Model()
    silence = torch.zeros(2, 32, 263, dtype=torch.bfloat16)
    core_w9 = H3JointStage1Core(
        model,
        silence,
        torch.device("cpu"),
        {"objective": "flow_matching", "audio_loss_weight": 1.0},
        latent_height=2,
        latent_width=2,
        max_prior_clean_chunks=8,
        camera_translation_transform="linear_d32",
        inverse_cfg_enabled=True,
        inverse_cfg_scale=3.5,
        inverse_cfg_audio_scale=3.5,
        inverse_cfg_sigma_min=0.15,
        inverse_cfg_uncond_mode="image_only",
    )
    assert core_w9.window_chunks == 9
    batch = _make_tiny_batch(has_audio=True)
    loss = core_w9.forward_loss(batch, noise_seed=99)
    assert torch.isfinite(loss)
    assert len(model.calls) == 2

    cfg_w9 = _base_stage1_tf_config()
    cc_w9 = _checkpoint_contract(
        encoder_profile={}, silence_profile={}, base_model={}, config=cfg_w9
    )
    assert cc_w9.extras["window_chunks"] == 9


@pytest.mark.parametrize("path", [EVENT, MEMORY], ids=["event", "memory"])
def test_stage1_conditioned_runtime_keeps_w6_and_side_inputs_in_both_passes(path):
    from solar.backends.minimax_h3.joint_layout import CLEAN, NOISY
    from solar.backends.minimax_h3.memory_data import MemoryCondition
    from solar.backends.minimax_h3.runtime import H3TrainingRuntime
    from solar.backends.minimax_h3.stage1_memory import H3MemoryStage1Core
    from solar.data.event import EventCondition

    cfg = load_config(path, ["validation.num_inference_steps=30"]).mutable_copy()
    validate_h3_config(cfg)
    runtime = object.__new__(H3TrainingRuntime)
    runtime.config, runtime.train_cfg, runtime.stage = cfg, cfg["train"], "stage1"
    runtime.model = _DummyStage1Model()
    runtime.silence, runtime.device = torch.zeros(2, 32, 263), "cpu"
    core = runtime._make_core()
    assert isinstance(core, H3MemoryStage1Core) == (path == MEMORY)
    assert core.inverse_cfg_enabled
    assert core.inverse_cfg_audio_scale == core.inverse_cfg_scale == 3.5
    assert core.camera_translation_transform == "linear_d32" and core.window_chunks == 6
    core.latent_height = core.latent_width = 2
    batch = _make_tiny_batch(has_audio=True)
    if path == MEMORY:
        batch.memory = MemoryCondition(
            torch.randn(24, 45, 2, 2),
            torch.eye(4).repeat(93, 1, 1),
            torch.eye(3).repeat(93, 1, 1),
            "id",
        )
    else:
        batch.source_frame_indices = torch.arange(158)
        batch.event = EventCondition(torch.randn(3, 5120), 51, "event-id")
    inputs = core._inputs(batch, None)
    uc = core._uncond_inputs(inputs)
    assert uc.views is inputs.views and len(uc.tags) < len(inputs.tags)
    if path == MEMORY:
        assert uc.bank is inputs.bank and uc.bank is not None
    else:
        assert uc.event_hidden is inputs.event_hidden and uc.event_hidden is not None
        assert uc.event_chunk == inputs.event_chunk
    for branch in (inputs, uc):
        for chunks, current_only in ((9, False), (10, True)):
            layout = core.layout(branch, chunks, current_only)
            visible = _plan_dense_mask(layout.plan)
            last = chunks - 1
            noisy = torch.where((layout.chunks == last) & (layout.roles == NOISY))[0][0]
            history = layout.chunks[visible[noisy] & (layout.roles == CLEAN)]
            assert set(history.tolist()) == set(range(last - 5, last))
    loss = core.forward_loss(batch, noise_seed=9)
    loss.backward()
    assert [call["grad"] for call in runtime.model.calls] == [False, True]
    assert loss.isfinite() and runtime.model.v_weight.grad.isfinite()
    assert runtime.model.a_weight.grad.isfinite()
    runtime.model.calls.clear()
    out = core.generate(
        batch, noise_seed=9, num_inference_steps=cfg["validation"]["num_inference_steps"]
    )
    assert out.video.shape == (1, 24, 47, 2, 2)
    assert len(runtime.model.calls) == 10 * 30
    assert all(
        c["prope_kwargs"] == {"camera_translation_transform": "linear_d32"}
        for c in runtime.model.calls
    )
