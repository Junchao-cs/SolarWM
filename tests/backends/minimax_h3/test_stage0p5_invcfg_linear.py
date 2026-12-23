"""Tests for Stage0.5 Inverse CFG, linear_d<C> FP32 PRoPE, coupled AV timesteps, and mixed AV."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from solar.backends.minimax_h3.camera import (
    apply_camera_translation_transform,
    h3_fused_prope_contract,
    prepare_camera_suffix_matrices,
)
from solar.backends.minimax_h3.camera import (
    prope_qkv as numpy_prope_qkv,
)
from solar.backends.minimax_h3.config import validate_h3_config
from solar.backends.minimax_h3.official_codec import (
    H3_UNCOND_SCHEMA,
    encode_uncond_prompt_condition,
    load_uncond_prompt_cache,
)
from solar.backends.minimax_h3.runtime import H3TrainingRuntime, _checkpoint_contract
from solar.backends.minimax_h3.stage0p5 import H3Stage0p5Core, inverse_cfg_velocity
from solar.checkpoint import assert_resume_compatible
from solar.config import load_config
from solar.errors import ConfigurationError, DataContractError
from tests.backends.minimax_h3.audio_recipes import STAGE0P5, cfg_adapter


def test_invcfg_linear_config_contract_and_mutual_exclusion():
    config = load_config(STAGE0P5).mutable_copy()
    contract = validate_h3_config(config)
    assert contract.stage == "stage0p5"
    assert contract.camera_translation_transform == "linear_d32"
    assert config["train"]["inverse_cfg"]["enabled"] is True
    assert config["train"]["inverse_cfg"]["scale"] == 3.5
    assert config["train"]["inverse_cfg"]["sigma_min"] == 0.15
    assert config["train"]["coupled_av_timesteps"] is True
    assert config["train"]["audio_loss_weight"] == 1.0
    assert config["train"]["audio_loss_normalization"] == "sample_mean"
    assert config["train"]["optimizer"]["learning_rate"] == 5e-5
    assert config["train"]["optimizer"]["betas"] == [0.9, 0.99]

    # Mutual exclusion with Ostris training_assistant.
    conflict = copy.deepcopy(config)
    conflict["model"]["training_assistant"] = cfg_adapter()
    with pytest.raises(ConfigurationError, match="inverse_cfg"):
        validate_h3_config(conflict)

    # Invalid inverse_cfg scale <= 1.0 is rejected.
    bad_scale = copy.deepcopy(config)
    bad_scale["train"]["inverse_cfg"]["scale"] = 1.0
    with pytest.raises(ConfigurationError, match="scale"):
        validate_h3_config(bad_scale)

    # Checkpoint contract pins linear transform and inverse_cfg separately from logd4.
    kwargs = dict(encoder_profile={}, silence_profile={}, base_model={})
    c_linear = _checkpoint_contract(**kwargs, config=config)
    assert c_linear.camera_translation_transform == "linear_d32"
    assert c_linear.extras["inverse_cfg"]["scale"] == 3.5
    assert c_linear.extras["coupled_av_timesteps"] is True
    assert c_linear.extras["audio"]["objective"] == "sample-mean-skip-missing.v1"

    logd4 = copy.deepcopy(config)
    logd4["model"]["camera_translation_transform"] = "logd4"
    c_logd4 = _checkpoint_contract(**kwargs, config=logd4)
    assert c_logd4.camera_translation_transform == "logd4"
    with pytest.raises(Exception, match="camera_translation_transform"):
        assert_resume_compatible(c_linear, c_logd4)


def test_linear_pr_ope_matches_numpy_and_preserves_fp32_inversion_at_large_translation():
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.torch_prope import prope_matrices, prope_qkv

    assert h3_fused_prope_contract("linear")["relative_translation_transform"] == "linear"

    # Build a large 18m rigid first-frame-relative W2C pose (typical linear range <= 20m).
    theta = 0.65
    rot = np.array(
        [
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ],
        dtype=np.float32,
    )
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = rot
    view[:3, 3] = np.array([12.345, -4.567, 13.891], dtype=np.float32)
    views_np = np.stack([np.eye(4, dtype=np.float32), view], axis=0)[None]  # [1, 2, 4, 4]
    Ks_np = np.eye(3, dtype=np.float32)[None, None].repeat(2, axis=1)

    # Linear keeps exact raw translation; logd4 compresses it.
    lin_np = apply_camera_translation_transform(views_np, "linear")
    log_np = apply_camera_translation_transform(views_np, "logd4")
    np.testing.assert_allclose(lin_np, views_np, atol=0, rtol=0)
    assert np.linalg.norm(log_np[0, 1, :3, 3]) < 1.0

    # Torch FP32 matrix construction vs NumPy oracle.
    views_t = torch.from_numpy(views_np)
    Ks_t = torch.from_numpy(Ks_np)
    m_np = prepare_camera_suffix_matrices(views_np, Ks_np, translation_transform="linear")
    q_m, kv_m, out_m = prope_matrices(views_t, Ks_t, translation_transform="linear")
    np.testing.assert_allclose(q_m.numpy(), m_np.query, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(kv_m.numpy(), m_np.key_value, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(out_m.numpy(), m_np.output, atol=1e-5, rtol=1e-5)

    # Check projective round-trip P @ P^{-1} == I in FP32 and when cast to BF16 output.
    eye = torch.eye(4, dtype=torch.float32).expand_as(out_m)
    torch.testing.assert_close(out_m @ kv_m, eye, atol=1e-5, rtol=1e-5)
    _, kv_bf16, out_bf16 = prope_matrices(
        views_t, Ks_t, translation_transform="linear", output_dtype=torch.bfloat16
    )
    err_fp32_build = (out_bf16.float() @ kv_bf16.float() - eye).abs().max().item()
    assert err_fp32_build < 0.08

    # End-to-end prope_qkv parity between torch and numpy under linear transform.
    rng = np.random.default_rng(7)
    q_np = rng.standard_normal((1, 2, 2, 128)).astype(np.float32)
    k_np = rng.standard_normal((1, 2, 2, 128)).astype(np.float32)
    v_np = rng.standard_normal((1, 2, 2, 128)).astype(np.float32)
    nq, nk, nv, nout = numpy_prope_qkv(
        q_np, k_np, v_np, viewmats=views_np, Ks=Ks_np, camera_translation_transform="linear"
    )
    tq, tk, tv, tout = prope_qkv(
        torch.from_numpy(q_np),
        torch.from_numpy(k_np),
        torch.from_numpy(v_np),
        viewmats=views_t,
        Ks=Ks_t,
        camera_translation_transform="linear",
    )
    np.testing.assert_allclose(tq.numpy(), nq, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(tk.numpy(), nk, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(tv.numpy(), nv, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(tout(tq).numpy(), nout(nq), atol=1e-4, rtol=1e-4)


def test_model_prepare_prope_caches_linear_plan_in_fp32():
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
    from solar.backends.minimax_h3.model import (
        PROPE_PLAN_COUNTERS,
        SolarMiniMaxH3Transformer3DModel,
        _PropePlan,
    )

    plan = _PropePlan()
    q = torch.randn(1, 4, 2, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 4, 2, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 4, 2, 128, dtype=torch.bfloat16)
    views = torch.eye(4, dtype=torch.float32).repeat(1, 2, 1, 1)
    views[0, 1, 0, 3] = 15.0
    Ks = torch.eye(3, dtype=torch.float32).repeat(1, 2, 1, 1)
    indices = torch.tensor([1, 3], dtype=torch.long)

    before_built = PROPE_PLAN_COUNTERS["built"]
    before_reused = PROPE_PLAN_COUNTERS["reused"]
    q1, _, _, _, _ = SolarMiniMaxH3Transformer3DModel._prepare_prope(
        query=q,
        key=k,
        value=v,
        fused_prope=True,
        prope_token_indices=indices,
        prope_frame_ids=None,
        cam_viewmats=views,
        cam_K=Ks,
        prope_kwargs={"camera_translation_transform": "linear"},
        prope_plan=plan,
    )
    q2, _, _, _, _ = SolarMiniMaxH3Transformer3DModel._prepare_prope(
        query=q,
        key=k,
        value=v,
        fused_prope=True,
        prope_token_indices=indices,
        prope_frame_ids=None,
        cam_viewmats=views,
        cam_K=Ks,
        prope_kwargs={"camera_translation_transform": "linear"},
        prope_plan=plan,
    )
    assert PROPE_PLAN_COUNTERS["built"] == before_built + 1
    assert PROPE_PLAN_COUNTERS["reused"] == before_reused + 1
    assert plan.key[-1] == "linear"
    torch.testing.assert_close(q1, q2)


def test_inverse_cfg_exact_oracle_stopgrad_sigma_gate_and_video_only_skip():
    torch = pytest.importorskip("torch")

    class PromptSensitiveModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.4))
            self.calls = []

        def forward(self, **kwargs):
            v = kwargs["hidden_states"]
            a = kwargs["audio_hidden_states"]
            p = kwargs["encoder_hidden_states"]
            # Make conditional vs unconditional predictions cleanly distinguishable.
            prompt_gain = 1.0 + p.float().mean()
            self.calls.append(
                {
                    "grad_enabled": torch.is_grad_enabled(),
                    "prompt_len": int(p.shape[1]),
                    "prope_kwargs": kwargs.get("prope_kwargs"),
                    "prompt_gain": float(prompt_gain.item()),
                }
            )
            return self.scale * prompt_gain * v, self.scale * prompt_gain * a

    model = PromptSensitiveModel()
    silence = torch.full((2, 32, 263), -0.05)
    uncond_embeds = torch.full((1, 5120), 0.2, dtype=torch.bfloat16)
    uncond_tags = torch.tensor([1], dtype=torch.long)

    core = H3Stage0p5Core(
        model,
        silence,
        torch.device("cpu"),
        audio_enabled=True,
        audio_loss_weight=1.0,
        camera_translation_transform="linear",
        video_timestep_shift=12.0,
        audio_timestep_shift=3.0,
        coupled_av_timesteps=True,
        inverse_cfg_enabled=True,
        inverse_cfg_scale=3.5,
        inverse_cfg_audio_scale=3.5,
        inverse_cfg_sigma_min=0.15,
        uncond_prompt_embeds=uncond_embeds,
        uncond_text_token_tags=uncond_tags,
    )

    batch = SimpleNamespace(
        target_latents=torch.full((24, 47, 48, 84), 0.25),
        anchor_latents=torch.full((24, 1, 48, 84), 0.1),
        prompt_embeds=torch.full((3, 5120), 0.8, dtype=torch.bfloat16),
        text_token_tags=torch.tensor([1, 0, 1], dtype=torch.long),
        camera_viewmats=torch.eye(4).repeat(47, 1, 1),
        camera_K=torch.eye(3).repeat(47, 1, 1),
        has_audio=True,
        audio_latents=torch.linspace(-0.1, 0.2, 2 * 32 * 263)
        .reshape(2, 32, 263)
        .to(torch.bfloat16),
        audio_valid_fraction=torch.ones(263),
    )

    # Independent RNG + math oracle (seed=7 yields base_sigma well above sigma_min=0.15).
    seed = 7
    rng = torch.Generator().manual_seed(seed)
    torch.randn((1, 24, 1, 48, 84), generator=rng)
    an = torch.randn((1, 526, 32), generator=rng)
    vn = torch.randn((1, 24, 47, 48, 84), generator=rng)
    u = torch.rand((), generator=rng)
    sv = 12.0 * u / (1.0 + 11.0 * u)
    sa = 3.0 * u / (1.0 + 2.0 * u)
    vt, at = 1.0 - sv, 1.0 - sa
    assert float(sv) >= 0.15 and float(sa) >= 0.15

    param = torch.tensor(0.4, requires_grad=True)
    clean_v = batch.target_latents[None]
    noisy_v = vt * clean_v + (1.0 - vt) * vn
    vc = param * (1.0 + batch.prompt_embeds.float().mean()) * noisy_v
    vu = (param.detach() * (1.0 + uncond_embeds.float().mean()) * noisy_v).detach()
    v_tilde = inverse_cfg_velocity(vc, vu, scale=3.5)
    oracle_vl = (v_tilde - (clean_v - vn)).square().mean()

    clean_a = batch.audio_latents.float().permute(0, 2, 1).reshape(1, 526, 32)
    noisy_a = at * clean_a + (1.0 - at) * an
    ac = param * (1.0 + batch.prompt_embeds.float().mean()) * noisy_a
    au = (param.detach() * (1.0 + uncond_embeds.float().mean()) * noisy_a).detach()
    a_tilde = inverse_cfg_velocity(ac, au, scale=3.5)
    oracle_al = (a_tilde - (clean_a - an)).square().mean()
    oracle = oracle_vl + oracle_al
    oracle.backward()

    actual = core.forward_loss(batch, noise_seed=seed)
    actual.backward()
    torch.testing.assert_close(actual, oracle, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(model.scale.grad, param.grad, rtol=1e-5, atol=1e-5)
    assert len(model.calls) == 2
    assert model.calls[0]["grad_enabled"] is False and model.calls[0]["prompt_len"] == 1
    assert model.calls[1]["grad_enabled"] is True and model.calls[1]["prompt_len"] == 3
    assert model.calls[1]["prope_kwargs"] == {"camera_translation_transform": "linear"}
    assert core.last_losses["inverse_cfg_video_scale"] == 3.5
    assert core.last_losses["inverse_cfg_audio_scale"] == 3.5

    # Video-only row: must NOT return audio loss and must still run no-grad uncond pass.
    model.scale.grad = None
    model.calls.clear()
    vid_batch = copy.copy(batch)
    vid_batch.has_audio = False
    vid_batch.audio_latents = None
    vid_batch.audio_valid_fraction = None
    loss_vid = core.forward_loss(vid_batch, noise_seed=seed)
    loss_vid.backward()
    torch.testing.assert_close(loss_vid, oracle_vl, rtol=1e-5, atol=1e-5)
    assert core.last_losses["audio_loss"] == 0.0
    assert core.last_losses["has_audio"] == 0.0
    assert len(model.calls) == 2 and model.calls[0]["grad_enabled"] is False

    # High sigma_min gates scale back to 1.0 while STILL executing the no-grad pass (FSDP safety).
    core_gated = H3Stage0p5Core(
        model,
        silence,
        torch.device("cpu"),
        audio_enabled=True,
        audio_loss_weight=1.0,
        coupled_av_timesteps=True,
        inverse_cfg_enabled=True,
        inverse_cfg_scale=3.5,
        inverse_cfg_sigma_min=0.9999,
        uncond_prompt_embeds=uncond_embeds,
        uncond_text_token_tags=uncond_tags,
    )
    model.calls.clear()
    core_gated.forward_loss(vid_batch, noise_seed=seed)
    assert len(model.calls) == 2 and model.calls[0]["grad_enabled"] is False
    assert core_gated.last_losses["inverse_cfg_video_scale"] == 1.0


def test_uncond_empty_text_encoder_and_cache_roundtrip(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    class FakeTokenizer:
        def __call__(self, text, add_special_tokens=False):
            del add_special_tokens
            if text == "":
                return {"input_ids": []}
            return {"input_ids": [220]}

    class FakeTextEncoder:
        class _Model:
            def __call__(self, **kwargs):
                seq = kwargs["input_ids"].shape[1]
                hs = [torch.zeros(1, seq, 5120, dtype=torch.bfloat16) for _ in range(51)]
                hs[50] = torch.full((1, seq, 5120), 0.125, dtype=torch.bfloat16)
                return SimpleNamespace(hidden_states=hs)

        model = _Model()

    class FakeProcessor:
        def create_mm_token_type_ids(self, seqs):
            return [[0] * len(seqs[0])]

    # Empty string "" safely falls back to single space " " when tokenizer emits 0 IDs.
    embeds, tags = encode_uncond_prompt_condition(
        text="",
        processor=FakeProcessor(),
        tokenizer=FakeTokenizer(),
        text_encoder=FakeTextEncoder(),
        device=torch.device("cpu"),
    )
    assert tuple(embeds.shape) == (1, 5120)
    assert embeds.dtype == torch.bfloat16
    assert tags.tolist() == [1]

    cache_path = tmp_path / "uncond.safetensors"
    save_file(
        {"prompt_embeds": embeds, "text_token_tags": tags},
        str(cache_path),
        metadata={"schema": H3_UNCOND_SCHEMA, "uncond_text": " ", "qwen_hidden_state": "50"},
    )
    loaded_e, loaded_t, profile = load_uncond_prompt_cache(str(cache_path))
    torch.testing.assert_close(loaded_e, embeds)
    assert loaded_t.tolist() == [1]
    assert profile["tokens"] == 1 and profile["qwen_hidden_state"] == 50

    bad_path = tmp_path / "bad_uncond.safetensors"
    save_file({"prompt_embeds": embeds, "text_token_tags": torch.tensor([0])}, str(bad_path))
    with pytest.raises(DataContractError, match="TEXT_TAG"):
        load_uncond_prompt_cache(str(bad_path))


def test_sample_mean_audio_normalization_avoids_amplification(monkeypatch):
    torch = pytest.importorskip("torch")
    import solar.backends.minimax_h3.runtime as module

    runtime = H3TrainingRuntime.__new__(H3TrainingRuntime)
    runtime.torch = torch
    runtime.device = "cpu"
    runtime.core = SimpleNamespace(audio_loss_weight=1.0)
    runtime.config = {"train": {"stage": "stage0p5", "audio_loss_normalization": "sample_mean"}}
    runtime.train_cfg = runtime.config["train"]
    runtime.dist = SimpleNamespace(is_initialized=lambda: False)
    values = iter([SimpleNamespace(has_audio=x) for x in [False, False, False, True]])
    runtime._next_batch_collective = lambda: next(values)
    monkeypatch.setattr(module, "get_sp_rank", lambda: 0)
    runtime._prepare_audio_update(4)
    assert runtime.core.update_audio_scale == 1.0

    runtime.core.last_losses = dict(video_loss=2.0, audio_loss=0.0, has_audio=0.0)
    metrics = runtime._audio_metrics()
    assert metrics == dict(
        video_loss=2.0, audio_loss=0.0, audio_supervised_fraction=0.0, flow_matching=2.0
    )


def test_linear_scaled_transforms_preserve_exact_se3_relative_invariance_numpy_and_torch():
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.camera import (
        apply_camera_translation_transform as np_apply,
    )
    from solar.backends.minimax_h3.camera import (
        first_frame_relative_w2c,
        invert_se3,
        prepare_camera_suffix_matrices,
    )
    from solar.backends.minimax_h3.torch_prope import (
        apply_camera_translation_transform as th_apply,
    )
    from solar.backends.minimax_h3.torch_prope import (
        prope_matrices,
    )

    rng = np.random.default_rng(123)
    # Build 6 valid rigid c2w poses with large translations (~60m)
    c2w = np.broadcast_to(np.eye(4, dtype=np.float64), (6, 4, 4)).copy()
    for i in range(6):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        c2w[i, :3, :3] = q
        c2w[i, :3, 3] = rng.normal(scale=25.0, size=3)

    # First-frame relative W2C and shifted-anchor (frame 2) relative W2C
    v_anchor0 = first_frame_relative_w2c(c2w).astype(np.float32)
    c2w_shifted = np.roll(c2w, -2, axis=0)
    v_anchor2 = first_frame_relative_w2c(c2w_shifted).astype(np.float32)

    Ks = np.broadcast_to(np.eye(3, dtype=np.float32), (1, 6, 3, 3)).copy()
    Ks[..., 0, 0] = 0.5
    Ks[..., 1, 1] = 0.9
    Ks[..., 0, 2] = 0.5
    Ks[..., 1, 2] = 0.5

    for name, divisor in (("linear_d4", 4.0), ("linear_d5", 5.0), ("linear_d32", 32.0)):
        scaled0 = np_apply(v_anchor0, name)
        scaled2 = np_apply(v_anchor2, name)
        np.testing.assert_allclose(scaled0[..., :3, 3], v_anchor0[..., :3, 3] / divisor, rtol=1e-6)
        # Strict SE(3) relative invariance: PRoPE uses V_i V_j^{-1} = D_c (w2c_i c2w_j) D_c^{-1},
        # which is 100% independent of which anchor frame was chosen!
        rel_from_0 = scaled0[2] @ invert_se3(scaled0[5])
        rel_from_2 = scaled2[0] @ invert_se3(scaled2[3])
        np.testing.assert_allclose(rel_from_0, rel_from_2, rtol=1e-5, atol=1e-5)

        # Torch matches NumPy across both FP32 and BF16 inputs
        th_scaled = th_apply(torch.from_numpy(v_anchor0), name).numpy()
        np.testing.assert_allclose(th_scaled, scaled0, rtol=1e-6, atol=1e-6)

        np_mat = prepare_camera_suffix_matrices(v_anchor0[None], Ks, translation_transform=name)
        th_mat = prope_matrices(
            torch.from_numpy(v_anchor0[None]),
            torch.from_numpy(Ks),
            translation_transform=name,
        )
        np.testing.assert_allclose(th_mat[0].numpy(), np_mat.query, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(th_mat[1].numpy(), np_mat.key_value, rtol=1e-5, atol=1e-5)
        # Also verify BF16 input stays strictly finite via FP32 internal SE(3) inversion
        th_bf16 = prope_matrices(
            torch.from_numpy(v_anchor0[None]).to(torch.bfloat16),
            torch.from_numpy(Ks).to(torch.bfloat16),
            translation_transform=name,
        )
        assert all(bool(torch.isfinite(m.float()).all()) for m in th_bf16)


def test_image_only_inverse_cfg_slices_causal_prefix_and_rejects_malformed_tags():
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.stage0p5 import slice_image_only_prompt

    # Layout: 6 label tokens (tag=1) + 4 vision tokens (tag=0) + 5 caption tokens (tag=1)
    tags = torch.tensor([1] * 6 + [0] * 4 + [1] * 5, dtype=torch.long)
    prompt = torch.zeros((1, 15, 5120), dtype=torch.bfloat16)
    prompt[:, :10, :] = 0.25  # <Picture 1>: + vision prefix
    prompt[:, 10:, :] = 0.90  # trailing caption text
    u_prompt, u_tags = slice_image_only_prompt(prompt, tags)
    assert tuple(u_prompt.shape) == (1, 10, 5120)
    assert u_tags.tolist() == [1] * 6 + [0] * 4
    torch.testing.assert_close(u_prompt, prompt[:, :10, :])

    # Malformed tags: no vision tokens or non-contiguous vision span must raise
    with pytest.raises(ValueError, match="vision tokens"):
        slice_image_only_prompt(prompt, torch.ones(15, dtype=torch.long))
    bad_tags = torch.tensor([1, 0, 0, 1, 0, 1] + [1] * 9, dtype=torch.long)
    with pytest.raises(ValueError, match="contiguous"):
        slice_image_only_prompt(prompt, bad_tags)

    class RecorderModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(0.5))
            self.calls = []

        def forward(self, **kwargs):
            p = kwargs["encoder_hidden_states"]
            self.calls.append(
                (torch.is_grad_enabled(), int(p.shape[1]), kwargs.get("prope_kwargs"))
            )
            gain = 1.0 + p.float().mean()
            v_out = self.w * gain * kwargs["hidden_states"]
            a_out = self.w * gain * kwargs["audio_hidden_states"]
            return v_out, a_out

    model = RecorderModel()
    core = H3Stage0p5Core(
        model,
        torch.zeros((2, 32, 263)),
        torch.device("cpu"),
        audio_enabled=True,
        audio_loss_weight=1.0,
        camera_translation_transform="linear_d5",
        coupled_av_timesteps=True,
        inverse_cfg_enabled=True,
        inverse_cfg_uncond_mode="image_only",
        inverse_cfg_scale=3.5,
        inverse_cfg_sigma_min=0.0,
    )
    batch = SimpleNamespace(
        target_latents=torch.full((24, 47, 48, 84), 0.2),
        anchor_latents=torch.full((24, 1, 48, 84), 0.1),
        prompt_embeds=prompt[0],
        text_token_tags=tags,
        camera_viewmats=torch.eye(4).repeat(47, 1, 1),
        camera_K=torch.eye(3).repeat(47, 1, 1),
        has_audio=False,
        audio_latents=None,
        audio_valid_fraction=None,
    )
    loss = core.forward_loss(batch, noise_seed=7)
    loss.backward()
    assert model.calls == [
        (False, 10, {"camera_translation_transform": "linear_d5"}),
        (True, 15, {"camera_translation_transform": "linear_d5"}),
    ]
    assert core.last_losses["inverse_cfg_video_scale"] == pytest.approx(3.5)
    assert core.last_losses["has_audio"] == 0.0


def test_configurable_camera_magnitude_guards_in_align_and_config():
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.artifacts import H3CameraFilterError, align_h3_camera

    c2w = torch.eye(4, dtype=torch.float32).repeat(47, 1, 1)
    # 60m translation (fast camera trajectory within relaxed guard)
    c2w[:, 2, 3] = torch.linspace(0.0, 60.0, 47)
    K = torch.eye(3, dtype=torch.float32).repeat(47, 1, 1)
    K[:, 0, 0] = 0.5
    K[:, 1, 1] = 0.9
    K[:, 0, 2] = 0.5
    K[:, 1, 2] = 0.5
    tensors = {"camera_c2w": c2w, "camera_K": K}

    # Rejected under strict legacy 20.0 guard
    with pytest.raises(H3CameraFilterError):
        align_h3_camera(
            tensors,
            audit_latents=47,
            max_relative_translation=20.0,
            max_camera_absolute_value=20.0,
        )

    # Accepted under 100.0 guard
    views, _ = align_h3_camera(
        tensors, audit_latents=47, max_relative_translation=100.0, max_camera_absolute_value=100.0
    )
    assert float(views[:, :3, 3].abs().max()) == pytest.approx(60.0, rel=1e-5)

    # Corrupted 150m SLAM blowup still rejected under 100.0 guard
    c2w_bad = c2w.clone()
    c2w_bad[:, 2, 3] = torch.linspace(0.0, 150.0, 47)
    with pytest.raises(H3CameraFilterError):
        align_h3_camera(
            {"camera_c2w": c2w_bad, "camera_K": K},
            audit_latents=47,
            max_relative_translation=100.0,
            max_camera_absolute_value=100.0,
        )

    # Config rejects non-positive guard values and image_only + uncond_prompt_path clash
    cfg = load_config(STAGE0P5).mutable_copy()
    assert cfg["data"]["max_relative_translation"] == 80.0
    assert cfg["train"]["inverse_cfg"]["uncond_mode"] == "image_only"
    bad_cfg = load_config(STAGE0P5).mutable_copy()
    bad_cfg["data"]["max_relative_translation"] = 0.0
    with pytest.raises(ConfigurationError, match="max_relative_translation"):
        validate_h3_config(bad_cfg)
    bad_inv = load_config(STAGE0P5).mutable_copy()
    bad_inv["train"]["inverse_cfg"]["uncond_prompt_path"] = "/tmp/clash.safetensors"
    with pytest.raises(ConfigurationError, match="uncond_prompt_path"):
        validate_h3_config(bad_inv)


def test_video_only_stage0p5_invcfg_allows_custom_optimizer_and_ema_decay():
    config = load_config(STAGE0P5).mutable_copy()
    config["data"].pop("av", None)
    config["data"]["preencode_version"] = "h3.158f.v1"
    config["train"]["audio_loss_weight"] = 0.0
    config["train"].pop("audio_loss_normalization", None)
    config["distributed"]["world_size"] = 128
    config["train"]["global_batch_size"] = 64
    config["validation"]["sample_count"] = 64

    contract = validate_h3_config(config)
    assert contract.stage == "stage0p5"
    assert contract.camera_translation_transform == "linear_d32"
    assert config["train"]["optimizer"]["learning_rate"] == 5e-5
    assert config["train"]["optimizer"]["betas"] == [0.9, 0.99]
    assert config["train"]["optimizer"]["warmup_steps"] == 300
    assert config["checkpoint"]["ema"]["decay"] == 0.995

    # Checkpoint contract pins video-only h3.158f.v1 + linear_d32 + inverse_cfg without audio.
    kwargs = dict(encoder_profile={}, silence_profile={}, base_model={})
    c_vid = _checkpoint_contract(**kwargs, config=config)
    assert c_vid.data_generation == "h3.158f.v1"
    assert c_vid.camera_translation_transform == "linear_d32"
    assert c_vid.extras["inverse_cfg"]["enabled"] is True
    assert c_vid.extras["inverse_cfg"]["uncond_mode"] == "image_only"
    assert c_vid.extras["inverse_cfg"]["scale"] == 3.5
    assert "audio" not in c_vid.extras

    # Disabling inverse_cfg on video-only Stage0.5 still enforces legacy lr/warmup/ema defaults.
    legacy = copy.deepcopy(config)
    legacy["train"]["inverse_cfg"]["enabled"] = False
    with pytest.raises(ConfigurationError, match="learning_rate"):
        validate_h3_config(legacy)
