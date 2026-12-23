"""Oracles for H3 audio speedups, AnyFlow NFE4 shifts, and Stage2 unified SGF recipes."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from solar.backends.minimax_h3.config import validate_h3_config
from solar.backends.minimax_h3.runtime import H3TrainingRuntime, _checkpoint_contract
from solar.backends.minimax_h3.speedup import (
    SPEEDUP_ENVIRONMENT_DEFAULTS,
    apply_speedup_environment,
    speedup_enabled,
)
from solar.checkpoint import CheckpointTransaction, assert_resume_compatible
from solar.config import load_config
from solar.errors import ConfigurationError, DataContractError
from tests.backends.minimax_h3.audio_recipes import MEMORY, STAGE0P5, STAGE1
from tests.backends.minimax_h3.test_frozen_audio_adapter import contract as source_contract
from tests.backends.minimax_h3.test_stage1_audio import configuration as stage1_configuration
from tests.backends.minimax_h3.test_stage2_audio import configuration as stage2_configuration
from tests.backends.minimax_h3.test_stage2_audio_runtime import make_runtime


@pytest.mark.parametrize("route", ["plain", "event", "memory"])
def test_anyflow_stage1_generation_uses_shifted_nfe4_schedule(route):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.memory_data import MemoryCondition
    from solar.backends.minimax_h3.stage1_audio import H3JointStage1Core
    from solar.backends.minimax_h3.stage1_memory import H3MemoryStage1Core
    from solar.backends.minimax_h3.torch_flow import shift_sigma
    from solar.data.event import EventCondition

    recorded_pairs: list[tuple[float, float, float, float]] = []

    class RecordingCore(H3MemoryStage1Core if route == "memory" else H3JointStage1Core):
        def _forward(self, inputs, *, chunks, current_only, clean, noisy, times, ends=None, **kw):
            assert ends is not None
            recorded_pairs.append(
                (float(times[0]), float(times[1]), float(ends[0]), float(ends[1]))
            )
            return (
                0.1 * noisy[0] + float(times[0]) - float(ends[0]),
                0.2 * noisy[1] + float(times[1]) - float(ends[1]),
            )

    cfg = stage1_configuration("anyflow_forward_map")
    assert cfg["train"]["objective"] == "anyflow_forward_map"
    assert cfg["validation"]["num_inference_steps"] == 4
    core = RecordingCore(
        object(),
        torch.zeros(2, 32, 263),
        "cpu",
        cfg["train"],
        latent_height=2,
        latent_width=2,
    )
    batch = SimpleNamespace(
        anchor_latents=torch.randn(24, 1, 2, 2),
        prompt_embeds=torch.zeros(3, 5120, dtype=torch.bfloat16),
        text_token_tags=torch.tensor([1, 0, 1]),
        camera_viewmats=torch.eye(4).repeat(47, 1, 1),
        camera_K=torch.eye(3).repeat(47, 1, 1),
        source_frame_indices=torch.arange(158),
    )
    if route == "event":
        batch.event = EventCondition(torch.randn(2, 5120, dtype=torch.bfloat16), 34, "event-id")
    elif route == "memory":
        batch.memory = MemoryCondition(
            torch.randn(24, 45, 2, 2),
            torch.eye(4).repeat(93, 1, 1),
            torch.eye(3).repeat(93, 1, 1),
            "mem-id",
        )

    out = core.generate(batch, noise_seed=11, num_inference_steps=4)
    assert out.video.shape == (1, 24, 47, 2, 2)
    assert out.audio_rows.shape == (1, 526, 32)
    assert len(recorded_pairs) == 40

    grid = torch.linspace(1.0, 0.0, 5)
    expected_step_pairs = [
        (
            float(1.0 - shift_sigma(grid[i], 12.0)),
            float(1.0 - shift_sigma(grid[i], 3.0)),
            float(1.0 - shift_sigma(grid[i + 1], 12.0)),
            float(1.0 - shift_sigma(grid[i + 1], 3.0)),
        )
        for i in range(4)
    ]
    torch.testing.assert_close(
        torch.tensor([p[0] for p in expected_step_pairs]),
        torch.tensor([0.0, 1.0 / 37.0, 1.0 / 13.0, 0.2]),
    )
    torch.testing.assert_close(
        torch.tensor([p[1] for p in expected_step_pairs]),
        torch.tensor([0.0, 0.1, 0.25, 0.5]),
    )
    for chunk in range(10):
        chunk_slice = recorded_pairs[4 * chunk : 4 * (chunk + 1)]
        torch.testing.assert_close(
            torch.tensor(chunk_slice), torch.tensor(expected_step_pairs), rtol=1e-6, atol=1e-6
        )


def test_speedup_environment_defaults_overrides_and_contract_invariance():
    env_s1 = {"SOLARWM_H3_ATTENTION": "flash"}
    s1 = load_config(STAGE1).mutable_copy()
    assert speedup_enabled(s1) is True
    applied_s1 = apply_speedup_environment(s1, environ=env_s1)
    assert "PYTORCH_CUDA_ALLOC_CONF" not in applied_s1
    assert "SOLARWM_H3_ATTENTION" not in applied_s1
    assert env_s1["SOLARWM_H3_ATTENTION"] == "flash"
    assert applied_s1["SOLARWM_H3_W6"] == "segments"
    assert applied_s1["SOLARWM_H3_STAGE1_PREFIX_REUSE"] == "1"

    env_s2: dict[str, str] = {}
    s2 = stage2_configuration()
    applied_s2 = apply_speedup_environment(s2, environ=env_s2)
    assert applied_s2["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert applied_s2 == {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        **SPEEDUP_ENVIRONMENT_DEFAULTS,
    }

    s2_off = copy.deepcopy(s2)
    s2_off["train"]["speedup"] = False
    c_on = _checkpoint_contract(config=s2, encoder_profile={}, silence_profile={}, base_model={})
    c_off = _checkpoint_contract(
        config=s2_off, encoder_profile={}, silence_profile={}, base_model={}
    )
    assert c_on == c_off
    assert_resume_compatible(c_on, c_off)

    bad = copy.deepcopy(s2)
    bad["train"]["speedup"] = "yes"
    with pytest.raises(ConfigurationError, match="speedup"):
        validate_h3_config(bad)


@pytest.mark.parametrize("route", ["plain", "event", "memory"])
def test_joint_stage1_anyflow_prefix_reuse_matches_full_forward_and_backward(monkeypatch, route):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3 import segmented_attention as seg_mod
    from solar.backends.minimax_h3.memory_data import MemoryCondition
    from solar.backends.minimax_h3.stage1_audio import H3JointStage1Core
    from solar.backends.minimax_h3.stage1_memory import H3MemoryStage1Core
    from solar.backends.minimax_h3.torch_prope import prope_qkv
    from solar.data.event import EventCondition

    class TransformerOracle(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.v_in = torch.nn.Linear(96, 128, bias=False)
            self.a_in = torch.nn.Linear(32, 128, bias=False)
            self.t_in = torch.nn.Linear(16, 128, bias=False)
            self.e_in = torch.nn.Linear(16, 128, bias=False)
            self.q_proj = torch.nn.ModuleList(
                [torch.nn.Linear(128, 128, bias=False) for _ in range(2)]
            )
            self.k_proj = torch.nn.ModuleList(
                [torch.nn.Linear(128, 128, bias=False) for _ in range(2)]
            )
            self.v_proj = torch.nn.ModuleList(
                [torch.nn.Linear(128, 128, bias=False) for _ in range(2)]
            )
            self.v_out = torch.nn.Linear(128, 96, bias=False)
            self.a_out = torch.nn.Linear(128, 32, bias=False)
            self.calls: list[int] = []

        def forward(self, **kw):
            seq_len = int(kw["position_ids"].shape[0])
            self.calls.append(seq_len)
            packed = torch.zeros(1, seq_len, 128, dtype=torch.float32)
            packed = packed.index_copy(
                1, kw["text_indices"], self.t_in(kw["encoder_hidden_states"][..., :16].float())
            )
            packed = packed.index_copy(
                1, kw["video_indices"], self.v_in(kw["hidden_states"].float())
            )
            packed = packed.index_copy(
                1, kw["audio_indices"], self.a_in(kw["audio_hidden_states"].float())
            )
            if kw.get("event_hidden_states") is not None:
                packed = packed.index_copy(
                    1, kw["event_indices"], self.e_in(kw["event_hidden_states"][..., :16].float())
                )
            t_tok = kw["timestep"][kw["timestep_indices"]].view(1, seq_len, 1)
            r_tok = kw["r_timestep"][kw["timestep_indices"]].view(1, seq_len, 1)
            pos = kw["position_ids"].float()
            phase = (pos[:, 0:1] * 0.01 + pos[:, 1:2] * 0.02 + pos[:, 2:3] * 0.03).view(
                1, seq_len, 1
            )
            packed = packed * (1.0 + 0.2 * t_tok + 0.1 * r_tok) + 0.05 * torch.sin(phase)

            cam_idx = kw["prope_token_indices"]
            cam_frames = kw["prope_frame_ids"]
            full_v = torch.eye(4).repeat(1, seq_len, 1, 1)
            full_k = torch.eye(3).repeat(1, seq_len, 1, 1)
            full_v[:, cam_idx] = kw["cam_viewmats"][:, cam_frames]
            full_k[:, cam_idx] = kw["cam_K"][:, cam_frames]

            for layer in range(2):
                q = self.q_proj[layer](packed)[:, :, None, :]
                k = self.k_proj[layer](packed)[:, :, None, :]
                v = self.v_proj[layer](packed)[:, :, None, :]
                qp, kp, vp, apply_out = prope_qkv(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    viewmats=full_v,
                    Ks=full_k,
                )
                att = seg_mod.segment_attention(
                    qp.transpose(1, 2),
                    kp.transpose(1, 2),
                    vp.transpose(1, 2),
                    kw["attention_mask"],
                    layer,
                )
                att = apply_out(att.transpose(1, 2)).transpose(1, 2)[:, :, 0, :]
                packed = packed + 0.25 * att
            return (
                self.v_out(packed.index_select(1, kw["video_indices"])),
                self.a_out(packed.index_select(1, kw["audio_indices"])),
            )

    cfg = stage1_configuration("anyflow_forward_map")
    torch.manual_seed(123)
    batch = SimpleNamespace(
        target_latents=torch.randn(24, 47, 2, 2),
        anchor_latents=torch.randn(24, 1, 2, 2),
        prompt_embeds=torch.randn(3, 5120, dtype=torch.bfloat16),
        text_token_tags=torch.tensor([1, 0, 1]),
        camera_viewmats=torch.eye(4).repeat(47, 1, 1),
        camera_K=torch.eye(3).repeat(47, 1, 1),
        has_audio=True,
        audio_latents=torch.randn(2, 32, 263).to(torch.bfloat16),
        audio_valid_fraction=torch.ones(263),
        source_frame_indices=torch.arange(158),
    )
    batch.camera_viewmats[:, 0, 3] = torch.linspace(0.0, 0.9, 47)
    if route == "event":
        batch.event = EventCondition(torch.randn(3, 5120, dtype=torch.bfloat16), 34, "event-id")
    elif route == "memory":
        views = torch.eye(4).repeat(95, 1, 1)
        views[:, 1, 3] = torch.linspace(-0.4, 0.4, 95)
        batch.memory = MemoryCondition(
            torch.randn(24, 45, 2, 2),
            views,
            torch.eye(3).repeat(95, 1, 1),
            "mem-id",
        )

    core_cls = H3MemoryStage1Core if route == "memory" else H3JointStage1Core

    model_ref = TransformerOracle()
    core_ref = core_cls(
        model_ref, torch.zeros(2, 32, 263), "cpu", cfg["train"], latent_height=2, latent_width=2
    )
    monkeypatch.setattr(seg_mod, "_PREFIX_REUSE", False)
    loss_ref = core_ref.forward_loss(batch, noise_seed=17)
    loss_ref.backward()

    model_fast = copy.deepcopy(model_ref)
    model_fast.zero_grad(set_to_none=True)
    model_fast.calls.clear()
    core_fast = core_cls(
        model_fast, torch.zeros(2, 32, 263), "cpu", cfg["train"], latent_height=2, latent_width=2
    )
    monkeypatch.setattr(seg_mod, "_PREFIX_REUSE", True)
    before_cap = seg_mod.REUSE_COUNTERS["captured_layers"]
    before_suf = seg_mod.REUSE_COUNTERS["suffix_layers"]
    loss_fast = core_fast.forward_loss(batch, noise_seed=17)
    loss_fast.backward()

    assert seg_mod.REUSE_COUNTERS["captured_layers"] - before_cap == 2
    assert seg_mod.REUSE_COUNTERS["suffix_layers"] - before_suf == 4
    # Calls 1 and 2 evaluate only 1 dummy text + 45 noisy video + 510 noisy audio = 556 rows!
    assert model_fast.calls[1] == 556 and model_fast.calls[2] == 556
    assert model_fast.calls[0] > 1000 and model_fast.calls[3] == model_fast.calls[0]
    torch.testing.assert_close(loss_fast, loss_ref, rtol=1e-5, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(
        model_ref.named_parameters(), model_fast.named_parameters(), strict=True
    ):
        assert n1 == n2
        torch.testing.assert_close(p2.grad, p1.grad, rtol=2e-4, atol=2e-6)


def test_joint_stage2_planned_kv_window_and_pieces_match_eager(monkeypatch):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3 import stage2_audio_attention as attn_mod
    from solar.backends.minimax_h3.stage2_audio import H3JointSGFCore

    class SGFModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(7)
            self.v_proj = torch.nn.Linear(96, 128, bias=False)
            self.a_proj = torch.nn.Linear(32, 128, bias=False)
            self.v_out = torch.nn.Linear(128, 96, bias=False)
            self.a_out = torch.nn.Linear(128, 32, bias=False)

        @staticmethod
        def rope(positions):
            phase = positions.sum(-1)[:, None].float() * torch.linspace(0.001, 0.05, 96)
            return phase.cos(), phase.sin()

        @staticmethod
        def rotate(x, c, s):
            a, b, tail = x[..., :48], x[..., 48:96], x[..., 96:]
            c1, c2 = c[None, :, None, :48], c[None, :, None, 48:96]
            s1, s2 = s[None, :, None, :48], s[None, :, None, 48:96]
            return torch.cat((a * c1 - b * s1, b * c2 + a * s2, tail), dim=-1)

        def forward(self, **kw):
            control = kw["sgf_attention"].prepare_rotaries(self.rope)
            seq = len(kw["token_tags"])
            packed = torch.zeros(1, seq, 128, dtype=torch.float32)
            packed = packed.index_copy(1, kw["video_indices"], self.v_proj(kw["hidden_states"]))
            packed = packed.index_copy(
                1, kw["audio_indices"], self.a_proj(kw["audio_hidden_states"])
            )
            t_scale = kw["timestep"][kw["timestep_indices"]].view(1, seq, 1)
            packed = packed * (0.5 + t_scale)

            def attend(q, k, v):
                return torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                ).transpose(1, 2)

            for layer in range(2):
                out = control.attend(
                    packed[:, :, None] * 0.2,
                    packed[:, :, None] * 0.2,
                    packed[:, :, None],
                    layer=layer,
                    apply_rotary=self.rotate,
                    attend=attend,
                )
                packed = packed + 0.1 * out[:, :, 0]
            return (
                self.v_out(packed.index_select(1, kw["video_indices"])),
                self.a_out(packed.index_select(1, kw["audio_indices"])),
            )

    cfg = stage2_configuration()
    core_kwargs = {
        "train": cfg["train"],
        "latent_height": 2,
        "latent_width": 2,
        "camera_translation_transform": cfg["model"]["camera_translation_transform"],
    }
    batch = SimpleNamespace(
        target_latents=torch.randn(24, 47, 2, 2),
        anchor_latents=torch.randn(24, 1, 2, 2),
        prompt_embeds=torch.zeros(3, 5120, dtype=torch.bfloat16),
        text_token_tags=torch.tensor([1, 0, 1]),
        camera_viewmats=torch.eye(4).repeat(47, 1, 1),
        camera_K=torch.eye(3).repeat(47, 1, 1),
    )
    batch.camera_viewmats[:, 0, 3] = torch.linspace(0.0, 0.5, 47)

    model_eager = SGFModel()
    core_eager = H3JointSGFCore(model_eager, torch.zeros(2, 32, 263), "cpu", **core_kwargs)
    monkeypatch.setattr(attn_mod, "_PLAN_ENABLED", False)
    monkeypatch.setattr(attn_mod, "_KV_WINDOW", False)
    monkeypatch.setattr(attn_mod, "_PIECES", False)
    monkeypatch.setenv("SOLARWM_H3_DEFER_FINITE", "0")
    gen_e = torch.Generator().manual_seed(33)
    in_e = core_eager.prepare_inputs(batch, generator=gen_e)
    roll_e = core_eager.rollout(in_e, generator=gen_e, exit_index=2)
    rep_e = core_eager.replay(in_e, roll_e)
    (rep_e[0].square().mean() + rep_e[1].square().mean()).backward()

    model_fast = copy.deepcopy(model_eager)
    model_fast.zero_grad(set_to_none=True)
    core_fast = H3JointSGFCore(model_fast, torch.zeros(2, 32, 263), "cpu", **core_kwargs)
    monkeypatch.setattr(attn_mod, "_PLAN_ENABLED", True)
    monkeypatch.setattr(attn_mod, "_KV_WINDOW", True)
    monkeypatch.setattr(attn_mod, "_PIECES", True)
    monkeypatch.setenv("SOLARWM_H3_DEFER_FINITE", "1")
    before_counters = dict(attn_mod.JOINT_PLAN_COUNTERS)
    gen_f = torch.Generator().manual_seed(33)
    in_f = core_fast.prepare_inputs(batch, generator=gen_f)
    roll_f = core_fast.rollout(in_f, generator=gen_f, exit_index=2)
    rep_f = core_fast.replay(in_f, roll_f)
    (rep_f[0].square().mean() + rep_f[1].square().mean()).backward()

    assert attn_mod.JOINT_PLAN_COUNTERS["built"] > before_counters["built"]
    assert attn_mod.JOINT_PLAN_COUNTERS["reused"] > before_counters["reused"]
    assert (
        attn_mod.JOINT_PLAN_COUNTERS["kv_window_built"] - before_counters["kv_window_built"] == 20
    )
    assert (
        attn_mod.JOINT_PLAN_COUNTERS["kv_window_reused"] - before_counters["kv_window_reused"] == 80
    )
    assert attn_mod.JOINT_PLAN_COUNTERS["replay_pieces"] - before_counters["replay_pieces"] == 2
    for a, b in zip(roll_f.clean, roll_e.clean, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    for a, b in zip(rep_f, rep_e, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    for (_, p1), (_, p2) in zip(
        model_eager.named_parameters(), model_fast.named_parameters(), strict=True
    ):
        torch.testing.assert_close(p2.grad, p1.grad, rtol=2e-4, atol=2e-6)


def test_stage2_adaptive_warmup_audio_ramp_gt_prefix_and_missing_audio_supervision(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    default_rt = make_runtime(tmp_path / "default_off", monkeypatch, warmup=1)
    assert default_rt.config["train"]["gt_prefix_prob"] == 0.0
    no_target_batch = copy.deepcopy(default_rt._next_batch_collective())
    delattr(no_target_batch, "target_latents")
    default_rt._next_batch_collective = lambda: no_target_batch
    st_off = default_rt.train_outer_step()
    assert st_off["critic_prefix_chunks"] == 0.0
    st_off2 = default_rt.train_outer_step()
    assert st_off2["student_updated"] == 1.0 and st_off2["student_prefix_chunks"] == 0.0

    runtime = make_runtime(tmp_path, monkeypatch, warmup=0)
    runtime.config["train"].update(
        critic_warmup_steps=0,
        critic_warmup_min=4,
        critic_warmup_max=10,
        critic_warmup_window=2,
        critic_warmup_improvement=0.5,
        audio_ramp_student_steps=10,
        gt_prefix_prob=1.0,
        gt_prefix_min_chunks=2,
        gt_prefix_max_chunks=2,
    )
    runtime.critic_warmup_done = False
    runtime.critic_warmup_end = 0
    runtime.critic_warmup_history = []
    # Missing recorded audio on conditioning batch still supervises generated audio in Stage2!
    batch = runtime._next_batch_collective()
    batch.has_audio = False
    batch.audio_latents = None
    batch.audio_valid_fraction = None

    # First 3 steps: still inside adaptive warmup (count < 4)
    for _ in range(3):
        st = runtime.train_outer_step()
        assert st["student_updated"] == 0.0 and st["critic_warmup"] == 1.0
        assert st["critic_prefix_chunks"] == 2.0

    # Save mid-warmup and verify exact resume across plateau detection
    H3TrainingRuntime.save_checkpoint(runtime, 3)
    mid_ckpt = next(tmp_path.rglob("checkpoint-manifest.json")).parent
    expected_tail = [runtime.train_outer_step() for _ in range(3)]
    assert expected_tail[0]["critic_warmup_done"] == 1.0
    assert expected_tail[1]["student_updated"] == 1.0
    assert expected_tail[1]["audio_ramp"] == pytest.approx(0.1)
    assert expected_tail[1]["student_prefix_chunks"] == 2.0
    assert runtime.model.audio_scale.grad is None  # zeroed after optimizer.step
    assert expected_tail[1]["loss_student_audio"] > 0.0

    restored = make_runtime(tmp_path / "restored", monkeypatch, warmup=0)
    restored.config["train"].update(runtime.config["train"])
    restored.critic_warmup_done = False
    restored.critic_warmup_end = 0
    restored.critic_warmup_history = []
    restored._next_batch_collective = runtime._next_batch_collective
    restored.load_checkpoint(str(mid_ckpt))
    got_tail = [restored.train_outer_step() for _ in range(3)]
    for g, e in zip(got_tail, expected_tail, strict=True):
        assert g["student_updated"] == e["student_updated"]
        assert g["critic_warmup_done"] == e["critic_warmup_done"]
        assert g["loss_critic"] == pytest.approx(e["loss_critic"])
        assert g["loss_student"] == pytest.approx(e["loss_student"])

    # Also verify checkpoint save/resume AFTER adaptive warmup has completed
    post_dir = tmp_path / "post_warmup"
    runtime.runtime_cfg["output_dir"] = str(post_dir)
    H3TrainingRuntime.save_checkpoint(runtime, runtime.global_step)
    post_ckpt = next(post_dir.rglob("checkpoint-manifest.json")).parent
    restored_post = make_runtime(tmp_path / "restored_post", monkeypatch, warmup=0)
    restored_post.config["train"].update(runtime.config["train"])
    restored_post.critic_warmup_done = False
    restored_post.critic_warmup_end = 0
    restored_post.critic_warmup_history = []
    restored_post.load_checkpoint(str(post_ckpt))
    assert restored_post.critic_warmup_done is True
    assert restored_post.critic_warmup_end == 4
    assert restored_post.student_step == 1


def test_stage2_weights_accept_decfg_stage0p5_with_different_audio_loss_weight(tmp_path):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.stage2_audio_weights import load_joint_sgf_weights

    decfg = load_config(
        STAGE0P5,
        [
            "train.inverse_cfg.enabled=false",
            "train.audio_loss_weight=0.3",
            "train.audio_loss_normalization=supervised_mean",
        ],
    ).mutable_copy()
    validate_h3_config(decfg)
    c = source_contract(decfg)
    key = "base_model.model.projection.lora_A.weight"
    param = torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.bfloat16))
    with CheckpointTransaction(tmp_path / "decfg_s05") as tx:
        torch.save({"state": {key: torch.ones_like(param)}}, tx.path / "adapter.pt")
        torch.save(
            {"schema": "solarwm.minimax-h3-ema.v1", "shadow": {key: torch.full((2, 3), 3.0)}},
            tx.path / "ema.pt",
        )
        saved = tx.commit(
            step=10, contract=c, required_components=("adapter.pt", "ema.pt"), metadata={}
        )
    s2 = stage2_configuration()
    s2["model"]["camera_translation_transform"] = c.camera_translation_transform
    assert s2["train"]["audio_loss_weight"] == 1.0
    enc_path = tmp_path / "encoder.json"
    enc_path.write_text(json.dumps(c.extras["encoder_profile"]))
    s2["data"]["encoder_contract_path"] = str(enc_path)
    for role in ("teacher", "critic"):
        with torch.no_grad():
            param.zero_()
        s2["checkpoint"]["initialization"][role].update(path=str(saved.path), weight_source="ema")
        receipt = load_joint_sgf_weights(
            config=s2, role=role, lora=SimpleNamespace(parameter_by_key={key: param})
        )
        assert saved.manifest_digest in receipt
        assert bool((param == 3).all())


def test_memory_allow_nonmemory_fill_validation_and_config_guards(monkeypatch):
    from solar.backends.minimax_h3 import memory_sampling
    from solar.data import IndexRow

    mem_cfg = load_config(MEMORY).mutable_copy()
    assert mem_cfg["validation"]["allow_nonmemory_fill"] is True
    assert validate_h3_config(mem_cfg).stage == "stage1"

    non_mem = load_config(STAGE1).mutable_copy()
    non_mem["validation"]["allow_nonmemory_fill"] = True
    with pytest.raises(ConfigurationError, match="allow_nonmemory_fill"):
        validate_h3_config(non_mem)

    rows = [
        IndexRow.from_mapping(
            i,
            {
                "sample_id": f"m{i}",
                "key": f"m{i}",
                "shard": "0.tar",
                "num_frames": 158,
                "fps": 24,
                "start_frame": 0,
                "memory": {"k": 1},
            },
        )
        for i in range(2)
    ] + [
        IndexRow.from_mapping(
            2 + i,
            {
                "sample_id": f"n{i}",
                "key": f"n{i}",
                "shard": "0.tar",
                "num_frames": 158,
                "fps": 24,
                "start_frame": 0,
                "memory": None,
            },
        )
        for i in range(3)
    ]
    monkeypatch.setattr(memory_sampling, "read_index", lambda _: rows)
    captured: dict[str, object] = {}

    def fake_super_init(self, **kw):
        captured.update(kw)
        self.fixed_validation = bool(kw.get("fixed_validation"))
        selected = set(kw["fixed_validation_sample_ids"])
        self.rows = [r for r in rows if r.sample_id in selected]

    monkeypatch.setattr(memory_sampling.H3PreencodedStream, "__init__", fake_super_init)

    with pytest.raises(DataContractError, match="fewer Memory samples"):
        memory_sampling.H3MemoryStream(
            index="dummy",
            fixed_validation=True,
            fixed_validation_sample_count=4,
            fixed_validation_selection_seed=0,
        )

    stream = memory_sampling.H3MemoryStream(
        index="dummy",
        fixed_validation=True,
        fixed_validation_sample_count=4,
        fixed_validation_selection_seed=0,
        allow_nonmemory_fill=True,
    )
    assert len(stream.rows) == 4
    assert {"m0", "m1"} <= {r.sample_id for r in stream.rows}
