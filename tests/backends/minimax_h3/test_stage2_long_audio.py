"""Tests for Joint AV sliding-window camera rebasing and Stage2 long tuning."""

from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

from solar.backends.minimax_h3.config import validate_h3_config
from solar.backends.minimax_h3.joint_layout import audio_edge
from solar.backends.minimax_h3.long_stage2 import (
    H3LongStage2Stream,
    build_dynamic_palindrome_cameras,
)
from solar.backends.minimax_h3.sgf_attention import H3RawKVCache
from solar.backends.minimax_h3.stage2_audio import H3JointSGFCore
from solar.backends.minimax_h3.stage2_audio_attention import (
    JointSGFAttention,
    JointSGFLayoutCache,
)
from solar.backends.minimax_h3.stage2_runtime import H3SGFTrainingRuntime
from solar.backends.minimax_h3.torch_prope import _invert_se3
from solar.config import load_config
from solar.errors import ConfigurationError
from solar.runtime import Topology

ROOT = Path(__file__).resolve().parents[3]
LONG_CFG_PATH = ROOT / "configs/solar_wm_audio/minimax_h3/stage2-long-158f-audio-lora384-sp4.yaml"


def _make_trajectory(torch_mod, num_slots: int):
    t = torch_mod.linspace(0.0, 70.0, num_slots, dtype=torch_mod.float32)
    yaw = torch_mod.linspace(0.0, 1.1, num_slots, dtype=torch_mod.float32)
    pitch = 0.15 * torch_mod.sin(torch_mod.linspace(0.0, 3.0, num_slots, dtype=torch_mod.float32))
    cy, sy = torch_mod.cos(yaw), torch_mod.sin(yaw)
    cp, sp = torch_mod.cos(pitch), torch_mod.sin(pitch)

    c2w = torch_mod.eye(4, dtype=torch_mod.float32).repeat(1, num_slots, 1, 1)
    r_yaw = torch_mod.eye(3, dtype=torch_mod.float32).repeat(num_slots, 1, 1)
    r_yaw[:, 0, 0], r_yaw[:, 0, 2] = cy, sy
    r_yaw[:, 2, 0], r_yaw[:, 2, 2] = -sy, cy
    r_pitch = torch_mod.eye(3, dtype=torch_mod.float32).repeat(num_slots, 1, 1)
    r_pitch[:, 1, 1], r_pitch[:, 1, 2] = cp, -sp
    r_pitch[:, 2, 1], r_pitch[:, 2, 2] = sp, cp

    c2w[0, :, :3, :3] = torch_mod.matmul(r_yaw, r_pitch)
    c2w[0, :, 0, 3] = 0.35 * t
    c2w[0, :, 1, 3] = 0.05 * torch_mod.sin(t * 0.2)
    c2w[0, :, 2, 3] = -0.95 * t
    c2w[0, 0] = torch_mod.eye(4, dtype=torch_mod.float32)

    views = _invert_se3(c2w)
    views[0, 0] = torch_mod.eye(4, dtype=torch_mod.float32)
    K = torch_mod.eye(3, dtype=torch_mod.float32).repeat(1, num_slots, 1, 1)
    K[..., 0, 0] = 0.85
    K[..., 1, 1] = 1.45
    K[..., 0, 2] = 0.5
    K[..., 1, 2] = 0.5
    return views, K


def _make_toy_joint_model(torch_mod, train_cfg):
    class ToyJointModel(torch_mod.nn.Module):
        def __init__(self):
            super().__init__()
            torch_mod.manual_seed(7)
            self.video_proj = torch_mod.nn.Linear(96, 128, bias=False)
            self.audio_proj = torch_mod.nn.Linear(32, 128, bias=False)
            self.q_proj = torch_mod.nn.ModuleList(
                [torch_mod.nn.Linear(128, 128, bias=False) for _ in range(2)]
            )
            self.k_proj = torch_mod.nn.ModuleList(
                [torch_mod.nn.Linear(128, 128, bias=False) for _ in range(2)]
            )
            self.v_proj = torch_mod.nn.ModuleList(
                [torch_mod.nn.Linear(128, 128, bias=False) for _ in range(2)]
            )
            self.video_out = torch_mod.nn.Linear(128, 96, bias=False)
            self.audio_out = torch_mod.nn.Linear(128, 32, bias=False)
            self.score_cam_log: list = []

        @staticmethod
        def rope(positions):
            theta = positions[:, :1].float() * 0.01
            c = torch_mod.cos(theta).repeat(1, 96)
            s = torch_mod.sin(theta).repeat(1, 96)
            pad_one = torch_mod.ones((positions.shape[0], 32), dtype=torch_mod.float32)
            pad_zero = torch_mod.zeros((positions.shape[0], 32), dtype=torch_mod.float32)
            return torch_mod.cat((c, pad_one), dim=-1), torch_mod.cat((s, pad_zero), dim=-1)

        @staticmethod
        def apply_rotary(x, cos, sin):
            c = cos[None, :, None, :].to(x.dtype)
            s = sin[None, :, None, :].to(x.dtype)
            x0, x1 = x[..., ::2], x[..., 1::2]
            c0, s0 = c[..., ::2], s[..., ::2]
            return torch_mod.stack((x0 * c0 - x1 * s0, x0 * s0 + x1 * c0), dim=-1).flatten(-2)

        def forward(self, **kw):
            n_tok = len(kw["token_tags"])
            packed = torch_mod.zeros(1, n_tok, 128, dtype=torch_mod.float32)
            packed = packed.index_copy(
                1, kw["video_indices"], self.video_proj(kw["hidden_states"].float())
            )
            packed = packed.index_copy(
                1, kw["audio_indices"], self.audio_proj(kw["audio_hidden_states"].float())
            )
            packed = packed.index_copy(
                1, kw["text_indices"], kw["encoder_hidden_states"][..., :128].float()
            )
            times = kw["timestep"][kw["timestep_indices"]].view(1, n_tok, 1)
            packed = packed * (0.6 + 0.4 * times)

            if "sgf_attention" not in kw:
                self.score_cam_log.append(kw["cam_viewmats"].detach().clone())
                packed = packed.clone()
                packed[:, kw["prope_token_indices"], 96:99] = (
                    packed[:, kw["prope_token_indices"], 96:99]
                    + 0.05 * kw["cam_viewmats"][:, kw["prope_frame_ids"], :3, 3]
                )
                for layer in range(2):
                    q = self.q_proj[layer](packed)[:, :, None, :]
                    k = self.k_proj[layer](packed)[:, :, None, :]
                    v = self.v_proj[layer](packed)[:, :, None, :]
                    out = torch_mod.nn.functional.scaled_dot_product_attention(
                        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                    )
                    packed = packed + 0.2 * out[:, 0, :, :]
                return (
                    self.video_out(packed.index_select(1, kw["video_indices"])),
                    self.audio_out(packed.index_select(1, kw["audio_indices"])),
                )

            control = kw["sgf_attention"].prepare_rotaries(self.rope)

            def attend(q, k, v):
                return torch_mod.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                ).transpose(1, 2)

            for layer in range(2):
                q = self.q_proj[layer](packed)[:, :, None, :]
                k = self.k_proj[layer](packed)[:, :, None, :]
                v = self.v_proj[layer](packed)[:, :, None, :]
                out = control.attend(
                    q, k, v, layer=layer, apply_rotary=self.apply_rotary, attend=attend
                )
                packed = packed + 0.2 * out[:, :, 0, :]
            return (
                self.video_out(packed.index_select(1, kw["video_indices"])),
                self.audio_out(packed.index_select(1, kw["audio_indices"])),
            )

    model = ToyJointModel()
    core = H3JointSGFCore(
        model,
        torch_mod.zeros(2, 32, 263),
        "cpu",
        train_cfg,
        latent_height=2,
        latent_width=2,
    )
    return model, core


@pytest.mark.parametrize("planned", [False, True])
def test_sliding_window_camera_rebasing_prefix_invariance_and_first_frame_zeroing(
    monkeypatch, planned
):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3 import stage2_audio_attention as attn_mod

    monkeypatch.setattr(attn_mod, "_PLAN_ENABLED", planned)
    monkeypatch.setattr(attn_mod, "_KV_WINDOW", planned)

    total_chunks = 57
    views, K = _make_trajectory(torch, 1 + 5 * total_chunks)
    views_before = views.clone()
    tags = np.array([1, 0, 1], dtype=np.int64)
    lc = JointSGFLayoutCache(tags, total_chunks=total_chunks, height=2, width=2, device="cpu")
    eye4 = torch.eye(4, dtype=torch.float32)

    captured_calls: list = []
    real_prope_sep = attn_mod.prope_qkv_separate

    def spy_prope_sep(q, k, v, **kw):
        captured_calls.append(
            (kw["query_viewmats"].detach().clone(), kw["key_viewmats"].detach().clone())
        )
        return real_prope_sep(q, k, v, **kw)

    if not planned:
        monkeypatch.setattr(attn_mod, "prope_qkv_separate", spy_prope_sep)

    def attend(q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)

    cache_off = H3RawKVCache()
    cache_on = H3RawKVCache()
    torch.manual_seed(19)

    for chunk in range(total_chunks):
        spec = lc.layout_for_chunk(chunk)
        n_rows = len(spec.packed.tags)
        prefix = spec.segments[0][3]
        q = torch.randn(1, n_rows, 1, 128)
        k = torch.randn(1, n_rows, 1, 128)
        v = torch.randn(1, n_rows, 1, 128)

        ctrl_off = JointSGFAttention(
            spec, views, K, cache=cache_off, commit_cache=True, local_window_camera=False
        ).prepare_rotaries(lambda p: (torch.ones(len(p), 128), torch.zeros(len(p), 128)))
        ctrl_on = JointSGFAttention(
            spec, views, K, cache=cache_on, commit_cache=True, local_window_camera=True
        ).prepare_rotaries(lambda p: (torch.ones(len(p), 128), torch.zeros(len(p), 128)))

        captured_calls.clear()
        with torch.no_grad():
            out_off = ctrl_off.attend(
                q, k, v, layer=0, apply_rotary=lambda x, *_r: x, attend=attend
            )
            out_on = ctrl_on.attend(q, k, v, layer=0, apply_rotary=lambda x, *_r: x, attend=attend)

        torch.testing.assert_close(out_on[:, :prefix], out_off[:, :prefix], rtol=0, atol=0)
        if chunk <= 5:
            torch.testing.assert_close(out_on, out_off, rtol=0, atol=0)
        else:
            assert not torch.allclose(out_on[:, prefix:], out_off[:, prefix:])
            if not planned:
                _, off_kv = captured_calls[1]
                pref_qv, pref_kv = captured_calls[2]
                on_qv, on_kv = captured_calls[3]
                torch.testing.assert_close(pref_qv, eye4.repeat(1, prefix, 1, 1), rtol=0, atol=0)
                torch.testing.assert_close(pref_kv, eye4.repeat(1, prefix, 1, 1), rtol=0, atol=0)
                text_rows = spec.packed.text_indices
                torch.testing.assert_close(
                    on_kv[:, text_rows], eye4.repeat(1, len(text_rows), 1, 1), rtol=0, atol=0
                )
                w_first_v = on_kv[:, prefix]
                assert float(torch.linalg.vector_norm(w_first_v[:, :3, 3]).item()) < 1e-6
                torch.testing.assert_close(
                    on_qv[:, 5:], eye4.repeat(1, on_qv.shape[1] - 5, 1, 1), rtol=0, atol=0
                )
                anchor_idx = int(spec.packed.camera_indices[0].item())
                first_chunk = chunk - 5
                vid_indices = [anchor_idx]
                cursor = prefix
                for c_id in range(first_chunk, chunk + 1):
                    vid_indices.extend(range(cursor, cursor + 5))
                    cursor += len(spec.chunk_positions[c_id])
                sub_on = on_kv[0, vid_indices]
                sub_off = off_kv[0, vid_indices]
                torch.testing.assert_close(
                    sub_on[:, :3, :3], sub_off[:, :3, :3], rtol=1e-6, atol=1e-6
                )
                rel_on = torch.matmul(sub_on.unsqueeze(1), _invert_se3(sub_on).unsqueeze(0))
                rel_off = torch.matmul(sub_off.unsqueeze(1), _invert_se3(sub_off).unsqueeze(0))
                torch.testing.assert_close(rel_on, rel_off, rtol=1e-4, atol=1e-4)

    torch.testing.assert_close(views, views_before, rtol=0, atol=0)


@pytest.mark.parametrize(
    "mode",
    ["eager", "planned", "planned_kv_window_pieces"],
)
@pytest.mark.parametrize("segment_index", [0, 1])
@pytest.mark.parametrize("sink", [0, 3])
def test_rollout_replay_equivalence_and_backward_gradients(monkeypatch, mode, segment_index, sink):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3 import stage2_audio_attention as attn_mod
    from solar.backends.minimax_h3.stage1_audio import JointInputs

    plan_on = mode != "eager"
    kv_pieces_on = mode == "planned_kv_window_pieces"
    monkeypatch.setattr(attn_mod, "_PLAN_ENABLED", plan_on)
    monkeypatch.setattr(attn_mod, "_KV_WINDOW", kv_pieces_on)
    monkeypatch.setattr(attn_mod, "_PIECES", kv_pieces_on)

    cfg = load_config(LONG_CFG_PATH).mutable_copy()
    cfg["train"]["student_sink_video_latents"] = sink
    student_model, core = _make_toy_joint_model(torch, cfg["train"])
    if sink:
        core.camera_translation_transform = "linear_d32"
    critic_model, _ = _make_toy_joint_model(torch, cfg["train"])
    teacher_model, _ = _make_toy_joint_model(torch, cfg["train"])
    teacher_model.requires_grad_(False)
    with torch.no_grad():
        teacher_model.video_out.weight.mul_(0.8)
        critic_model.audio_out.weight.mul_(1.2)

    views, K = _make_trajectory(torch, 100)
    views_snapshot = views.clone()
    inputs = JointInputs(
        prompt=torch.randn(1, 3, 5120, dtype=torch.bfloat16),
        tags=torch.tensor([1, 0, 1], dtype=torch.long),
        anchor=torch.randn(1, 1, 96, dtype=torch.float32),
        views=views,
        intrinsics=K,
    )

    sink_clean = None
    tail_clean = None
    local_anchor = None
    if segment_index > 0:
        gen0 = torch.Generator().manual_seed(101)
        r0 = core.rollout(inputs, generator=gen0, exit_index=3, segment_index=0)
        a0, a1 = audio_edge(4), audio_edge(9)
        tail_clean = (r0.clean[0][:, :, 20:45].clone(), r0.clean[1][:, :, a0:a1].clone())
        local_anchor = r0.clean[0][:, :, 45:46].clone()
        if sink:
            sink_clean = (r0.clean[0][:, :, :5], r0.clean[1][:, :, : audio_edge(1)])

    for exit_idx in (1, 3):
        gen = torch.Generator().manual_seed(202 + exit_idx)
        rollout = core.rollout(
            inputs,
            generator=gen,
            exit_index=exit_idx,
            segment_index=segment_index,
            tail_clean=tail_clean,
            sink_clean=sink_clean,
        )
        with torch.no_grad():
            replayed_v, replayed_a = core.replay(inputs, rollout)
        torch.testing.assert_close(replayed_v, rollout.clean[0][:, :, :47], rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(replayed_a, rollout.clean[1][:, :, :263], rtol=2e-5, atol=2e-5)

    student_model.zero_grad(set_to_none=True)
    critic_model.zero_grad(set_to_none=True)
    teacher_model.score_cam_log.clear()
    critic_model.score_cam_log.clear()

    gen = torch.Generator().manual_seed(303)
    rollout = core.rollout(
        inputs,
        generator=gen,
        exit_index=2,
        segment_index=segment_index,
        tail_clean=tail_clean,
        sink_clean=sink_clean,
    )
    stu_loss, _, _ = core.student_loss(
        inputs,
        rollout,
        teacher_model,
        critic_model,
        segment_index=segment_index,
        local_anchor=local_anchor,
    )
    assert bool(torch.isfinite(stu_loss))
    stu_loss.backward()
    stu_grads = [p.grad for p in student_model.parameters() if p.requires_grad]
    assert stu_grads and all(g is not None and bool(torch.isfinite(g).all()) for g in stu_grads)
    assert any(float(g.abs().max().item()) > 0.0 for g in stu_grads)

    crit_loss, _, _ = core.critic_loss(
        inputs,
        rollout,
        critic_model,
        segment_index=segment_index,
        local_anchor=local_anchor,
    )
    assert bool(torch.isfinite(crit_loss))
    crit_loss.backward()
    crit_grads = [p.grad for p in critic_model.parameters() if p.requires_grad]
    assert crit_grads and all(g is not None and bool(torch.isfinite(g).all()) for g in crit_grads)
    assert any(float(g.abs().max().item()) > 0.0 for g in crit_grads)

    torch.testing.assert_close(inputs.views, views_snapshot, rtol=0, atol=0)
    if segment_index == 0:
        torch.testing.assert_close(
            teacher_model.score_cam_log[0], views_snapshot[:, :48], rtol=0, atol=0
        )
        torch.testing.assert_close(
            critic_model.score_cam_log[0], views_snapshot[:, :48], rtol=0, atol=0
        )
    else:
        torch.testing.assert_close(
            teacher_model.score_cam_log[0][:, 0], torch.eye(4).unsqueeze(0), rtol=1e-6, atol=1e-6
        )
        torch.testing.assert_close(
            teacher_model.score_cam_log[0][:, 1], torch.eye(4).unsqueeze(0), rtol=1e-6, atol=1e-6
        )


def test_dynamic_palindrome_cameras_and_condition_only_domain_mixing(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save

    views47, K47 = _make_trajectory(torch, 47)
    pal_cfg = {
        "enabled": True,
        "physical_latents": 282,
        "forward_turn_frame_range": [34, 46],
        "return_turn_frame_range": [0, 8],
        "full_origin_return_prob": 1.0,
        "ease_window_range": [6, 8],
    }
    v_a, k_a = build_dynamic_palindrome_cameras(
        views47, K47, target_latents=282, palindrome_cfg=pal_cfg, deterministic=False, seed=11
    )
    v_b, _ = build_dynamic_palindrome_cameras(
        views47, K47, target_latents=282, palindrome_cfg=pal_cfg, deterministic=False, seed=29
    )
    assert v_a.shape == (1, 282, 4, 4) and k_a.shape == (1, 282, 3, 3)
    assert not torch.allclose(v_a, v_b)
    r = v_a[0, :, :3, :3]
    assert float((torch.matmul(r, r.transpose(-1, -2)) - torch.eye(3)).abs().max()) < 1e-5
    assert float(torch.linalg.vector_norm(v_a[0, 50:, :3, 3], dim=-1).min()) < 1e-6

    views282, K282 = _make_trajectory(torch, 282)
    v_nat, k_nat = build_dynamic_palindrome_cameras(
        views282, K282, target_latents=282, palindrome_cfg=pal_cfg, deterministic=False, seed=99
    )
    torch.testing.assert_close(v_nat, views282, rtol=0, atol=0)
    torch.testing.assert_close(k_nat, K282, rtol=0, atol=0)

    shard_rel = "shards/00000.tar"
    shard_path = tmp_path / shard_rel
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    index_rows = []
    with tarfile.open(shard_path, "w") as tf:
        for i, (dom, is_long) in enumerate(
            [("alpha_dom", True), ("alpha_dom", True), ("beta_dom", False), ("beta_dom", False)]
        ):
            n_pix = 957 if is_long else 158
            n_lat = 282 if is_long else 47
            c2w = torch.eye(4, dtype=torch.float32).repeat(n_lat, 1, 1)
            c2w[:, 2, 3] = -torch.linspace(0.0, 45.0 if is_long else 5.0, n_lat)
            cam_k = torch.eye(3, dtype=torch.float32).repeat(n_lat, 1, 1)
            cam_k[:, 0, 0] = 0.8
            cam_k[:, 1, 1] = 1.4
            cam_k[:, 0, 2] = 0.5
            cam_k[:, 1, 2] = 0.5
            payload = save(
                {
                    "anchor_latents": torch.zeros((24, 1, 48, 84), dtype=torch.bfloat16),
                    "prompt_embeds": torch.zeros((4, 5120), dtype=torch.bfloat16),
                    "text_token_tags": torch.tensor([1, 0, 1, 1], dtype=torch.int64),
                    "source_frame_indices": torch.arange(n_pix, dtype=torch.int64),
                    "camera_c2w": c2w,
                    "camera_K": cam_k,
                }
            )
            member_name = f"{dom}_{i}.tensors.safetensors"
            ti = tarfile.TarInfo(member_name)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))
            index_rows.append(
                {
                    "sample_id": f"{dom}/clip_{i}",
                    "key": f"{dom}_clip_{i}",
                    "dataset": dom,
                    "shard": shard_rel,
                    "shard_size": 0,
                    "shard_generation": "1",
                    "start_frame": 0,
                    "num_frames": n_pix,
                    "fps": 24.0,
                    "epoch_repeats": 1,
                    "h3_preencoded_member": member_name,
                    "h3_provenance_member": "prov.json",
                    "manifest_member": "manifest.json",
                    "tensor_digest": hashlib.blake2s(payload).hexdigest(),
                }
            )
    shard_size = shard_path.stat().st_size
    for r in index_rows:
        r["shard_size"] = shard_size
    idx_path = tmp_path / "index.train.jsonl.gz"
    with gzip.open(idx_path, "wt", encoding="utf-8") as gz:
        for r in index_rows:
            gz.write(json.dumps(r) + "\n")

    contract_path = tmp_path / "encoder-contract.json"
    contract_path.write_text(
        json.dumps({"condition_only": True, "family": "minimax_h3", "format": "h3.957f.cond.v2"})
    )

    cfg = load_config(LONG_CFG_PATH).mutable_copy()
    cfg["data"]["transport"]["root"] = str(tmp_path)
    cfg["data"]["index_root"] = str(tmp_path)
    cfg["data"]["encoder_contract_path"] = str(contract_path)
    cfg["data"]["long"]["domain_weights"] = {"alpha_dom": 0.85, "beta_dom": 0.15}

    stream = H3LongStage2Stream(
        config=cfg,
        index_field="train_index",
        root=str(tmp_path),
        index=str(idx_path),
        topology=Topology(1, 0, 1, 0, sp_size=1),
        seed=42,
        encoder_contract_path=str(contract_path),
        shuffle_buffer=16,
        num_workers=1,
        camera_audit_latents=47,
        audio_enabled=True,
    )
    try:
        counts = {"alpha_dom": 0, "beta_dom": 0}
        for step_i in range(80):
            if step_i == 20:
                saved_state = stream.state_dict()
            batch = stream.next()
            assert batch.target_latents is None
            assert batch.has_audio is False
            counts[batch.dataset_source] += 1
            expected_cams = 282 if batch.dataset_source == "alpha_dom" else 47
            assert int(batch.camera_viewmats.shape[0]) == expected_cams
        assert counts["alpha_dom"] > counts["beta_dom"] * 2
        stream.load_state_dict(saved_state)
    finally:
        stream.close()


@pytest.mark.parametrize("sink", [0, 3])
def test_stateful_long_outer_steps_and_long_validation_generate(tmp_path, monkeypatch, sink):
    torch = pytest.importorskip("torch")

    cfg = load_config(LONG_CFG_PATH).mutable_copy()
    cfg["runtime"]["output_dir"] = str(tmp_path)
    cfg["distributed"]["world_size"] = 4
    cfg["train"]["global_batch_size"] = 1
    cfg["train"]["critic_warmup_steps"] = 0
    cfg["train"]["critic_warmup_min"] = 0
    cfg["train"]["critic_warmup_max"] = 0
    cfg["train"]["critic_updates_per_student"] = 1
    cfg["train"]["student_sink_video_latents"] = sink
    cfg["train"]["long_rollout"]["segment_choices"] = [2]
    cfg["train"]["long_rollout"]["segment_weights"] = [1.0]

    student, core = _make_toy_joint_model(torch, cfg["train"])
    core.camera_translation_transform = cfg["model"]["camera_translation_transform"]
    critic, _ = _make_toy_joint_model(torch, cfg["train"])
    teacher, _ = _make_toy_joint_model(torch, cfg["train"])
    teacher.requires_grad_(False)
    with torch.no_grad():
        teacher.video_out.weight.mul_(0.8)
        critic.audio_out.weight.mul_(1.2)

    class LoRA:
        def __init__(self, mod):
            self.parameter_by_key = dict(mod.named_parameters())
            self.parameters = tuple(mod.parameters())

    views47, K47 = _make_trajectory(torch, 47)
    batch = SimpleNamespace(
        target_latents=None,
        anchor_latents=torch.randn(24, 1, 2, 2),
        prompt_embeds=torch.zeros(3, 5120, dtype=torch.bfloat16),
        text_token_tags=torch.tensor([1, 0, 1]),
        camera_viewmats=views47[0],
        camera_K=K47[0],
        has_audio=False,
        audio_latents=None,
        audio_valid_fraction=None,
    )

    runtime = H3SGFTrainingRuntime.__new__(H3SGFTrainingRuntime)
    runtime.config = cfg
    runtime.train_cfg = cfg["train"]
    runtime.checkpoint_cfg = cfg["checkpoint"]
    runtime.runtime_cfg = cfg["runtime"]
    runtime.stage, runtime._global_step, runtime.student_step = "stage2", 0, 0
    runtime.torch, runtime.dist = torch, torch.distributed
    runtime.device, runtime.rank, runtime.is_main = "cpu", 0, False
    runtime.topology = SimpleNamespace(raw_world_size=1, raw_rank=0)
    runtime.model, runtime.teacher, runtime.core, runtime.lora = (
        student,
        teacher,
        core,
        LoRA(student),
    )
    runtime.optimizer = torch.optim.AdamW(student.parameters(), lr=1e-4)
    runtime.scheduler = torch.optim.lr_scheduler.LambdaLR(runtime.optimizer, lambda _: 1.0)
    c_opt = torch.optim.AdamW(critic.parameters(), lr=1e-4)
    runtime.extra_roles = {
        "critic": dict(
            model=critic,
            lora=LoRA(critic),
            optimizer=c_opt,
            scheduler=torch.optim.lr_scheduler.LambdaLR(c_opt, lambda _: 1.0),
        )
    }
    runtime.ema = None
    runtime._finite_clip_norm = lambda params, limit: (
        True,
        float(torch.nn.utils.clip_grad_norm_(tuple(params), limit)),
    )
    runtime._next_batch_collective = lambda: batch

    seg_history = []
    for _ in range(3):
        stats = runtime.train_outer_step()
        seg_history.append(int(stats["student_segment_index"]))
        for session in (runtime._student_long_session, runtime._critic_long_session):
            if session.state is not None:
                assert (session.state.sink_clean is not None) == bool(sink)
        assert stats["student_grad_norm"] > 0.0
        assert stats["critic_grad_norm"] > 0.0
    assert seg_history == [0, 1, 0]

    generated = core.generate(
        batch,
        noise_seed=42,
        num_inference_steps=4,
        decode_latents=282,
        rollout_latents=285,
        palindrome_cfg=cfg["data"]["long"]["palindrome"],
    )
    assert generated.video.shape == (1, 24, 282, 2, 2)
    assert generated.audio_rows.shape == (1, 2 * 1595, 32)
    assert bool(torch.isfinite(generated.video).all())
    assert bool(torch.isfinite(generated.audio_rows).all())


def test_stage2_long_yaml_cleanliness_and_contract_validation():
    raw_text = LONG_CFG_PATH.read_text(encoding="utf-8")
    assert "#" not in raw_text
    lowered = raw_text.lower()
    for scheme in ("gs:", "s3:", "${"):
        assert scheme not in lowered

    loaded = yaml.safe_load(raw_text)

    def check_paths(val, key=""):
        if isinstance(val, dict):
            for k, v in val.items():
                check_paths(v, str(k))
        elif isinstance(val, list):
            for item in val:
                check_paths(item, key)
        elif isinstance(val, str) and (
            "path" in key or "root" in key or "index" in key or key == "output_dir"
        ):
            assert val.startswith("/path/to/") or not val.startswith("/")

    check_paths(loaded)
    for spec in loaded["checkpoint"]["initialization"].values():
        assert spec["weight_source"] == "ema/live"

    cfg = load_config(LONG_CFG_PATH).mutable_copy()
    contract = validate_h3_config(cfg)
    assert contract.stage == "stage2"
    assert contract.camera_translation_transform == "linear_d32"
    assert cfg["train"]["local_window_camera"] is False
    assert cfg["train"]["student_sink_video_latents"] == 3
    assert cfg["distributed"]["world_size"] == 256
    assert cfg["train"]["global_batch_size"] == 64
    assert cfg["validation"]["sample_count"] == 64
    assert cfg["validation"]["pixel_frames"] == 957
    assert cfg["validation"]["decode_latents"] == 282
    assert cfg["validation"]["rollout_latents"] == 285
    parents = cfg["checkpoint"]["initialization"]
    assert parents["student"]["weight_source"] == parents["teacher"]["weight_source"] == "ema"
    assert parents["critic"]["weight_source"] == "live"
    override = "checkpoint.initialization.critic.weight_source=ema"
    with pytest.raises(ConfigurationError, match=r"critic\.weight_source"):
        validate_h3_config(load_config(LONG_CFG_PATH, [override]).values)

    short_val = copy.deepcopy(cfg)
    short_val["validation"]["pixel_frames"] = 158
    short_val["validation"]["latent_frames"] = 47
    short_val["validation"]["decode_latents"] = 47
    short_val["validation"]["rollout_latents"] = 50
    short_val["validation"]["camera_frames"] = 158
    with pytest.raises(ConfigurationError, match="decode_latents"):
        validate_h3_config(short_val)


def test_peft_sidecar_2200ema_and_critic_init_plus_generated_only_validation_publish(tmp_path):
    import json

    import numpy as np
    import torch
    from safetensors.torch import save_file

    from solar.backends.minimax_h3.stage2_audio_weights import load_joint_sgf_weights
    from solar.inference.comparison import publish_comparison_partition

    ckpt = tmp_path / "checkpoint_model_002200"
    ckpt.mkdir()
    (ckpt / "COMPLETE.json").write_text(
        json.dumps(
            {
                "schema": "solarwm.legacy-checkpoint-publication.v1",
                "status": "complete",
                "step": 2200,
                "manifest_digest": "abcd1234",
            }
        ),
        encoding="utf-8",
    )
    param_a = torch.randn(4, 8, dtype=torch.bfloat16)
    param_b = torch.randn(8, 4, dtype=torch.bfloat16)
    save_file(
        {
            "base_model.model._fsdp_wrapped_module.blocks.0.q.lora_A.default.weight": param_a,
            "base_model.model._fsdp_wrapped_module.blocks.0.q.lora_B.default.weight": param_b,
        },
        str(ckpt / "adapter_model_ema.safetensors"),
    )
    torch.save(
        {
            "global_step": 2200,
            "config": {
                "h3_runtime_contract": {
                    "model_family": "minimax_h3",
                    "stage": "stage2_sgf",
                    "pixel_frames": 158,
                    "encoded_latents": 47,
                    "target_latents": 47,
                    "target_height": 768,
                    "target_width": 1344,
                    "video_timestep_shift": 12.0,
                    "audio_timestep_shift": 3.0,
                    "keyframe_noise_aug": 0.999,
                    "camera_prope": {"relative_translation_transform": "logd4"},
                    "unified_audio": {"schema": "h3.unified-audio-sgf.v1"},
                }
            },
        },
        ckpt / "model.pt",
    )
    critic_a = torch.randn(4, 8, dtype=torch.bfloat16)
    critic_b = torch.randn(8, 4, dtype=torch.bfloat16)
    torch.save(
        {
            "schema": "solarwm.h3-sgf-critic.v1",
            "global_step": 2200,
            "numpy_rng": np.random.get_state(),
            "adapter": {
                "base_model.model.blocks.0.q.lora_A.default.weight": critic_a,
                "base_model.model.blocks.0.q.lora_B.default.weight": critic_b,
            },
        },
        ckpt / "critic.pt",
    )

    class DummyLoRA:
        def __init__(self):
            self.parameter_by_key = {
                "base_model.model.blocks.0.q.lora_A.weight": torch.nn.Parameter(
                    torch.zeros_like(param_a)
                ),
                "base_model.model.blocks.0.q.lora_B.weight": torch.nn.Parameter(
                    torch.zeros_like(param_b)
                ),
            }

    cfg = load_config(LONG_CFG_PATH).mutable_copy()
    cfg["model"]["camera_translation_transform"] = "logd4"
    cfg["train"]["student_sink_video_latents"] = 0
    cfg["checkpoint"]["initialization"]["student"] = {
        "path": str(ckpt),
        "weight_source": "ema",
        "stage": "stage2",
    }
    cfg["checkpoint"]["initialization"]["critic"] = {
        "path": str(ckpt),
        "weight_source": "live",
        "stage": "stage2",
    }

    stu_lora = DummyLoRA()
    stu_id = load_joint_sgf_weights(config=cfg, role="student", lora=stu_lora)
    assert "stage2:ema:step=2200" in stu_id
    assert torch.equal(
        stu_lora.parameter_by_key["base_model.model.blocks.0.q.lora_A.weight"], param_a
    )

    crit_lora = DummyLoRA()
    crit_id = load_joint_sgf_weights(config=cfg, role="critic", lora=crit_lora)
    assert "stage2:critic_live:step=2200" in crit_id
    assert torch.equal(
        crit_lora.parameter_by_key["base_model.model.blocks.0.q.lora_A.weight"], critic_a
    )

    src = tmp_path / "staging"
    slot_dir = src / "slot-000"
    slot_dir.mkdir(parents=True)
    (slot_dir / "generated.mp4").write_bytes(b"fake-mp4-with-audio")
    (slot_dir / "manifest.json").write_text(
        json.dumps(
            {
                "case": {
                    "slot": 0,
                    "sample_id": "abot/0001",
                    "start_frame": 0,
                    "noise_seed": 42,
                    "metadata": {"dataset": "abot", "output_pixel_frames": 957},
                },
                "shape": [1, 3, 957, 768, 1344],
                "metrics": {"finite_fraction": 1.0},
                "provenance": {},
            }
        ),
        encoding="utf-8",
    )
    run_root = tmp_path / "run"
    dest = run_root / "validation" / "step_000020_live"
    records = publish_comparison_partition(
        src,
        dest,
        step=20,
        pass_name="live",
        cases=1,
        dp_world_size=1,
        sp_size=4,
        run_root=run_root,
    )
    assert len(records) == 1
    assert records[0].compare_path.read_bytes() == b"fake-mp4-with-audio"


def test_small_domain_21_shards_across_16_nodes_128g_never_starves_any_node(tmp_path):
    import json

    from solar.backends.minimax_h3.long_stage2 import H3LongStage2Stream
    from solar.runtime import Topology

    contract_path = tmp_path / "encoder-contract.json"
    contract_path.write_text(
        json.dumps({"condition_only": True, "family": "minimax_h3"}), encoding="utf-8"
    )
    rows = []
    for i in range(1249):
        shard_idx = i // 60
        rows.append(
            json.dumps(
                {
                    "sample_id": f"omniworld/{i:05d}",
                    "key": f"{i:05d}",
                    "shard": f"omniworld/shards/train/cond-train-{shard_idx:05d}.tar",
                    "dataset": "omniworld",
                    "start_frame": 0,
                    "epoch_repeats": 1,
                }
            )
        )
    for i in range(600):
        shard_idx = i // 4
        rows.append(
            json.dumps(
                {
                    "sample_id": f"spatialvid-clean/{i:05d}",
                    "key": f"sv{i:05d}",
                    "shard": f"spatialvid-clean/shards/train/cond-train-{shard_idx:05d}.tar",
                    "dataset": "spatialvid-clean",
                    "start_frame": 0,
                    "epoch_repeats": 1,
                }
            )
        )
    idx_path = tmp_path / "train-index.jsonl"
    idx_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    cfg = load_config(LONG_CFG_PATH).mutable_copy()
    cfg["data"]["index_root"] = str(tmp_path)
    cfg["data"]["train_index"] = "train-index.jsonl"
    cfg["data"]["encoder_contract_path"] = str(contract_path)
    cfg["data"]["long"]["sources"] = [
        {
            "name": "missing3",
            "weight": 1.0,
            "train_index": "train-index.jsonl",
            "encoder_contract_path": str(contract_path),
            "domain_weights": {"spatialvid-clean": 0.7, "omniworld": 0.3},
        }
    ]

    for node_id in range(16):
        for local_dp in range(2):
            dp_rank = node_id * 2 + local_dp
            raw_rank = dp_rank * 4
            topo = Topology(
                raw_world_size=128,
                raw_rank=raw_rank,
                local_world_size=8,
                local_rank=local_dp * 4,
                sp_size=4,
            )
            stream = H3LongStage2Stream(
                config=cfg,
                index_field="train_index",
                root=str(tmp_path),
                index=str(idx_path),
                topology=topo,
                seed=42,
                encoder_contract_path=str(contract_path),
                num_workers=8,
                audio_enabled=True,
            )
            assert len(stream._streams) == 2
            stream.close()


def test_long_stage2_sparse_camera_valid_substream_never_hangs(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import torch

    from solar.backends.minimax_h3 import long_stage2 as ls2
    from solar.backends.minimax_h3.artifacts import H3ArtifactBatch, H3CameraFilterError
    from solar.runtime import Topology

    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    rows = []
    for i in range(64):
        shard_rel = f"s-{i % 8:02d}.tar"
        (shard_dir / shard_rel).write_bytes(b"stub")
        rows.append(
            {
                "sample_id": f"omniworld/clip_{i:04d}",
                "key": f"k_{i:04d}",
                "shard": shard_rel,
                "shard_size": 4,
                "dataset": "omniworld",
                "num_frames": 158,
                "fps": 24.0,
                "start_frame": 0,
                "epoch_repeats": 1,
            }
        )
    idx_path = tmp_path / "train.jsonl"
    idx_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    contract_path = tmp_path / "contract.json"
    contract_path.write_text(json.dumps({"family": "minimax_h3", "condition_only": True}))

    def fake_read(self: Any, row: Any, plan: Any) -> H3ArtifactBatch:
        if row.ordinal % 8 != 7:
            raise H3CameraFilterError("camera rejected")
        return H3ArtifactBatch(
            sample_id=row.sample_id,
            start_frame=0,
            plan_fingerprint="fp",
            target_latents=torch.zeros((24, 1, 48, 84), dtype=torch.bfloat16),
            anchor_latents=torch.zeros((24, 1, 48, 84), dtype=torch.bfloat16),
            prompt_embeds=torch.zeros((4, 5120), dtype=torch.bfloat16),
            text_token_tags=torch.zeros((4,), dtype=torch.int64),
            source_frame_indices=torch.arange(158, dtype=torch.int64),
            camera_viewmats=torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(47, 1, 1),
            camera_K=torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(47, 1, 1),
            source_fps=24.0,
            validation_slot=None,
            validation_noise_seed=None,
            dataset_source="omniworld",
        )

    monkeypatch.setattr(ls2._SingleConditionSourceStream, "read_artifact", fake_read)
    cfg = {
        "action": "train",
        "train": {"stage": "stage2"},
        "data": {
            "root": str(shard_dir),
            "index_root": str(tmp_path),
            "train_index": "train.jsonl",
            "test_index": "train.jsonl",
            "encoder_contract_path": str(contract_path),
            "pixel_frames": 158,
            "encoded_latents": 47,
            "train_target_latents": 47,
            "frame_sampling": "contiguous",
            "random_start": False,
            "seed": 42,
            "num_workers": 8,
            "av": {"enabled": True},
            "long": {
                "enabled": True,
                "allow_condition_only": True,
                "sources": [
                    {
                        "name": "s_omni",
                        "weight": 1.0,
                        "root": str(shard_dir),
                        "index_root": str(tmp_path),
                        "train_index": "train.jsonl",
                        "test_index": "train.jsonl",
                        "encoder_contract_path": str(contract_path),
                    }
                ],
            },
        },
    }

    for dp_rank in range(32):
        topo = Topology(
            raw_world_size=128,
            raw_rank=dp_rank * 4,
            local_world_size=8,
            local_rank=(dp_rank * 4) % 8,
            sp_size=4,
        )
        stream = ls2.H3LongStage2Stream(
            config=cfg,
            index_field="train_index",
            root=str(shard_dir),
            index=str(idx_path),
            topology=topo,
            seed=42,
            num_workers=8,
            encoder_contract_path=str(contract_path),
            fixed_validation=False,
        )
        try:
            for _ in range(6):
                batch = stream.next()
                assert batch.dataset_source == "omniworld"
        finally:
            stream.close()


def test_long_stage2_all_rejected_substream_falls_back_cleanly(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import torch

    from solar.backends.minimax_h3 import long_stage2 as ls2
    from solar.backends.minimax_h3.artifacts import H3ArtifactBatch, H3CameraFilterError
    from solar.runtime import Topology

    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    (shard_dir / "s.tar").write_bytes(b"stub")
    for name, ds in [("bad.jsonl", "bad_dom"), ("good.jsonl", "good_dom")]:
        rows = [
            {
                "sample_id": f"{ds}/clip_{i}",
                "key": f"k_{i}",
                "shard": "s.tar",
                "shard_size": 4,
                "dataset": ds,
                "num_frames": 158,
                "fps": 24.0,
                "start_frame": 0,
                "epoch_repeats": 1,
            }
            for i in range(16)
        ]
        (tmp_path / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    contract_path = tmp_path / "contract.json"
    contract_path.write_text(json.dumps({"family": "minimax_h3", "condition_only": True}))

    def fake_read(self: Any, row: Any, plan: Any) -> H3ArtifactBatch:
        if "bad_dom" in row.sample_id:
            raise H3CameraFilterError("all rejected")
        return H3ArtifactBatch(
            sample_id=row.sample_id,
            start_frame=0,
            plan_fingerprint="fp",
            target_latents=torch.zeros((24, 1, 48, 84), dtype=torch.bfloat16),
            anchor_latents=torch.zeros((24, 1, 48, 84), dtype=torch.bfloat16),
            prompt_embeds=torch.zeros((4, 5120), dtype=torch.bfloat16),
            text_token_tags=torch.zeros((4,), dtype=torch.int64),
            source_frame_indices=torch.arange(158, dtype=torch.int64),
            camera_viewmats=torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(47, 1, 1),
            camera_K=torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(47, 1, 1),
            source_fps=24.0,
            validation_slot=None,
            validation_noise_seed=None,
            dataset_source="good_dom",
        )

    monkeypatch.setattr(ls2._SingleConditionSourceStream, "read_artifact", fake_read)
    cfg = {
        "action": "train",
        "train": {"stage": "stage2"},
        "data": {
            "root": str(shard_dir),
            "index_root": str(tmp_path),
            "train_index": "good.jsonl",
            "test_index": "good.jsonl",
            "encoder_contract_path": str(contract_path),
            "pixel_frames": 158,
            "encoded_latents": 47,
            "train_target_latents": 47,
            "frame_sampling": "contiguous",
            "random_start": False,
            "seed": 42,
            "num_workers": 8,
            "av": {"enabled": True},
            "long": {
                "enabled": True,
                "allow_condition_only": True,
                "sources": [
                    {
                        "name": "bad",
                        "weight": 0.9,
                        "root": str(shard_dir),
                        "index_root": str(tmp_path),
                        "train_index": "bad.jsonl",
                        "test_index": "bad.jsonl",
                        "encoder_contract_path": str(contract_path),
                    },
                    {
                        "name": "good",
                        "weight": 0.1,
                        "root": str(shard_dir),
                        "index_root": str(tmp_path),
                        "train_index": "good.jsonl",
                        "test_index": "good.jsonl",
                        "encoder_contract_path": str(contract_path),
                    },
                ],
            },
        },
    }
    topo = Topology(raw_world_size=128, raw_rank=12, local_world_size=8, local_rank=4, sp_size=4)
    stream = ls2.H3LongStage2Stream(
        config=cfg,
        index_field="train_index",
        root=str(shard_dir),
        index=str(tmp_path / "good.jsonl"),
        topology=topo,
        seed=42,
        num_workers=8,
        encoder_contract_path=str(contract_path),
        fixed_validation=False,
    )
    try:
        for _ in range(10):
            assert stream.next().dataset_source == "good_dom"
    finally:
        stream.close()


def test_long_stage2_domain_magnitude_and_low_refresh_trajectories() -> None:
    import pytest
    import torch

    from solar.backends.minimax_h3.artifacts import H3CameraFilterError
    from solar.backends.minimax_h3.long_stage2 import (
        align_long_h3_camera,
        build_dynamic_palindrome_cameras,
        validate_long_stage2_config,
    )

    c2w = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(158, 1, 1)
    c2w[:, 2, 3] = torch.linspace(0.0, 65.0, 158)
    K = torch.tensor([[0.6, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32)
    tensors = {"camera_c2w": c2w, "camera_K": K}

    with pytest.raises(H3CameraFilterError):
        align_long_h3_camera(tensors, audit_latents=47, max_magnitude=20.0)

    views_65, k_65 = align_long_h3_camera(tensors, audit_latents=47, max_magnitude=80.0)
    assert views_65.shape == (47, 4, 4) and k_65.shape == (47, 3, 3)

    c2w_95 = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(158, 1, 1)
    c2w_95[:, 2, 3] = torch.linspace(0.0, 95.0, 158)
    with pytest.raises(H3CameraFilterError):
        align_long_h3_camera(
            {"camera_c2w": c2w_95, "camera_K": K}, audit_latents=47, max_magnitude=80.0
        )

    # Verify static_prob and slow_forward_prob produce finite, smooth, low-refresh trajectories
    src_views = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(1, 47, 1, 1)
    src_views[0, :, 2, 3] = -torch.linspace(0.0, 4.6, 47)
    src_k = K.view(1, 1, 3, 3).repeat(1, 47, 1, 1)

    v_static, _ = build_dynamic_palindrome_cameras(
        src_views,
        src_k,
        target_latents=282,
        palindrome_cfg={"enabled": True, "static_prob": 1.0, "slow_forward_prob": 0.0},
        deterministic=False,
        seed=7,
    )
    assert v_static.shape == (1, 282, 4, 4) and bool(torch.isfinite(v_static).all())
    # Last 200 frames must be completely static (zero velocity)
    tail_diffs = (v_static[0, 82:, :3, 3] - v_static[0, 81:-1, :3, 3]).norm(dim=-1)
    assert float(tail_diffs.max()) < 1e-6

    saw_z, saw_curve = False, False
    for s in range(20):
        v_slow, _ = build_dynamic_palindrome_cameras(
            src_views,
            src_k,
            target_latents=282,
            palindrome_cfg={"enabled": True, "static_prob": 0.0, "slow_forward_prob": 1.0},
            deterministic=False,
            seed=s,
        )
        assert v_slow.shape == (1, 282, 4, 4) and bool(torch.isfinite(v_slow).all())
        dz = v_slow[0, 1:, 2, 3] - v_slow[0, :-1, 2, 3]
        # Monotonic forward (w2c z non-increasing since c2w z increases monotonically)
        assert float(dz.max()) <= 1e-5
        end_dist = float(v_slow[0, -1, :3, 3].norm())
        if end_dist <= 2.05:
            saw_z = True
        elif end_dist > 3.0:
            saw_curve = True
    assert saw_z and saw_curve

    cfg = {
        "action": "train",
        "train": {"stage": "stage2", "gt_prefix_prob": 0.0},
        "data": {
            "av": {"enabled": True},
            "long": {
                "enabled": True,
                "allow_condition_only": True,
                "domain_camera_max_magnitude": {"omniworld": 80.0},
                "sources": [],
                "domain_weights": {},
                "palindrome": {
                    "enabled": True,
                    "physical_latents": 282,
                    "forward_turn_frame_range": [34, 46],
                    "return_turn_frame_range": [0, 8],
                    "full_origin_return_prob": 0.6,
                    "ease_window_range": [4, 10],
                    "static_prob": 0.05,
                    "slow_forward_prob": 0.05,
                },
            },
        },
    }
    assert validate_long_stage2_config(cfg) is True


def test_long_stage2_procedural_trajectories_and_ema_split_init(tmp_path: Path) -> None:
    import pytest
    import torch
    from safetensors.torch import save_file

    from solar.backends.minimax_h3.ema import H3ShardedEMA
    from solar.backends.minimax_h3.long_stage2 import (
        DEFAULT_PROCEDURAL_WEIGHTS,
        build_dynamic_palindrome_cameras,
        validate_long_stage2_config,
    )
    from solar.backends.minimax_h3.stage2_audio_weights import load_joint_sgf_weights
    from solar.backends.minimax_h3.torch_prope import _invert_se3

    K = torch.tensor([[0.6, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32)
    src_282_v = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(1, 282, 1, 1)
    src_282_v[0, :, 2, 3] = -torch.linspace(0.0, 25.0, 282)
    src_282_k = K.view(1, 1, 3, 3).repeat(1, 282, 1, 1)
    src_47_v = src_282_v[:, :47].clone()
    src_47_k = src_282_k[:, :47].clone()

    for mode in sorted(DEFAULT_PROCEDURAL_WEIGHTS):
        pal_cfg = {
            "enabled": True,
            "procedural_prob": 1.0,
            "procedural_weights": {mode: 1.0},
        }
        v_out, k_out = build_dynamic_palindrome_cameras(
            src_282_v,
            src_282_k,
            target_latents=282,
            palindrome_cfg=pal_cfg,
            deterministic=False,
            seed=123,
        )
        assert v_out.shape == (1, 282, 4, 4) and k_out.shape == (1, 282, 3, 3)
        assert bool(torch.isfinite(v_out).all()) and bool(torch.isfinite(k_out).all())
        assert torch.allclose(v_out[0, 0], torch.eye(4), atol=1e-6)
        c2w = _invert_se3(v_out[0].double())
        rot = c2w[:, :3, :3]
        orth_err = (
            (torch.matmul(rot.transpose(-1, -2), rot) - torch.eye(3, dtype=torch.float64))
            .abs()
            .max()
        )
        assert float(orth_err) < 1e-5, f"mode={mode} orth_err={orth_err}"
        assert float(torch.linalg.det(rot).min()) > 0.999
        pos = c2w[:, :3, 3]
        init_norm = float(torch.linalg.vector_norm(v_out[0, :47, :3, 3], dim=-1).max())
        assert init_norm <= 16.5, f"mode={mode} init_norm={init_norm}"
        step_d = torch.linalg.vector_norm(pos[1:] - pos[:-1], dim=-1)
        assert float(step_d.max()) < 1.2, f"mode={mode} max_step={float(step_d.max())}"
        if mode in {"far_zigzag_progress", "far_rise_explore", "far_bending_route"}:
            assert float(pos[-1, 2]) > 3.0, f"mode={mode} end_z={float(pos[-1, 2])}"
        elif mode == "rectangle_revisit":
            assert float(pos[:, :3].abs().max()) < 4.0
            assert float(step_d.sum()) > 5.0

    # Verify deterministic=True never overrides native 957f validation cameras
    v_det, k_det = build_dynamic_palindrome_cameras(
        src_282_v,
        src_282_k,
        target_latents=282,
        palindrome_cfg={"enabled": True, "procedural_prob": 1.0},
        deterministic=True,
        seed=99,
    )
    assert torch.equal(v_det, src_282_v) and torch.equal(k_det, src_282_k)

    # Verify ~30% rate across both 957f and 158f inputs
    for src_v, src_k in ((src_282_v, src_282_k), (src_47_v, src_47_k)):
        overridden = 0
        for s in range(100):
            v_mix, _ = build_dynamic_palindrome_cameras(
                src_v,
                src_k,
                target_latents=282,
                palindrome_cfg={"enabled": True, "procedural_prob": 0.30},
                deterministic=False,
                seed=s,
            )
            if src_v.shape[1] == 282 and not torch.allclose(v_mix, src_282_v, atol=1e-5):
                overridden += 1
        if src_v.shape[1] == 282:
            assert 18 <= overridden <= 45, f"expected ~30 overrides, got {overridden}"

    # Verify config validation for procedural_weights and checkpoint.initialization.ema
    base_cfg = load_config(LONG_CFG_PATH).mutable_copy()
    base_cfg["data"]["long"]["palindrome"]["procedural_prob"] = 0.30
    base_cfg["data"]["long"]["palindrome"]["procedural_weights"] = dict(DEFAULT_PROCEDURAL_WEIGHTS)
    base_cfg["checkpoint"]["ema"]["start_step"] = 0
    base_cfg["checkpoint"]["initialization"]["student"]["weight_source"] = "live"
    base_cfg["checkpoint"]["initialization"]["ema"] = {
        "path": "/path/to/checkpoints/stage2-audio",
        "stage": "stage2",
        "weight_source": "ema",
    }
    assert validate_long_stage2_config(base_cfg) is True
    validate_h3_config(base_cfg)

    bad_ema_cfg = copy.deepcopy(base_cfg)
    bad_ema_cfg["checkpoint"]["ema"]["start_step"] = 1
    with pytest.raises(ConfigurationError):
        validate_h3_config(bad_ema_cfg)

    bad_mode_cfg = copy.deepcopy(base_cfg)
    bad_mode_cfg["data"]["long"]["palindrome"]["procedural_weights"] = {"unknown_mode": 1.0}
    with pytest.raises(ConfigurationError):
        validate_long_stage2_config(bad_mode_cfg)

    # Verify separate PEFT live vs ema loading
    ckpt = tmp_path / "peft_step1200"
    ckpt.mkdir()
    (ckpt / "COMPLETE.json").write_text(json.dumps({"status": "complete", "step": 1200}))
    torch.save(
        {
            "global_step": 1200,
            "config": {
                "h3_runtime_contract": {
                    "model_family": "minimax_h3",
                    "stage": "stage2_sgf",
                    "pixel_frames": 158,
                    "encoded_latents": 47,
                    "target_latents": 47,
                    "target_height": 768,
                    "target_width": 1344,
                    "video_timestep_shift": 12.0,
                    "audio_timestep_shift": 3.0,
                    "keyframe_noise_aug": 0.999,
                    "camera_prope": {"relative_translation_transform": "logd4"},
                    "unified_audio": {"schema": "h3.unified-audio-sgf.v1"},
                }
            },
        },
        ckpt / "model.pt",
    )
    live_w = torch.full((4, 4), 1.25, dtype=torch.bfloat16)
    ema_w = torch.full((4, 4), 2.75, dtype=torch.bfloat16)
    save_file(
        {"transformer.blocks.0.attn.lora_A.default.weight": live_w},
        str(ckpt / "adapter_model.safetensors"),
    )
    save_file(
        {"transformer.blocks.0.attn.lora_A.default.weight": ema_w},
        str(ckpt / "adapter_model_ema.safetensors"),
    )

    class ToyMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros((4, 4), dtype=torch.bfloat16))

    mod = ToyMod()
    lora = SimpleNamespace(parameter_by_key={"transformer.blocks.0.attn.lora_A.weight": mod.w})
    cfg_load = copy.deepcopy(base_cfg)
    cfg_load["model"]["camera_translation_transform"] = "logd4"
    cfg_load["train"]["student_sink_video_latents"] = 0
    cfg_load["checkpoint"]["initialization"]["student"]["path"] = str(ckpt)
    cfg_load["checkpoint"]["initialization"]["ema"]["path"] = str(ckpt)

    id_stu = load_joint_sgf_weights(config=cfg_load, role="student", lora=lora)
    assert "stage2:live:step=1200" in id_stu
    assert torch.allclose(mod.w, live_w)

    backup = {k: v.detach().clone() for k, v in lora.parameter_by_key.items()}
    id_ema = load_joint_sgf_weights(config=cfg_load, role="ema", lora=lora)
    assert "stage2:ema:step=1200" in id_ema
    ema_obj = H3ShardedEMA(mod, decay=0.99, device="cpu")
    with torch.no_grad():
        for k, v in lora.parameter_by_key.items():
            v.copy_(backup[k])

    assert torch.allclose(mod.w, live_w)
    assert torch.allclose(ema_obj.shadow["w"], ema_w.float())
    ema_obj.update(mod)
    expected = 0.99 * ema_w.float() + 0.01 * live_w.float()
    assert torch.allclose(ema_obj.shadow["w"], expected, atol=1e-4)
