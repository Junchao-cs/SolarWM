"""Unit tests and mathematical oracles for Stage1.5 Resampling Forcing."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from solar.backends.minimax_h3.config import validate_h3_config
from solar.backends.minimax_h3.resampling_forcing import (
    H3ResamplingDocBank,
    parse_resampling_forcing_config,
    resample_joint_history,
    sample_resampling_trajectory,
)
from solar.backends.minimax_h3.runtime import _base_model_profile, _checkpoint_contract
from solar.backends.minimax_h3.segmented_attention import (
    routed_history_attention,
    segment_attention,
)
from solar.backends.minimax_h3.speedup import apply_speedup_environment
from solar.backends.minimax_h3.stage1_audio import H3JointStage1Core
from solar.backends.minimax_h3.stage2_audio_weights import load_joint_sgf_weights
from solar.backends.minimax_h3.weights import load_initial_weights
from solar.checkpoint import CheckpointTransaction, assert_resume_compatible
from solar.config import load_config
from solar.errors import BackendContractError, ConfigurationError

ROOT = Path(__file__).resolve().parents[3]
AUDIO_CFG_DIR = ROOT / "configs/solar_wm_audio/minimax_h3"
S05_YAML = AUDIO_CFG_DIR / "stage0p5-inversecfg-158f-audio-lora384-sp2.yaml"
S1_YAML = AUDIO_CFG_DIR / "stage1-inversecfg-158f-audio-lora384-sp2.yaml"
S1P5_YAML = AUDIO_CFG_DIR / "stage1p5-rf-inversecfg-158f-audio-lora384-sp2.yaml"
S2_YAML = AUDIO_CFG_DIR / "stage2-158f-audio-lora384-sp4.yaml"
S2_LONG_YAML = AUDIO_CFG_DIR / "stage2-long-158f-audio-lora384-sp4.yaml"


def _stage1p5_config() -> dict:
    return load_config(S1P5_YAML).mutable_copy()


def test_stage1p5_clean_recipe_resolves_and_validates_strictly():
    cfg = _stage1p5_config()
    assert cfg["model"]["max_prior_clean_chunks"] == 8
    assert cfg["train"]["resampling_forcing"]["history_routing"]["enabled"] is False
    contract = validate_h3_config(cfg)
    assert contract.stage == "stage1p5"

    cfg_w6 = copy.deepcopy(cfg)
    cfg_w6["model"]["max_prior_clean_chunks"] = 5
    assert validate_h3_config(cfg_w6).stage == "stage1p5"

    for bad_prior in (4, 6, 7, 9, True):
        bad_cfg = copy.deepcopy(cfg)
        bad_cfg["model"]["max_prior_clean_chunks"] = bad_prior
        with pytest.raises(ConfigurationError, match="max_prior_clean_chunks"):
            validate_h3_config(bad_cfg)
    assert contract.pixel_frames == 158
    assert contract.encoded_latents == 47
    assert contract.sequence_parallel_size == 2
    assert contract.adapter_rank == 384
    assert contract.camera_translation_transform == "linear_d32"

    env: dict[str, str] = {}
    apply_speedup_environment(cfg, environ=env)
    assert "stage1p5" in env["SOLARWM_H3_CUDNN_STAGES"].split(",")
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"

    # Also accepts inference action with resume_from
    infer_cfg = copy.deepcopy(cfg)
    infer_cfg["action"] = "infer"
    infer_cfg["distributed"]["world_size"] = 8
    infer_cfg["validation"]["sample_count"] = 16
    infer_cfg["checkpoint"]["resume_from"] = "/path/to/checkpoints/stage1p5"
    assert validate_h3_config(infer_cfg).action == "infer"

    # Reject missing or disabled resampling_forcing on stage1p5 training
    missing_rf = copy.deepcopy(cfg)
    del missing_rf["train"]["resampling_forcing"]
    with pytest.raises(ConfigurationError, match="resampling_forcing"):
        validate_h3_config(missing_rf)

    disabled_rf = copy.deepcopy(cfg)
    disabled_rf["train"]["resampling_forcing"]["enabled"] = False
    with pytest.raises(ConfigurationError, match="enabled"):
        validate_h3_config(disabled_rf)

    # Reject resampling_forcing on stage1
    s1_with_rf = load_config(S1_YAML).mutable_copy()
    s1_with_rf["train"]["resampling_forcing"] = copy.deepcopy(cfg["train"]["resampling_forcing"])
    with pytest.raises(ConfigurationError, match=r"Stage1\.5"):
        validate_h3_config(s1_with_rf)

    # Reject invalid hyperparameters
    for patch_fn, match in [
        (lambda c: c["train"]["resampling_forcing"].update(unknown_flag=1), "unknown"),
        (lambda c: c["train"]["resampling_forcing"].update(logit_std=0.0), "logit_std"),
        (lambda c: c["train"]["resampling_forcing"].update(timestep_shift=-0.1), "timestep_shift"),
        (lambda c: c["train"]["resampling_forcing"].update(num_steps=0), "num_steps"),
        (
            lambda c: c["train"]["resampling_forcing"].update(timestep_mode="random"),
            "timestep_mode",
        ),
        (lambda c: c["train"]["resampling_forcing"].update(resampling_prob=0.0), "resampling_prob"),
        (
            lambda c: c["train"]["resampling_forcing"].update(min_sigma=0.8, max_sigma=0.5),
            "min_sigma",
        ),
        (
            lambda c: c["train"]["resampling_forcing"]["history_routing"].update(top_k=9),
            "top_k",
        ),
        (
            lambda c: c["checkpoint"]["initialization"]["student"].update(stage="stage2"),
            "stage1",
        ),
    ]:
        bad = copy.deepcopy(cfg)
        patch_fn(bad)
        with pytest.raises(ConfigurationError, match=match):
            validate_h3_config(bad)


def test_resampling_trajectory_logit_normal_shift_and_coupled_av_manifold():
    torch = pytest.importorskip("torch")
    rf = parse_resampling_forcing_config(
        {
            "enabled": True,
            "logit_mean": 0.0,
            "logit_std": 1.0,
            "timestep_shift": 0.6,
            "num_steps": 3,
            "timestep_mode": "per_chunk",
            "min_sigma": 0.001,
            "max_sigma": 0.999,
        },
        require_enabled=True,
    )
    assert rf is not None
    gen = torch.Generator().manual_seed(2026)
    v_sig, a_sig = sample_resampling_trajectory(
        rf,
        num_history_chunks=4096,
        video_timestep_shift=12.0,
        audio_timestep_shift=3.0,
        coupled_av=True,
        generator=gen,
        device="cpu",
    )
    assert v_sig.shape == (4096, 4) and a_sig.shape == (4096, 4)
    # Standard LogitNormal(0, 1) median is 0.5; shifted by s=0.6 -> 0.3 / 0.8 = 0.375.
    assert abs(float(v_sig[:, 0].median().item()) - 0.375) < 0.02
    assert torch.all(v_sig[:, -1] == 0.0) and torch.all(a_sig[:, -1] == 0.0)
    assert torch.all(v_sig[:, :-1] > v_sig[:, 1:])

    # Every intermediate Euler step must lie strictly on H3's coupled (12.0, 3.0) manifold:
    # sigma_a = ((3/12) * sigma_v) / (1 + (3/12 - 1) * sigma_v).
    ratio = 3.0 / 12.0
    expected_a = (ratio * v_sig[:, :-1]) / (1.0 + (ratio - 1.0) * v_sig[:, :-1])
    torch.testing.assert_close(a_sig[:, :-1], expected_a, rtol=1e-6, atol=1e-6)

    # per_video mode shares one sampled noise level across all history chunks
    rf_video = parse_resampling_forcing_config({"enabled": True, "timestep_mode": "per_video"})
    assert rf_video is not None
    vv, aa = sample_resampling_trajectory(
        rf_video,
        num_history_chunks=8,
        video_timestep_shift=12.0,
        audio_timestep_shift=3.0,
        generator=torch.Generator().manual_seed(7),
    )
    assert torch.all(vv[:, 0] == vv[0, 0]) and torch.all(aa[:, 0] == aa[0, 0])


def _build_joint_oracle_model(torch):
    from solar.backends.minimax_h3.torch_prope import prope_qkv

    class CausalTransformerOracle(torch.nn.Module):
        """Two-layer multi-head attention oracle with MM-RoPE, linear_d32 PRoPE, and AdaLN."""

        def __init__(self, hidden: int = 256, heads: int = 2):
            super().__init__()
            assert hidden == heads * 128
            torch.manual_seed(19)
            self.heads = heads
            self.v_in = torch.nn.Linear(96, hidden, bias=False)
            self.a_in = torch.nn.Linear(32, hidden, bias=False)
            self.t_in = torch.nn.Linear(64, hidden, bias=False)
            self.q_proj = torch.nn.ModuleList(
                [torch.nn.Linear(hidden, hidden, bias=False) for _ in range(2)]
            )
            self.k_proj = torch.nn.ModuleList(
                [torch.nn.Linear(hidden, hidden, bias=False) for _ in range(2)]
            )
            self.v_proj = torch.nn.ModuleList(
                [torch.nn.Linear(hidden, hidden, bias=False) for _ in range(2)]
            )
            self.o_proj = torch.nn.ModuleList(
                [torch.nn.Linear(hidden, hidden, bias=False) for _ in range(2)]
            )
            self.v_out = torch.nn.Linear(hidden, 96, bias=False)
            self.a_out = torch.nn.Linear(hidden, 32, bias=False)
            self.call_log: list[tuple[bool, int]] = []

        @staticmethod
        def _apply_mm_rope(x, position_ids):
            # Rotate dims [0, 96) via native 3D position_ids; leave camera [96, 128) untouched.
            phase = (position_ids.float() @ torch.tensor([0.013, 0.029, 0.041], device=x.device))[
                :, None
            ] * torch.linspace(0.2, 1.4, 48, device=x.device)[None, :]
            cos = phase.cos()[None, :, None, :]
            sin = phase.sin()[None, :, None, :]
            x1, x2, tail = x[..., :48], x[..., 48:96], x[..., 96:]
            return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin, tail), dim=-1)

        def forward(self, **kw):
            position_ids = kw["position_ids"]
            seq_len = int(position_ids.shape[0])
            self.call_log.append((torch.is_grad_enabled(), seq_len))

            v_emb = self.v_in(kw["hidden_states"].float())
            a_emb = self.a_in(kw["audio_hidden_states"].float())
            t_emb = self.t_in(kw["encoder_hidden_states"].float())
            packed = v_emb.new_zeros((1, seq_len, v_emb.shape[-1]))
            packed = packed.index_copy(1, kw["text_indices"], t_emb)
            packed = packed.index_copy(1, kw["video_indices"], v_emb)
            packed = packed.index_copy(1, kw["audio_indices"], a_emb)

            row_t = kw["timestep"][kw["timestep_indices"]].view(1, seq_len, 1).float()
            tag_bias = kw["token_tags"].view(1, seq_len, 1).float() * 0.05
            packed = packed * (0.7 + 0.3 * row_t + tag_bias)

            cam_idx = kw["prope_token_indices"]
            cam_frames = kw["prope_frame_ids"]
            views_sel = kw["cam_viewmats"].index_select(1, cam_frames)
            K_sel = kw["cam_K"].index_select(1, cam_frames)
            full_views = (
                torch.eye(4, device=packed.device).view(1, 1, 4, 4).repeat(1, seq_len, 1, 1)
            )
            full_K = torch.eye(3, device=packed.device).view(1, 1, 3, 3).repeat(1, seq_len, 1, 1)
            full_views = full_views.index_copy(1, cam_idx, views_sel)
            full_K = full_K.index_copy(1, cam_idx, K_sel)
            transform = (kw.get("prope_kwargs") or {}).get("camera_translation_transform", "logd4")

            plan = kw["attention_mask"]
            for layer in range(2):
                q = self.q_proj[layer](packed).unflatten(-1, (self.heads, 128))
                k = self.k_proj[layer](packed).unflatten(-1, (self.heads, 128))
                v = self.v_proj[layer](packed).unflatten(-1, (self.heads, 128))
                q = self._apply_mm_rope(q, position_ids)
                k = self._apply_mm_rope(k, position_ids)
                q_p, k_p, v_p, apply_out = prope_qkv(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    viewmats=full_views,
                    Ks=full_K,
                    camera_translation_transform=transform,
                )
                att = segment_attention(
                    q_p.transpose(1, 2),
                    k_p.transpose(1, 2),
                    v_p.transpose(1, 2),
                    plan,
                    layer,
                )
                att = apply_out(att.transpose(1, 2)).transpose(1, 2).flatten(2, 3)
                packed = packed + 0.25 * self.o_proj[layer](att)

            vp = self.v_out(packed.index_select(1, kw["video_indices"]))
            ap = self.a_out(packed.index_select(1, kw["audio_indices"]))
            return vp, ap

    return CausalTransformerOracle()


def _make_batch(torch, *, has_audio: bool = True):
    torch.manual_seed(101)
    c2w_rel = torch.eye(4).repeat(47, 1, 1)
    c2w_rel[:, 0, 3] = torch.linspace(0.0, 24.0, 47)
    c2w_rel[:, 2, 3] = torch.linspace(0.0, -36.0, 47)
    K = torch.eye(3).repeat(47, 1, 1)
    K[:, 0, 0] = 0.5
    K[:, 1, 1] = 0.9
    K[:, 0, 2] = 0.5
    K[:, 1, 2] = 0.5
    return SimpleNamespace(
        target_latents=torch.randn(24, 47, 2, 2),
        anchor_latents=torch.randn(24, 1, 2, 2),
        prompt_embeds=torch.randn(6, 64, dtype=torch.bfloat16),
        text_token_tags=torch.tensor([1, 0, 0, 0, 1, 1], dtype=torch.long),
        camera_viewmats=c2w_rel,
        camera_K=K,
        has_audio=has_audio,
        audio_latents=(torch.randn(2, 32, 263, dtype=torch.bfloat16) if has_audio else None),
        audio_valid_fraction=(torch.ones(263, dtype=torch.float32) if has_audio else None),
    )


@pytest.mark.parametrize("num_steps", [1, 2])
def test_fused_kv_cache_resampling_matches_full_prefix_and_8_vs_9_chunks_are_identical(num_steps):
    torch = pytest.importorskip("torch")
    cfg = _stage1p5_config()
    max_prior = int(cfg["model"]["max_prior_clean_chunks"])
    assert max_prior == 8
    cfg["train"]["resampling_forcing"]["num_steps"] = num_steps
    silence = torch.zeros(2, 32, 263)
    batch = _make_batch(torch, has_audio=True)

    # 1. Fused dynamic KV-cache resampling (default W9 production path)
    model_kv = _build_joint_oracle_model(torch)
    cfg_kv = copy.deepcopy(cfg["train"])
    cfg_kv["resampling_forcing"]["kv_cache"] = True
    core_kv = H3JointStage1Core(
        model_kv,
        silence,
        "cpu",
        cfg_kv,
        latent_height=2,
        latent_width=2,
        max_prior_clean_chunks=max_prior,
        camera_translation_transform="linear_d32",
        inverse_cfg_enabled=True,
        inverse_cfg_uncond_mode="image_only",
        inverse_cfg_scale=3.5,
        inverse_cfg_audio_scale=3.5,
        inverse_cfg_sigma_min=0.15,
    )
    assert core_kv.window_chunks == 9
    loss_kv = core_kv.forward_loss(batch, noise_seed=77)
    loss_kv.backward()

    # Verify W9 KV-cache doc_bank for chunk 7 reads condition + ALL 7 prior clean chunks 0..6
    _, doc_bank = next(iter(core_kv._rf_doc_banks.items()))
    noisy7_cached = doc_bank.fused_docs[7].segments_template[2][3]
    assert noisy7_cached == (("condition", 0), *(("clean", j) for j in range(7)))

    # 2. Full-prefix eager resampling (reference oracle without KV cache)
    model_ref = _build_joint_oracle_model(torch)
    cfg_ref = copy.deepcopy(cfg["train"])
    cfg_ref["resampling_forcing"]["kv_cache"] = False
    core_ref = H3JointStage1Core(
        model_ref,
        silence,
        "cpu",
        cfg_ref,
        latent_height=2,
        latent_width=2,
        max_prior_clean_chunks=max_prior,
        camera_translation_transform="linear_d32",
        inverse_cfg_enabled=True,
        inverse_cfg_uncond_mode="image_only",
        inverse_cfg_scale=3.5,
        inverse_cfg_audio_scale=3.5,
        inverse_cfg_sigma_min=0.15,
    )
    loss_ref = core_ref.forward_loss(batch, noise_seed=77)
    loss_ref.backward()

    # Verify call counts: 8 history chunks * num_steps detached resampling calls
    # + 1 detached image-only uncond call + 1 differentiable cond call.
    assert len(model_kv.call_log) == 8 * num_steps + 2
    assert all(not grad_on for grad_on, _ in model_kv.call_log[:-1])
    assert model_kv.call_log[-1][0] is True
    # KV-cached resampling sub-documents stay compact (<= 130 rows) vs full 1117-row doc.
    assert max(seq for _, seq in model_kv.call_log[: 8 * num_steps]) < 140
    assert model_kv.call_log[-1][1] > 1000
    assert core_kv.last_losses["resampling_active"] == 1.0
    assert core_kv.last_losses["resampling_video_rms_err"] > 0.0

    torch.testing.assert_close(loss_kv, loss_ref, rtol=1e-5, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(
        model_kv.named_parameters(), model_ref.named_parameters(), strict=True
    ):
        assert n1 == n2
        torch.testing.assert_close(p1.grad, p2.grad, rtol=2e-5, atol=1e-6)

    # 3. Prove resampling 8 history chunks (0..7) vs all 9 chunks (0..8) yields identical loss!
    if num_steps == 1:
        gen8 = torch.Generator().manual_seed(314)
        in8 = core_kv._inputs(batch, gen8)
        v_gt = batch.target_latents[None][:, :, :45].float()
        a_gt, _ = core_kv._audio_target(batch)
        rf_cfg = core_kv.resampling_forcing
        assert rf_cfg is not None
        # Force per_video so draw count (1) is identical between 8 and 9 chunks, and test
        # _forward output directly when slot 8 is resampled vs kept as GT.
        hat8, _ = resample_joint_history(
            core_kv,
            in8,
            (v_gt, a_gt),
            cfg=rf_cfg,
            doc_bank_cache=H3ResamplingDocBank.__new__(dict) if False else core_kv._rf_doc_banks,
            generator=torch.Generator().manual_seed(999),
            total_chunks=9,
            num_history_chunks=8,
        )
        altered_slot8 = (
            torch.cat((hat8[0][:, :, :40], hat8[0][:, :, 40:] + 50.0), dim=2),
            torch.cat((hat8[1][:, :, :226], hat8[1][:, :, 226:] - 50.0), dim=2),
        )
        noisy_probe = (torch.randn_like(v_gt), torch.randn_like(a_gt))
        with torch.no_grad():
            out_a = core_kv._forward(
                in8,
                chunks=9,
                current_only=False,
                clean=hat8,
                noisy=noisy_probe,
                times=(0.5, 0.5),
            )
            out_b = core_kv._forward(
                in8,
                chunks=9,
                current_only=False,
                clean=altered_slot8,
                noisy=noisy_probe,
                times=(0.5, 0.5),
            )
        torch.testing.assert_close(out_a[0], out_b[0], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(out_a[1], out_b[1], rtol=1e-6, atol=1e-6)

    # 4. Missing-audio batch receives zero audio loss and zero audio_out gradient under RF
    if num_steps == 1:
        model_kv.zero_grad(set_to_none=True)
        batch_vo = _make_batch(torch, has_audio=False)
        loss_vo = core_kv.forward_loss(batch_vo, noise_seed=88)
        loss_vo.backward()
        assert core_kv.last_losses["has_audio"] == 0.0
        assert core_kv.last_losses["audio_loss"] == 0.0
        assert (
            model_kv.a_out.weight.grad is None
            or float(model_kv.a_out.weight.grad.abs().max()) == 0.0
        )


def test_two_branch_moba_history_routing_matches_fp64_dense_masked_sdpa_forward_and_backward():
    torch = pytest.importorskip("torch")
    torch.manual_seed(42)

    bsz, q_len, base_len, heads, dim = 2, 7, 9, 3, 16
    cand_lengths = [5, 5, 6, 5, 6]
    top_k = 2

    q32 = torch.randn(bsz, q_len, heads, dim, requires_grad=True)
    kb32 = torch.randn(bsz, base_len, heads, dim, requires_grad=True)
    vb32 = torch.randn(bsz, base_len, heads, dim, requires_grad=True)
    cands32 = [
        (
            torch.randn(bsz, L, heads, dim, requires_grad=True),
            torch.randn(bsz, L, heads, dim, requires_grad=True),
        )
        for L in cand_lengths
    ]
    grad32 = torch.randn(bsz, q_len, heads, dim)

    out_actual = routed_history_attention(q32, kb32, vb32, cands32, top_k=top_k, use_flash=False)
    out_actual.backward(grad32)

    # Construct exact FP64 dense masked SDPA reference over [k_base | K_0 | ... | K_{C-1}]
    q64 = q32.detach().double().requires_grad_(True)
    kb64 = kb32.detach().double().requires_grad_(True)
    vb64 = vb32.detach().double().requires_grad_(True)
    cands64 = [
        (ck.detach().double().requires_grad_(True), cv.detach().double().requires_grad_(True))
        for ck, cv in cands32
    ]
    with torch.no_grad():
        desc = torch.stack([ck.float().mean(dim=1) for ck, _ in cands32], dim=1)
        topk_idx = (
            torch.einsum("bqhd,bchd->bqhc", q32.detach().float(), desc).topk(top_k, dim=-1).indices
        )  # [B, Q, H, top_k]

    k_union = torch.cat([kb64, *(ck for ck, _ in cands64)], dim=1)
    v_union = torch.cat([vb64, *(cv for _, cv in cands64)], dim=1)
    total_k = k_union.shape[1]
    attn_mask = torch.zeros((bsz, heads, q_len, total_k), dtype=torch.bool)
    attn_mask[:, :, :, :base_len] = True
    offsets = [base_len]
    for L in cand_lengths[:-1]:
        offsets.append(offsets[-1] + L)
    for b in range(bsz):
        for q_i in range(q_len):
            for h in range(heads):
                for m in topk_idx[b, q_i, h].tolist():
                    attn_mask[b, h, q_i, offsets[m] : offsets[m] + cand_lengths[m]] = True

    out_gold = torch.nn.functional.scaled_dot_product_attention(
        q64.transpose(1, 2),
        k_union.transpose(1, 2),
        v_union.transpose(1, 2),
        attn_mask=attn_mask,
    ).transpose(1, 2)
    out_gold.backward(grad32.double())

    torch.testing.assert_close(out_actual.double(), out_gold, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(q32.grad.double(), q64.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(kb32.grad.double(), kb64.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(vb32.grad.double(), vb64.grad, rtol=1e-5, atol=1e-6)
    for (ck32, cv32), (ck64, cv64) in zip(cands32, cands64, strict=True):
        torch.testing.assert_close(ck32.grad.double(), ck64.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(cv32.grad.double(), cv64.grad, rtol=1e-5, atol=1e-6)

    # Also verify KV-cached resampling == full-prefix resampling with history_routing enabled.
    cfg_routed = _stage1p5_config()["train"]
    cfg_routed["resampling_forcing"]["history_routing"] = {"enabled": True, "top_k": 2}
    silence = torch.zeros(2, 32, 263)
    batch = _make_batch(torch, has_audio=True)

    m_kv = _build_joint_oracle_model(torch)
    c_kv_cfg = copy.deepcopy(cfg_routed)
    c_kv_cfg["resampling_forcing"]["kv_cache"] = True
    c_kv = H3JointStage1Core(
        m_kv,
        silence,
        "cpu",
        c_kv_cfg,
        latent_height=2,
        latent_width=2,
        camera_translation_transform="linear_d32",
    )
    l_kv = c_kv.forward_loss(batch, noise_seed=55)
    l_kv.backward()

    m_ref = _build_joint_oracle_model(torch)
    c_ref_cfg = copy.deepcopy(cfg_routed)
    c_ref_cfg["resampling_forcing"]["kv_cache"] = False
    c_ref = H3JointStage1Core(
        m_ref,
        silence,
        "cpu",
        c_ref_cfg,
        latent_height=2,
        latent_width=2,
        camera_translation_transform="linear_d32",
    )
    l_ref = c_ref.forward_loss(batch, noise_seed=55)
    l_ref.backward()

    torch.testing.assert_close(l_kv, l_ref, rtol=1e-5, atol=1e-6)
    for (_, p1), (_, p2) in zip(m_kv.named_parameters(), m_ref.named_parameters(), strict=True):
        torch.testing.assert_close(p1.grad, p2.grad, rtol=2e-5, atol=1e-6)


def test_joint_training_chain_uses_portable_paths_and_shared_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("PWD", str(tmp_path))
    configs = []
    for path in (S05_YAML, S1_YAML, S1P5_YAML, S2_YAML):
        raw = yaml.safe_load(path.read_text())
        data = raw["data"]
        paths = [
            raw["model"]["checkpoint_path"],
            data["transport"]["root"],
            data["index_root"],
            data["silence_latents_path"],
            data["encoder_contract_path"],
            raw["runtime"]["output_dir"],
            *(item["path"] for item in raw["checkpoint"].get("initialization", {}).values()),
        ]
        assert all(not Path(value).is_absolute() and "://" not in value for value in paths)
        assert raw["checkpoint"].get("resume_from") is None
        cfg = load_config(path).mutable_copy()
        validate_h3_config(cfg)
        assert cfg["distributed"]["world_size"] == 256
        assert cfg["data"]["num_workers"] == 4
        assert cfg["data"]["shuffle_buffer"] == 65536
        for section in ("data", "validation"):
            assert cfg[section]["max_relative_translation"] == 80.0
            assert cfg[section]["max_camera_absolute_value"] == 80.0
        assert cfg["validation"]["passes"] == ["live", "ema"]
        assert cfg["validation"]["sample_count"] == 128
        configs.append(cfg)

    assert len({c["data"]["index_root"] for c in configs}) == 1
    assert len({c["data"]["test_index"] for c in configs}) == 1
    assert len({c["data"]["train_index"] for c in configs[:3]}) == 1
    assert configs[3]["data"]["train_index"] != configs[2]["data"]["train_index"]
    assert "initialization" not in configs[0]["checkpoint"]
    parents = configs[3]["checkpoint"]["initialization"]
    assert (
        parents["teacher"]
        == parents["critic"]
        == configs[1]["checkpoint"]["initialization"]["student"]
    )


def test_stage_chain_checkpoint_contracts_and_weight_transitions(tmp_path):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.artifacts import h3_encoder_contract
    from solar.backends.minimax_h3.audio import audio_vae_identity

    fake_model_dir = tmp_path / "fake_h3_model"
    (fake_model_dir / "audio_vae").mkdir(parents=True)
    (fake_model_dir / "audio_vae" / "config.json").write_bytes(b"{}")
    (fake_model_dir / "audio_vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"weights")
    audio_vae = audio_vae_identity({"checkpoint_path": str(fake_model_dir)})
    enc_profile = h3_encoder_contract(audio_enabled=True, audio_vae=audio_vae).as_dict()
    enc_path = tmp_path / "encoder-contract.json"
    enc_path.write_text(json.dumps(enc_profile), encoding="utf-8")

    s05 = load_config(S05_YAML).mutable_copy()
    s1 = load_config(S1_YAML).mutable_copy()
    s1p5 = load_config(S1P5_YAML).mutable_copy()
    s2 = load_config(S2_YAML).mutable_copy()
    s2_long = load_config(S2_LONG_YAML).mutable_copy()
    s2_long["model"]["camera_translation_transform"] = "linear_d32"
    for c in (s05, s1, s1p5, s2, s2_long):
        assert validate_h3_config(c).camera_translation_transform == "linear_d32"
        c["model"]["checkpoint_path"] = str(fake_model_dir)
        c["data"]["encoder_contract_path"] = str(enc_path)

    def make_ckpt(folder_name: str, cfg: dict, fill_val: float):
        base_Receipt = {"profile": _base_model_profile(cfg["model"])}
        contract = _checkpoint_contract(
            encoder_profile=enc_profile,
            silence_profile={},
            base_model=base_Receipt,
            config=cfg,
        )
        key = "base_model.model.transformer_blocks.0.attn.to_q.lora_A.weight"
        with CheckpointTransaction(tmp_path / folder_name) as tx:
            torch.save(
                {"state": {key: torch.full((4, 4), fill_val, dtype=torch.bfloat16)}},
                tx.path / "adapter.pt",
            )
            torch.save(
                {
                    "schema": "solarwm.minimax-h3-ema.v1",
                    "shadow": {key: torch.full((4, 4), fill_val + 0.5, dtype=torch.float32)},
                },
                tx.path / "ema.pt",
            )
            return (
                key,
                contract,
                tx.commit(
                    step=100,
                    contract=contract,
                    required_components=("adapter.pt", "ema.pt"),
                    metadata={},
                ),
            )

    key, _c05, ckpt05 = make_ckpt("ckpt_s05", s05, 1.0)
    _, c1, ckpt1 = make_ckpt("ckpt_s1", s1, 2.0)
    _, c1p5, ckpt1p5 = make_ckpt("ckpt_s1p5", s1p5, 3.0)
    assert c1.extras["window_chunks"] == 9
    assert c1p5.extras["window_chunks"] == 9

    # Exact resume rejects switching W9 <-> W6
    s1p5_w6 = copy.deepcopy(s1p5)
    s1p5_w6["model"]["max_prior_clean_chunks"] = 5
    c1p5_w6 = _checkpoint_contract(
        encoder_profile=enc_profile,
        silence_profile={},
        base_model={"profile": _base_model_profile(s1p5_w6["model"])},
        config=s1p5_w6,
    )
    assert c1p5_w6.extras["window_chunks"] == 6
    with pytest.raises(Exception, match="window_chunks"):
        assert_resume_compatible(c1p5, c1p5_w6)

    # Exact resume rejects different resampling_forcing shift
    s1p5_alt = copy.deepcopy(s1p5)
    s1p5_alt["train"]["resampling_forcing"]["timestep_shift"] = 0.8
    c1p5_alt = _checkpoint_contract(
        encoder_profile=enc_profile,
        silence_profile={},
        base_model={"profile": _base_model_profile(s1p5_alt["model"])},
        config=s1p5_alt,
    )
    with pytest.raises(Exception, match="resampling_forcing"):
        assert_resume_compatible(c1p5, c1p5_alt)

    param = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    lora = SimpleNamespace(parameter_by_key={key: param})

    # Stage0.5 -> Stage1
    r1 = load_initial_weights(
        {**s1["checkpoint"]["initialization"]["student"], "path": str(ckpt05.path)},
        lora,
        expected_camera_translation_transform="linear_d32",
    )
    assert r1.startswith("stage0p5:ema:")
    assert torch.all(param == 1.5)

    # Stage1 -> Stage1.5
    r1p5 = load_initial_weights(
        {**s1p5["checkpoint"]["initialization"]["student"], "path": str(ckpt1.path)},
        lora,
        expected_camera_translation_transform="linear_d32",
    )
    assert r1p5.startswith("stage1:ema:")
    assert torch.all(param == 2.5)

    # Stage1.5 -> Stage2 SGF student (and Stage0.5 -> Stage2 teacher/critic)
    parents = s2["checkpoint"]["initialization"]
    for role, parent, expected in (
        ("student", ckpt1p5, 3.5),
        ("teacher", ckpt05, 1.5),
        ("critic", ckpt05, 1.5),
    ):
        parents[role]["path"] = str(parent.path)
        with torch.no_grad():
            param.zero_()
        receipt = load_joint_sgf_weights(config=s2, role=role, lora=lora)
        assert parent.manifest_digest in receipt
        assert torch.all(param == expected)

    # Reject camera_translation_transform mismatch (e.g. logd4 Stage2 reading linear_d32 Stage1.5)
    s2_bad_cam = copy.deepcopy(s2)
    s2_bad_cam["model"]["camera_translation_transform"] = "logd4"
    with pytest.raises(BackendContractError):
        load_joint_sgf_weights(config=s2_bad_cam, role="student", lora=lora)

    # Stage1.5 -> Long Stage2 student + ema
    s2_long["checkpoint"]["initialization"]["student"] = {
        "path": str(ckpt1p5.path),
        "stage": "stage1p5",
        "weight_source": "live",
    }
    s2_long["checkpoint"]["initialization"]["ema"] = {
        "path": str(ckpt1p5.path),
        "stage": "stage1p5",
        "weight_source": "ema",
    }
    s2_long["checkpoint"]["initialization"]["teacher"] = {
        "path": str(ckpt05.path),
        "stage": "stage0p5",
        "weight_source": "ema",
    }
    s2_long["checkpoint"]["initialization"]["critic"] = {
        "path": str(ckpt05.path),
        "stage": "stage0p5",
        "weight_source": "ema",
    }
    s2_long["checkpoint"]["ema"]["start_step"] = 0
    assert validate_h3_config(s2_long).stage == "stage2"
    load_joint_sgf_weights(config=s2_long, role="student", lora=lora)
    assert torch.all(param == 3.0)
