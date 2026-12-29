"""Parity checks for training optimizations."""

from __future__ import annotations

import copy
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils._python_dispatch import TorchDispatchMode

from solar.backends.solar_video.data.contracts import PreencodedSample
from solar.backends.solar_video.distributed.fsdp import (
    apply_block_activation_checkpointing,
    wrap_fsdp,
)
from solar.backends.solar_video.distributed.sp import (
    A2A_COUNTERS,
    configure_fast_all_to_all,
    init_sequence_parallel,
    reset_sequence_parallel,
    sequence_all_to_all,
    sp_state,
)
from solar.backends.solar_video.modeling import fused_ops
from solar.backends.solar_video.modeling.cfg_adapter import (
    attach_auxiliary_lora,
    convert_auxiliary_lora_weights,
)
from solar.backends.solar_video.modeling.layout import (
    build_bidirectional_layout,
    build_row_timesteps,
)
from solar.backends.solar_video.modeling.lora import (
    FAST_LORA_COUNTERS,
    canonical_lora_key,
    configure_fast_lora,
    inject_lora,
)
from solar.backends.solar_video.modeling.segmented_attention import (
    REUSE_COUNTERS,
    configure_segmented_attention,
)
from solar.backends.solar_video.modeling.speedup import (
    DEFAULT_NO_AC_BLOCKS,
    DEFAULT_SAVED_ATTENTION_BLOCKS,
    apply_speedup_environment,
    resolve_ac_block_counts,
    resolve_speedup_settings,
    speedup_enabled,
)
from solar.backends.solar_video.modeling.transformer import (
    build_synthetic_minimax_h3_model,
    configure_transformer_speedups,
)
from solar.backends.solar_video.training.optim import (
    FOREACH_COUNTERS,
    FP32MasterAdamW,
)
from solar.backends.solar_video.training.stage1 import Stage1Core

REPO_ROOT = Path(__file__).resolve().parents[2]


class _OpCounterMode(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.counts: dict[str, int] = {}

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[Any, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        name = str(func)
        self.counts[name] = self.counts.get(name, 0) + 1
        return func(*args, **(kwargs or {}))


def _make_sample(
    *,
    num_latents: int = 47,
    audio_steps: int = 263,
    height: int = 4,
    width: int = 4,
    text_dim: int = 32,
) -> PreencodedSample:
    gen = torch.Generator().manual_seed(123)
    return PreencodedSample(
        sample_id="speedup_sample_000",
        anchor_latents=torch.randn((24, 1, height, width), generator=gen, dtype=torch.float32),
        target_latents=torch.randn(
            (24, num_latents, height, width), generator=gen, dtype=torch.float32
        ),
        prompt_embeds=torch.randn((6, text_dim), generator=gen, dtype=torch.bfloat16),
        text_token_tags=torch.tensor([1, 0, 0, 1, 1, 1], dtype=torch.long),
        has_audio=True,
        audio_latents=torch.randn((2, 32, audio_steps), generator=gen, dtype=torch.float32),
        audio_valid_fraction=torch.ones((audio_steps,), dtype=torch.float32),
    )


def _make_tiny_model(
    *,
    num_main_blocks: int = 4,
    hidden_size: int = 64,
    num_heads: int = 4,
    head_dim: int = 16,
    ffn_inner_dim: int = 128,
    text_dim: int = 32,
) -> Any:
    torch.manual_seed(17)
    return build_synthetic_minimax_h3_model(
        hidden_size=hidden_size,
        num_heads=num_heads,
        head_dim=head_dim,
        ffn_inner_dim=ffn_inner_dim,
        num_main_blocks=num_main_blocks,
        num_refiner_blocks=1,
        video_patch_dim=96,
        audio_dim=32,
        text_dim=text_dim,
    )


def test_speedup_config_and_env_resolution_and_torch_free_imports() -> None:
    # Default enabled when omitted:
    assert speedup_enabled({}, environ={}) is True
    default_settings = resolve_speedup_settings({"train": {"stage": "stage0p5"}}, environ={})
    assert default_settings.enabled is True
    assert default_settings.saved_attention_blocks == DEFAULT_SAVED_ATTENTION_BLOCKS
    assert default_settings.no_ac_blocks == DEFAULT_NO_AC_BLOCKS
    assert default_settings.fused_block is True
    assert default_settings.fused_swiglu is True
    assert default_settings.fast_lora is True
    assert default_settings.lora_addmm is True
    assert default_settings.fast_a2a is True
    assert default_settings.stage1_prefix_reuse is True
    assert default_settings.foreach_adamw is True

    # Disabled via bool False, mapping enabled=False, or SOLAR_VIDEO_SPEEDUP=0:
    assert speedup_enabled({"train": {"speedup": False}}, environ={}) is False
    assert speedup_enabled({"train": {"speedup": {"enabled": False}}}, environ={}) is False
    assert (
        speedup_enabled({"train": {"speedup": True}}, environ={"SOLAR_VIDEO_SPEEDUP": "0"}) is False
    )
    off_settings = resolve_speedup_settings(
        {"train": {"stage": "stage1", "speedup": False}}, environ={}
    )
    assert off_settings.enabled is False
    assert off_settings.saved_attention_blocks == 0
    assert off_settings.no_ac_blocks == 0
    assert off_settings.foreach_adamw is False

    # Stage & role AC block resolution:
    cfg = {"train": {"stage": "stage0p5"}}
    assert resolve_ac_block_counts(cfg, stage="stage0p5", role="student", environ={}) == (50, 3)
    assert resolve_ac_block_counts(cfg, stage="stage1", role="student", environ={}) == (50, 3)
    assert resolve_ac_block_counts(cfg, stage="stage1p5", role="student", environ={}) == (50, 3)

    # Mapping + env overrides:
    custom_cfg = {
        "train": {
            "stage": "stage1",
            "speedup": {
                "enabled": True,
                "saved_attention_blocks": "stage1=12",
                "no_ac_blocks": "stage1=2",
                "fused_block": False,
            },
        }
    }
    env_target: dict[str, str] = {"SOLAR_VIDEO_NO_AC_BLOCKS": "stage1=1"}
    applied = apply_speedup_environment(custom_cfg, environ=env_target)
    assert applied["SOLAR_VIDEO_FUSED"] == "0"
    assert "SOLAR_VIDEO_NO_AC_BLOCKS" not in applied
    assert resolve_ac_block_counts(custom_cfg, stage="stage1", environ=env_target) == (12, 1)

    # Torch-free subprocess import check for speedup & fused_ops:
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "import solar.backends.solar_video.modeling.speedup as sp\n"
        "import solar.backends.solar_video.modeling.fused_ops as fo\n"
        "assert sp.speedup_enabled({}) is True\n"
        "assert sys.modules.get('torch') is None\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_saved_attention_blocks_and_no_ac_blocks_skip_sdpa_recompute_safely() -> None:
    layout = build_bidirectional_layout(
        [1, 0, 1, 1],
        num_latent_frames=2,
        latent_height=4,
        latent_width=4,
        num_audio_latents=4,
    ).to("cpu")
    t_unique, t_indices = build_row_timesteps(layout, 0.4, 0.6, device="cpu")

    torch.manual_seed(99)
    video_rows = torch.randn(1, 12, 96, dtype=torch.float32)
    audio_rows = torch.randn(1, 8, 32, dtype=torch.float32)
    prompt = torch.randn(1, 4, 32, dtype=torch.bfloat16)

    def _run_model(model: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, int]]:
        v_out, a_out = model(
            hidden_states=video_rows,
            audio_hidden_states=audio_rows,
            encoder_hidden_states=prompt,
            timestep=t_unique,
            timestep_indices=t_indices,
            return_dict=False,
            **layout.transformer_kwargs(),
        )
        loss = v_out.float().square().mean() + a_out.float().square().mean()
        with _OpCounterMode() as bwd_ops:
            loss.backward()
        grads = {
            canonical_lora_key(k): p.grad.detach().clone()
            for k, p in model.named_parameters()
            if p.requires_grad and p.grad is not None
        }
        return loss.detach(), grads, bwd_ops.counts

    def _sdpa_fwd_recomputes(counts: dict[str, int]) -> int:
        return sum(
            v for k, v in counts.items() if "_scaled_dot_product_" in k and "backward" not in k
        )

    # Reference (no AC):
    base_ref, lora_ref = inject_lora(_make_tiny_model(num_main_blocks=4), {"rank": 4, "alpha": 4})
    ref_loss, ref_grads, ref_bwd_counts = _run_model(base_ref)
    assert _sdpa_fwd_recomputes(ref_bwd_counts) == 0

    # Full AC without saved attention (all 4 main blocks recompute SDPA in backward):
    base_ac = copy.deepcopy(base_ref)
    for p in base_ac.parameters():
        p.grad = None
    unwrapped_ac = base_ac.get_base_model()
    block_cls = (type(unwrapped_ac.transformer_blocks[0]),)
    summary_full = apply_block_activation_checkpointing(
        base_ac,
        block_types=block_cls,
        ckpt_stride=1,
        saved_attention_blocks=0,
        no_ac_blocks=0,
    )
    assert summary_full == {
        "total_blocks": 4,
        "checkpointed_blocks": 4,
        "saved_attention_blocks": 0,
        "no_ac_blocks": 0,
    }
    ac_loss, ac_grads, ac_bwd_counts = _run_model(base_ac)
    assert _sdpa_fwd_recomputes(ac_bwd_counts) == 4
    assert torch.equal(ac_loss, ref_loss)
    for k, g in ref_grads.items():
        torch.testing.assert_close(ac_grads[k], g, rtol=0, atol=0)

    # Selective AC: saved_attention_blocks=4, no_ac_blocks=0 -> 0 SDPA recomputes, FFN recomputes:
    base_sel = copy.deepcopy(base_ref)
    for p in base_sel.parameters():
        p.grad = None
    summary_sel = apply_block_activation_checkpointing(
        base_sel,
        block_types=block_cls,
        ckpt_stride=1,
        saved_attention_blocks=4,
        no_ac_blocks=0,
    )
    assert summary_sel["saved_attention_blocks"] == 4
    sel_loss, sel_grads, sel_bwd_counts = _run_model(base_sel)
    assert _sdpa_fwd_recomputes(sel_bwd_counts) == 0
    assert sel_bwd_counts.get("aten.mm.default", 0) > ref_bwd_counts.get("aten.mm.default", 0)
    assert torch.equal(sel_loss, ref_loss)
    for k, g in ref_grads.items():
        torch.testing.assert_close(sel_grads[k], g, rtol=0, atol=0)

    # Hybrid saved_attention_blocks=1 + no_ac_blocks=2 on 4 blocks:
    # Block 0: AC + save_attention (0 recomputes)
    # Block 1: AC + recompute attention (1 recompute)
    # Blocks 2, 3: NO_AC (0 recomputes)
    base_hyb = copy.deepcopy(base_ref)
    for p in base_hyb.parameters():
        p.grad = None
    summary_hyb = apply_block_activation_checkpointing(
        base_hyb,
        block_types=block_cls,
        ckpt_stride=1,
        saved_attention_blocks=1,
        no_ac_blocks=2,
    )
    assert summary_hyb == {
        "total_blocks": 4,
        "checkpointed_blocks": 2,
        "saved_attention_blocks": 1,
        "no_ac_blocks": 2,
    }
    hyb_loss, hyb_grads, hyb_bwd_counts = _run_model(base_hyb)
    assert _sdpa_fwd_recomputes(hyb_bwd_counts) == 1
    assert torch.equal(hyb_loss, ref_loss)
    for k, g in ref_grads.items():
        torch.testing.assert_close(hyb_grads[k], g, rtol=0, atol=0)

    # Outer wrap_fsdp single-device loop + exception recovery without leak or stale state:
    base_outer = copy.deepcopy(base_ref)
    for p in base_outer.parameters():
        p.grad = None
    wrapped_outer = wrap_fsdp(
        base_outer,
        {"activation_checkpointing": True, "checkpoint_every_n_blocks": 1},
        device=torch.device("cpu"),
        saved_attention_blocks=4,
        no_ac_blocks=1,
    )
    # Simulate an aborted forward/step before backward (e.g. OOM / exception after forward):
    aborted_v, _ = wrapped_outer(
        hidden_states=video_rows,
        audio_hidden_states=audio_rows,
        encoder_hidden_states=prompt,
        timestep=t_unique,
        timestep_indices=t_indices,
        return_dict=False,
        **layout.transformer_kwargs(),
    )
    del aborted_v
    # Next normal step must still produce exact gradients with 0 SDPA recomputations:
    out_loss, out_grads, out_bwd_counts = _run_model(wrapped_outer)
    assert _sdpa_fwd_recomputes(out_bwd_counts) == 0
    assert torch.equal(out_loss, ref_loss)
    for k, g in ref_grads.items():
        torch.testing.assert_close(out_grads[k], g, rtol=0, atol=0)
    assert len(lora_ref.parameters) > 0


def test_fused_block_and_swiglu_parity() -> None:
    layout = build_bidirectional_layout(
        [1, 0, 1],
        num_latent_frames=2,
        latent_height=4,
        latent_width=4,
        num_audio_latents=3,
    ).to("cpu")
    t_unique, t_indices = build_row_timesteps(layout, 0.35, 0.55, device="cpu")
    torch.manual_seed(31)
    v_rows = torch.randn(1, 12, 96, dtype=torch.float32)
    a_rows = torch.randn(1, 6, 32, dtype=torch.float32)
    prompt = torch.randn(1, 3, 32, dtype=torch.bfloat16)

    m_eager, _ = inject_lora(_make_tiny_model(num_main_blocks=2), {"rank": 4, "alpha": 4})
    m_fused = copy.deepcopy(m_eager)

    try:
        configure_transformer_speedups(fused_block=False, fused_swiglu=False)
        v0, a0 = m_eager(
            hidden_states=v_rows,
            audio_hidden_states=a_rows,
            encoder_hidden_states=prompt,
            timestep=t_unique,
            timestep_indices=t_indices,
            return_dict=False,
            **layout.transformer_kwargs(),
        )
        (v0.float().square().mean() + a0.float().square().mean()).backward()

        before_fb = fused_ops.COUNTERS["fallback"]
        configure_transformer_speedups(fused_block=True, fused_swiglu=True)
        v1, a1 = m_fused(
            hidden_states=v_rows,
            audio_hidden_states=a_rows,
            encoder_hidden_states=prompt,
            timestep=t_unique,
            timestep_indices=t_indices,
            return_dict=False,
            **layout.transformer_kwargs(),
        )
        (v1.float().square().mean() + a1.float().square().mean()).backward()

        assert (
            fused_ops.COUNTERS["fallback"] > before_fb or fused_ops.COUNTERS["rmsnorm_modulate"] > 0
        )
        torch.testing.assert_close(v1, v0, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(a1, a0, rtol=1e-2, atol=1e-2)
        for (n0, p0), (_n1, p1) in zip(
            m_eager.named_parameters(), m_fused.named_parameters(), strict=True
        ):
            if p0.requires_grad:
                assert p0.grad is not None and p1.grad is not None, n0
                torch.testing.assert_close(p1.grad, p0.grad, rtol=2e-2, atol=2e-2)
    finally:
        configure_transformer_speedups(fused_block=True, fused_swiglu=True)


def test_fast_addmm_lora_with_auxiliary_cfg_controller() -> None:
    base = _make_tiny_model(num_main_blocks=2)
    wrapped_ref, lora_ref = inject_lora(base, {"rank": 8, "alpha": 8})
    # Give lora_B non-zero weights so the LoRA branch contributes non-trivially in forward & bwd:
    torch.manual_seed(55)
    with torch.no_grad():
        for p in lora_ref.parameters:
            p.copy_(torch.randn_like(p) * 0.05)

    wrapped_fast = copy.deepcopy(wrapped_ref)

    # Build auxiliary CFG LoRA weights for both models:
    aux_state: dict[str, torch.Tensor] = {}
    for prefix in (
        "transformer_blocks.0",
        "transformer_blocks.1",
        "token_refiner.refiner_blocks.0",
    ):
        for suffix, out_d, in_d in (
            ("attn.to_q", 64, 64),
            ("attn.to_k", 64, 64),
            ("attn.to_v", 64, 64),
            ("attn.to_out.0", 64, 64),
            ("ff.net.0.proj", 256, 64),
            ("ff.net.2", 64, 128),
        ):
            aux_state[f"{prefix}.{suffix}.lora_A.weight"] = (
                torch.randn(4, in_d, dtype=torch.bfloat16) * 0.05
            )
            aux_state[f"{prefix}.{suffix}.lora_B.weight"] = (
                torch.randn(out_d, 4, dtype=torch.bfloat16) * 0.05
            )

    pairs_ref = convert_auxiliary_lora_weights(
        state=aux_state, model=wrapped_ref.get_base_model(), adapter_format="diffusers_lora"
    )
    pairs_fast = convert_auxiliary_lora_weights(
        state=aux_state, model=wrapped_fast.get_base_model(), adapter_format="diffusers_lora"
    )
    ctrl_ref = attach_auxiliary_lora(
        model=wrapped_ref.get_base_model(), pairs=pairs_ref, scale=0.65
    )
    ctrl_fast = attach_auxiliary_lora(
        model=wrapped_fast.get_base_model(), pairs=pairs_fast, scale=0.65
    )

    x = torch.randn(1, 7, 64, dtype=torch.bfloat16, requires_grad=True)
    x_fast = x.detach().clone().requires_grad_(True)

    q_ref = wrapped_ref.get_base_model().transformer_blocks[0].attn.to_q
    q_fast = wrapped_fast.get_base_model().transformer_blocks[0].attn.to_q

    try:
        configure_fast_lora(fast_lora=False, lora_addmm=False)
        out_ref = q_ref(x)
        out_ref.float().square().mean().backward()

        before_addmm = FAST_LORA_COUNTERS["addmm"]
        configure_fast_lora(fast_lora=True, lora_addmm=True)
        out_fast = q_fast(x_fast)
        out_fast.float().square().mean().backward()
        assert FAST_LORA_COUNTERS["addmm"] > before_addmm

        torch.testing.assert_close(out_fast, out_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(x_fast.grad, x.grad, rtol=1e-2, atol=1e-2)

        # Verify AuxiliaryLoRAController disable() and detach() still match identically:
        ctrl_ref.disable()
        ctrl_fast.disable()
        with torch.no_grad():
            configure_fast_lora(fast_lora=False, lora_addmm=False)
            disabled_ref = q_ref(x)
            configure_fast_lora(fast_lora=True, lora_addmm=True)
            disabled_fast = q_fast(x_fast)
        assert not torch.allclose(disabled_fast, out_fast)
        torch.testing.assert_close(disabled_fast, disabled_ref, rtol=1e-2, atol=1e-2)

        ctrl_ref.detach()
        ctrl_fast.detach()
    finally:
        configure_fast_lora(fast_lora=True, lora_addmm=True)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _a2a_worker(rank: int, world_size: int, port: int) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        init_sequence_parallel(world_size)
        for lengths in ((6, 6), (7, 5)):
            sp_state().sequence_lengths = lengths
            local_len = lengths[rank]
            torch.manual_seed(100 + rank)
            x_base = torch.randn(1, local_len, 4, 8, dtype=torch.bfloat16)
            g_mid = torch.randn(1, sum(lengths), 2, 8, dtype=torch.bfloat16)
            g_end = torch.randn(1, local_len, 4, 8, dtype=torch.bfloat16)

            # Reference:
            configure_fast_all_to_all(fast_a2a=False, a2a_copy=False)
            x_ref = x_base.clone().requires_grad_(True)
            mid_ref = sequence_all_to_all(x_ref, scatter_dim=2, gather_dim=1)
            end_ref = sequence_all_to_all(mid_ref * g_mid, scatter_dim=1, gather_dim=2)
            (end_ref * g_end).float().sum().backward()

            # Fast + block_transpose:
            for use_copy in (False, True):
                configure_fast_all_to_all(fast_a2a=True, a2a_copy=use_copy)
                before_fast = A2A_COUNTERS["fast"]
                x_fast = x_base.clone().requires_grad_(True)
                mid_fast = sequence_all_to_all(x_fast, scatter_dim=2, gather_dim=1)
                end_fast = sequence_all_to_all(mid_fast * g_mid, scatter_dim=1, gather_dim=2)
                (end_fast * g_end).float().sum().backward()
                assert A2A_COUNTERS["fast"] > before_fast
                assert torch.equal(mid_fast, mid_ref)
                assert torch.equal(end_fast, end_ref)
                assert x_fast.grad is not None and x_ref.grad is not None
                assert torch.equal(x_fast.grad, x_ref.grad)
    finally:
        reset_sequence_parallel()
        dist.destroy_process_group()


def test_fast_all_to_all_sp2_uniform_and_uneven_bitwise_parity() -> None:
    port = _free_port()
    mp.spawn(_a2a_worker, args=(2, port), nprocs=2, join=True)


@pytest.mark.parametrize("forcing_mode", ["parallel_tf", "single_chunk_tf", "upgraded_df"])
def test_stage1_anyflow_prefix_reuse_parity(forcing_mode: str) -> None:
    sample = _make_sample(num_latents=15, audio_steps=85)
    silence = torch.zeros((2, 32, 85), dtype=torch.float32)

    base = _make_tiny_model(num_main_blocks=2)
    base.enable_anyflow_conditioning(gate=0.25)
    m_ref, _ = inject_lora(base, {"rank": 4, "alpha": 4})
    m_fast = copy.deepcopy(m_ref)

    train_cfg = {
        "stage": "stage1",
        "objective": "anyflow_forward_map",
        "forcing_mode": forcing_mode,
        # diffusion_ratio=0.0, consistency_ratio=0.0 forces t > r > 0 so all 3 detached JVP
        # evaluations + 1 differentiable evaluation run on every step!
        "diffusion_ratio": 0.0,
        "consistency_ratio": 0.0,
        "finite_difference_epsilon": 5.0,
        "audio_loss_weight": 0.3,
    }

    core_ref = Stage1Core(
        m_ref,
        silence,
        torch.device("cpu"),
        train_cfg,
        train_target_latents=15,
        latent_height=4,
        latent_width=4,
    )
    core_fast = Stage1Core(
        m_fast,
        silence,
        torch.device("cpu"),
        train_cfg,
        train_target_latents=15,
        latent_height=4,
        latent_width=4,
    )

    try:
        configure_segmented_attention(prefix_reuse=False, attention_backend="cudnn")
        loss_ref = core_ref.forward_loss(sample, noise_seed=77, presampled_chunk=1)
        loss_ref.backward()

        before_cap = REUSE_COUNTERS["captured_layers"]
        before_suf = REUSE_COUNTERS["suffix_layers"]
        configure_segmented_attention(prefix_reuse=True, attention_backend="cudnn")
        loss_fast = core_fast.forward_loss(sample, noise_seed=77, presampled_chunk=1)
        loss_fast.backward()

        cap_delta = REUSE_COUNTERS["captured_layers"] - before_cap
        suf_delta = REUSE_COUNTERS["suffix_layers"] - before_suf
        assert cap_delta == 2
        assert suf_delta == 4  # u_p and u_m across 2 transformer blocks

        torch.testing.assert_close(loss_fast, loss_ref, rtol=1e-2, atol=1e-2)
        for (_n0, p0), (_n1, p1) in zip(
            m_ref.named_parameters(), m_fast.named_parameters(), strict=True
        ):
            if p0.requires_grad and p0.grad is not None:
                assert p1.grad is not None
                torch.testing.assert_close(p1.grad, p0.grad, rtol=2e-2, atol=2e-2)
    finally:
        configure_segmented_attention(prefix_reuse=True, attention_backend="cudnn")


@pytest.mark.parametrize(
    ("betas", "weight_decay"),
    [((0.9, 0.99), 0.01), ((0.0, 0.999), 0.0), ((0.0, 0.999), 0.02)],
)
def test_foreach_fp32_master_adamw_bitwise_and_state_dict_parity(
    betas: tuple[float, float],
    weight_decay: float,
) -> None:
    torch.manual_seed(404)
    # Mix BF16 LoRA matrices and an FP32 parameter to test multi-dtype bucketing:
    ref_params = [
        *[torch.nn.Parameter(torch.randn(8, 16, dtype=torch.bfloat16)) for _ in range(10)],
        torch.nn.Parameter(torch.randn(6, 6, dtype=torch.float32)),
        torch.nn.Parameter(torch.randn(6, 6, dtype=torch.float32)),
    ]
    fast_params = [torch.nn.Parameter(p.detach().clone()) for p in ref_params]

    opt_ref = FP32MasterAdamW(
        ref_params, lr=5e-4, betas=betas, eps=1e-8, weight_decay=weight_decay, foreach=False
    )
    opt_fast = FP32MasterAdamW(
        fast_params, lr=5e-4, betas=betas, eps=1e-8, weight_decay=weight_decay, foreach=True
    )

    before_buckets = FOREACH_COUNTERS["foreach_buckets"]
    before_tensors = FOREACH_COUNTERS["foreach_tensors"]

    for step_idx in range(4):
        torch.manual_seed(1000 + step_idx)
        for p_r, p_f in zip(ref_params, fast_params, strict=True):
            g = torch.randn_like(p_r)
            p_r.grad = g.clone()
            p_f.grad = g.clone()
        opt_ref.step()
        opt_fast.step()

    assert FOREACH_COUNTERS["foreach_buckets"] - before_buckets == 4 * 2
    assert FOREACH_COUNTERS["foreach_tensors"] - before_tensors == 4 * 12

    for p_r, p_f in zip(ref_params, fast_params, strict=True):
        assert torch.equal(p_f.data, p_r.data)
        st_r = opt_ref.state[p_r]
        st_f = opt_fast.state[p_f]
        assert st_f["step"] == st_r["step"] == 4
        assert st_f["master"].dtype == torch.float32
        assert torch.equal(st_f["master"], st_r["master"])
        assert torch.equal(st_f["exp_avg"], st_r["exp_avg"])
        assert torch.equal(st_f["exp_avg_sq"], st_r["exp_avg_sq"])

    # Verify state_dict round-trip from foreach=True into a fresh foreach=False optimizer:
    saved = opt_fast.state_dict()
    resumed_params = [torch.nn.Parameter(torch.zeros_like(p)) for p in ref_params]
    opt_resumed = FP32MasterAdamW(
        resumed_params, lr=5e-4, betas=betas, eps=1e-8, weight_decay=weight_decay, foreach=False
    )
    opt_resumed.load_state_dict(saved)
    with torch.no_grad():
        for p_dst, p_src in zip(resumed_params, fast_params, strict=True):
            p_dst.copy_(p_src)

    torch.manual_seed(5555)
    for p_r, p_res in zip(ref_params, resumed_params, strict=True):
        g = torch.randn_like(p_r)
        p_r.grad = g.clone()
        p_res.grad = g.clone()
    opt_ref.step()
    opt_resumed.step()

    for p_r, p_res in zip(ref_params, resumed_params, strict=True):
        assert torch.equal(p_res.data, p_r.data)
        assert torch.equal(opt_resumed.state[p_res]["master"], opt_ref.state[p_r]["master"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
def test_triton_swiglu_kernel_forward_backward(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compile the real kernel, including transitive JIT helper dependencies."""
    pytest.importorskip("triton")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16")
    monkeypatch.setattr(fused_ops, "_SWIGLU", True)
    generator = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(
        61, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True, generator=generator
    )
    calls = fused_ops.COUNTERS["swiglu"]
    y = fused_ops.swiglu(x)
    assert fused_ops.COUNTERS["swiglu"] == calls + 1
    hidden, gate = x.chunk(2, dim=-1)
    reference = hidden * torch.nn.functional.silu(gate)
    grad = torch.randn(y.shape, device=y.device, dtype=y.dtype, generator=generator)
    actual_dx = torch.autograd.grad(y, x, grad)[0]
    reference_dx = torch.autograd.grad(reference, x, grad)[0]
    torch.testing.assert_close(y, reference, rtol=0.02, atol=0.015625)
    torch.testing.assert_close(actual_dx, reference_dx, rtol=0.03, atol=0.03125)
