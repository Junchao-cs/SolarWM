"""Tests for PEFT LoRA discovery/injection and auxiliary CFG training adapter conversion."""

from __future__ import annotations

import torch

from solar.backends.solar_video.modeling.cfg_adapter import (
    attach_auxiliary_lora,
    convert_auxiliary_lora_weights,
)
from solar.backends.solar_video.modeling.lora import discover_lora_targets, inject_lora
from solar.backends.solar_video.modeling.transformer import build_synthetic_minimax_h3_model


def _make_fused_qkv_mlp_synthetic_state(
    *,
    num_main_blocks: int,
    num_refiner_blocks: int,
    hidden_size: int,
    attn_inner: int,
    ffn_inner: int,
    rank: int = 8,
) -> dict[str, torch.Tensor]:
    torch.manual_seed(7)
    state: dict[str, torch.Tensor] = {}
    prefixes = [
        *(f"diffusion_model.blocks.{i}" for i in range(num_main_blocks)),
        *(f"diffusion_model.token_refiner.blocks.{i}" for i in range(num_refiner_blocks)),
    ]
    for p in prefixes:
        state[f"{p}.attn.qkv_proj.lora_A.weight"] = (
            torch.randn(rank, hidden_size, dtype=torch.bfloat16) * 0.05
        )
        state[f"{p}.attn.qkv_proj.lora_B.weight"] = (
            torch.randn(3 * attn_inner, rank, dtype=torch.bfloat16) * 0.05
        )
        state[f"{p}.attn.out_proj.lora_A.weight"] = (
            torch.randn(rank, attn_inner, dtype=torch.bfloat16) * 0.05
        )
        state[f"{p}.attn.out_proj.lora_B.weight"] = (
            torch.randn(hidden_size, rank, dtype=torch.bfloat16) * 0.05
        )
        state[f"{p}.mlp.fc1.lora_A.weight"] = (
            torch.randn(rank, hidden_size, dtype=torch.bfloat16) * 0.05
        )
        state[f"{p}.mlp.fc1.lora_B.weight"] = (
            torch.randn(2 * ffn_inner, rank, dtype=torch.bfloat16) * 0.05
        )
        state[f"{p}.mlp.fc2.lora_A.weight"] = (
            torch.randn(rank, ffn_inner, dtype=torch.bfloat16) * 0.05
        )
        state[f"{p}.mlp.fc2.lora_B.weight"] = (
            torch.randn(hidden_size, rank, dtype=torch.bfloat16) * 0.05
        )
    return state


def test_lora_injection_and_cfg_adapter_toggle() -> None:
    base = build_synthetic_minimax_h3_model(
        hidden_size=64,
        num_heads=4,
        head_dim=16,
        ffn_inner_dim=128,
        num_main_blocks=2,
        num_refiner_blocks=1,
        video_patch_dim=96,
        audio_dim=32,
        text_dim=32,
    )
    targets = discover_lora_targets(base)
    # (2 main + 1 refiner) * 6 linears = 18 targets:
    assert len(targets) == 18

    wrapped, lora = inject_lora(
        base,
        {"type": "lora", "target": "block_qkvo_ffn", "rank": 8, "alpha": 8},
    )
    assert len(lora.parameters) == 36
    saved_keys_before = set(lora.state_dict())

    raw_fused = _make_fused_qkv_mlp_synthetic_state(
        num_main_blocks=2,
        num_refiner_blocks=1,
        hidden_size=64,
        attn_inner=64,
        ffn_inner=128,
        rank=8,
    )
    unwrapped = wrapped.get_base_model()
    pairs = convert_auxiliary_lora_weights(state=raw_fused, model=unwrapped)
    assert set(pairs) == set(targets)

    # Verify SwiGLU [gate; up] -> [up; gate] reorder on block 0 ff.net.0.proj:
    gate_b, up_b = raw_fused["diffusion_model.blocks.0.mlp.fc1.lora_B.weight"].chunk(2, dim=0)
    assert torch.equal(
        pairs["transformer_blocks.0.ff.net.0.proj"]["B"], torch.cat((up_b, gate_b), 0)
    )

    x_probe = torch.randn(1, 5, 64, dtype=torch.bfloat16)
    base_q_layer = unwrapped.transformer_blocks[0].attn.to_q.base_layer
    with torch.no_grad():
        out_without = base_q_layer(x_probe).clone()

    ctrl = attach_auxiliary_lora(model=unwrapped, pairs=pairs, scale=1.0)
    with torch.no_grad():
        out_with = base_q_layer(x_probe).clone()
        assert not torch.allclose(out_without, out_with)

        ctrl.disable()
        out_disabled = base_q_layer(x_probe).clone()
        assert torch.equal(out_without, out_disabled)

    ctrl.detach()
    assert set(lora.state_dict()) == saved_keys_before
