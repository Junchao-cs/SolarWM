"""Rigorous verification of Stage 0.5 variable-length video training and sequence packing."""

from __future__ import annotations

import copy
import json
import socket
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file

from solar.backends.solar_video.config import validate_config
from solar.backends.solar_video.data import (
    IndexRow,
    PackedPreencodedStream,
    PreencodedSample,
    PreencodedStream,
    build_encoder_contract,
    compute_sample_bidirectional_tokens,
    parse_sample_tensors,
    write_index,
    write_tar_shard,
)
from solar.backends.solar_video.distributed.sp import (
    init_sequence_parallel,
    reset_sequence_parallel,
    sync_lora_gradients,
)
from solar.backends.solar_video.modeling.cfg_adapter import (
    attach_auxiliary_lora,
    convert_auxiliary_lora_weights,
)
from solar.backends.solar_video.modeling.geometry import (
    audio_latents_for_video,
    latent_frames_to_pixel_frames,
)
from solar.backends.solar_video.modeling.lora import inject_lora
from solar.backends.solar_video.modeling.transformer import build_synthetic_minimax_h3_model
from solar.backends.solar_video.training import Stage0p5Core, run_training, supervised_mean_scale
from solar.cli import main as cli_main
from solar.errors import ConfigurationError, DataContractError
from tests.solar_video.test_cfg_adapter_and_lora import _make_fused_qkv_mlp_synthetic_state


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_fp32_lora_model(*, with_cfg_assistant: bool = False) -> tuple[Any, Any]:
    torch.manual_seed(2026)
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
        dtype=torch.float32,
    )
    wrapped, lora = inject_lora(
        base,
        {"type": "lora", "target": "block_qkvo_ffn", "rank": 4, "alpha": 4},
    )
    # Initialize LoRA_B to non-zero FP32 weights so every main + token_refiner LoRA A & B
    # receives non-trivial gradients on the very first forward/backward pass!
    gen = torch.Generator().manual_seed(999)
    for param in wrapped.parameters():
        param.data = param.data.float()
    with torch.no_grad():
        for key, param in lora.parameter_by_key.items():
            if ".lora_B." in key:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.1)
            else:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.1)

    if with_cfg_assistant:
        fused_state = _make_fused_qkv_mlp_synthetic_state(
            num_main_blocks=2,
            num_refiner_blocks=1,
            hidden_size=64,
            attn_inner=64,
            ffn_inner=128,
            rank=4,
        )
        pairs = convert_auxiliary_lora_weights(state=fused_state, model=wrapped.get_base_model())
        attach_auxiliary_lora(model=wrapped.get_base_model(), pairs=pairs, scale=0.5)
    return wrapped, lora


def _make_variable_samples() -> list[PreencodedSample]:
    gen = torch.Generator().manual_seed(1234)
    specs = [
        # (sample_id, latent_frames, tags, has_audio, partial_valid)
        ("clip_short_7lat", 7, [1, 0, 0, 1, 1, 1], True, True),
        ("clip_mid_17lat_silent", 17, [1, 1, 0, 0, 0, 1, 1, 1, 1], False, False),
        # 52 latents -> 175 pixel frames -> 292 audio steps (> 263 reference silence length!)
        ("clip_long_52lat", 52, [1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], True, False),
    ]
    out: list[PreencodedSample] = []
    for sid, t_lat, tag_list, has_aud, partial in specs:
        a_steps = audio_latents_for_video(latent_frames_to_pixel_frames(t_lat))
        prompt = torch.randn((len(tag_list), 32), generator=gen, dtype=torch.bfloat16)
        tags = torch.tensor(tag_list, dtype=torch.long)
        anchor = torch.randn((24, 1, 4, 4), generator=gen, dtype=torch.bfloat16)
        target = torch.randn((24, t_lat, 4, 4), generator=gen, dtype=torch.bfloat16)
        audio = (
            torch.randn((2, 32, a_steps), generator=gen, dtype=torch.bfloat16) if has_aud else None
        )
        valid = None
        if has_aud:
            valid = torch.ones((a_steps,), dtype=torch.float32)
            if partial:
                valid[-10:] = 0.25
        out.append(
            PreencodedSample(
                sample_id=sid,
                prompt_embeds=prompt,
                text_token_tags=tags,
                anchor_latents=anchor,
                target_latents=target,
                has_audio=has_aud,
                audio_latents=audio,
                audio_valid_fraction=valid,
            )
        )
    return out


@pytest.mark.parametrize(
    ("inverse_cfg_mode", "loss_reduction", "audio_norm", "with_assistant"),
    [
        (None, "sample_mean", "supervised_mean", True),
        ("image_only", "sample_mean", "sample_mean", False),
        ("cached_empty", "token_mean", "supervised_mean", False),
    ],
)
def test_packed_vs_unpacked_exact_loss_and_gradient_parity(
    inverse_cfg_mode: str | None,
    loss_reduction: str,
    audio_norm: str,
    with_assistant: bool,
) -> None:
    """Prove packed (with and without trailing padding) equals individual single-sample training."""

    wrapped, lora = _make_fp32_lora_model(with_cfg_assistant=with_assistant)
    # Reference silence is intentionally 263 steps (158f) while sample 2 needs 292 steps:
    silence = torch.linspace(-0.2, 0.2, steps=2 * 32 * 263, dtype=torch.float32).reshape(2, 32, 263)
    uc_embeds = torch.randn((5, 32), dtype=torch.bfloat16)
    uc_tags = torch.ones((5,), dtype=torch.long)

    samples = _make_variable_samples()
    seeds = [101, 202, 303]
    audio_count = sum(1.0 for s in samples if s.has_audio)
    sup_scale = supervised_mean_scale(
        sample_count=float(len(samples)), supervised_weight=audio_count
    )

    core = Stage0p5Core(
        wrapped,
        silence,
        torch.device("cpu"),
        encoded_latents=47,
        latent_channels=24,
        latent_height=4,
        latent_width=4,
        audio_enabled=True,
        audio_loss_weight=0.4,
        audio_loss_normalization=audio_norm,
        coupled_av_timesteps=(inverse_cfg_mode is not None),
        inverse_cfg_enabled=(inverse_cfg_mode is not None),
        inverse_cfg_scale=3.5,
        inverse_cfg_audio_scale=2.5,
        inverse_cfg_sigma_min=0.0,
        inverse_cfg_drop_text_prob=0.35 if inverse_cfg_mode == "image_only" else 0.0,
        inverse_cfg_uncond_mode=inverse_cfg_mode or "image_only",
        uncond_prompt_embeds=uc_embeds if inverse_cfg_mode == "cached_empty" else None,
        uncond_text_token_tags=uc_tags if inverse_cfg_mode == "cached_empty" else None,
        loss_reduction=loss_reduction,
    )
    core.update_audio_scale = sup_scale

    # 1. Reference unpacked single-sample accumulation:
    for p in lora.parameters:
        p.grad = None
    v_toks = [int(s.target_latents.shape[1]) * 4 for s in samples if s.target_latents is not None]
    tot_v_toks = float(sum(v_toks))
    n_samples = float(len(samples))

    ref_total_loss = 0.0
    for idx, (sample, sd) in enumerate(zip(samples, seeds, strict=True)):
        loss_i = core.forward_loss(sample, noise_seed=sd)
        if loss_reduction == "sample_mean":
            w_i = 1.0 / n_samples
            scaled_i = loss_i * w_i
        else:
            # In token_mean, video loss is weighted by v_toks[idx]/tot_v_toks while audio loss
            # stays weighted by 1/n_samples. Keep audio_enabled=True with audio_loss_weight=0.0
            # so the joint AV transformer sees the exact same noisy audio tokens:
            core_v_only = copy.copy(core)
            core_v_only.audio_loss_weight = 0.0
            v_only = core_v_only.forward_loss(sample, noise_seed=sd)
            a_only_scaled = loss_i - v_only
            scaled_i = v_only * (float(v_toks[idx]) / tot_v_toks) + a_only_scaled * (
                1.0 / n_samples
            )
        scaled_i.backward()
        ref_total_loss += float(scaled_i.detach().item())

    ref_grads = {k: p.grad.detach().clone() for k, p in lora.parameter_by_key.items()}
    assert any("token_refiner" in k and g.abs().max().item() > 0 for k, g in ref_grads.items())

    # 2. Packed WITHOUT trailing padding:
    for p in lora.parameters:
        p.grad = None
    loss_unpadded = core.forward_packed_loss(
        samples, sample_noise_seeds=seeds, pad_to_tokens=None, loss_reduction=loss_reduction
    )
    loss_unpadded.backward()
    unpadded_grads = {k: p.grad.detach().clone() for k, p in lora.parameter_by_key.items()}

    # 3. Packed WITH arbitrary odd trailing padding (+137 padding tokens):
    active_tokens = sum(
        compute_sample_bidirectional_tokens(s, latent_height=4, latent_width=4) for s in samples
    )
    for p in lora.parameters:
        p.grad = None
    loss_padded = core.forward_packed_loss(
        samples,
        sample_noise_seeds=seeds,
        pad_to_tokens=active_tokens + 137,
        loss_reduction=loss_reduction,
    )
    loss_padded.backward()
    padded_grads = {k: p.grad.detach().clone() for k, p in lora.parameter_by_key.items()}

    assert core.last_losses["packed_samples"] == 3.0
    assert core.last_losses["packed_padded_tokens"] == float(active_tokens + 137)
    assert pytest.approx(float(loss_unpadded.item()), rel=1e-5, abs=1e-5) == ref_total_loss
    assert pytest.approx(float(loss_padded.item()), rel=1e-5, abs=1e-5) == ref_total_loss

    for key in ref_grads:
        assert torch.allclose(ref_grads[key], unpadded_grads[key], atol=1e-4, rtol=1e-4), (
            f"unpadded grad mismatch at {key}: max_diff="
            f"{(ref_grads[key] - unpadded_grads[key]).abs().max().item()}"
        )
        assert torch.allclose(ref_grads[key], padded_grads[key], atol=1e-4, rtol=1e-4), (
            f"padded grad mismatch at {key}: max_diff="
            f"{(ref_grads[key] - padded_grads[key]).abs().max().item()}"
        )


def _sp2_worker(
    rank: int,
    port: int,
    pad_extra: int,
    out_file: str,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        init_sequence_parallel(2)
        wrapped, lora = _make_fp32_lora_model(with_cfg_assistant=False)
        silence = torch.zeros((2, 32, 263), dtype=torch.float32)
        samples = _make_variable_samples()[:2]
        active = sum(
            compute_sample_bidirectional_tokens(s, latent_height=4, latent_width=4) for s in samples
        )
        pad_to = (active + pad_extra) if pad_extra > 0 else None

        core = Stage0p5Core(
            wrapped,
            silence,
            torch.device("cpu"),
            encoded_latents=47,
            latent_channels=24,
            latent_height=4,
            latent_width=4,
            audio_enabled=True,
            audio_loss_weight=0.5,
            inverse_cfg_enabled=True,
            inverse_cfg_scale=3.0,
            inverse_cfg_sigma_min=0.0,
            inverse_cfg_uncond_mode="image_only",
        )
        for p in lora.parameters:
            p.grad = None
        loss = core.forward_packed_loss(
            samples,
            sample_noise_seeds=[501, 502],
            pad_to_tokens=pad_to,
        )
        from solar.backends.solar_video.training.trainer import checked_backward, update_factors

        factors, _ = update_factors([len(samples)], len(samples), 0, loss.device)
        checked_backward(loss, factors[0], 1)
        sync_lora_gradients(lora.parameters)
        if rank == 0:
            torch.save(
                {
                    "loss": float(loss.detach().item()),
                    "grads": {k: p.grad.detach().cpu() for k, p in lora.parameter_by_key.items()},
                },
                out_file,
            )
        # Keep both peers alive until rank zero has serialized the gradients.
        dist.barrier()
    finally:
        reset_sequence_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize("pad_extra", [0, 95])
def test_ulysses_sp2_packed_variable_length_matches_sp1(tmp_path: Path, pad_extra: int) -> None:
    """Verify real 2-rank Ulysses SP=2 all-to-all & all-gather parity on packed variable clips."""

    reset_sequence_parallel()
    wrapped, lora = _make_fp32_lora_model(with_cfg_assistant=False)
    silence = torch.zeros((2, 32, 263), dtype=torch.float32)
    samples = _make_variable_samples()[:2]
    active = sum(
        compute_sample_bidirectional_tokens(s, latent_height=4, latent_width=4) for s in samples
    )
    pad_to = (active + pad_extra) if pad_extra > 0 else None

    core_sp1 = Stage0p5Core(
        wrapped,
        silence,
        torch.device("cpu"),
        encoded_latents=47,
        latent_channels=24,
        latent_height=4,
        latent_width=4,
        audio_enabled=True,
        audio_loss_weight=0.5,
        inverse_cfg_enabled=True,
        inverse_cfg_scale=3.0,
        inverse_cfg_sigma_min=0.0,
        inverse_cfg_uncond_mode="image_only",
    )
    for p in lora.parameters:
        p.grad = None
    loss_sp1 = core_sp1.forward_packed_loss(
        samples, sample_noise_seeds=[501, 502], pad_to_tokens=pad_to
    )
    loss_sp1.backward()
    sp1_grads = {k: p.grad.detach().clone() for k, p in lora.parameter_by_key.items()}

    out_pt = tmp_path / f"sp2_result_{pad_extra}.pt"
    port = _free_port()
    mp.spawn(_sp2_worker, args=(port, pad_extra, str(out_pt)), nprocs=2, join=True)
    reset_sequence_parallel()

    sp2_payload = torch.load(out_pt, map_location="cpu", weights_only=True)
    assert pytest.approx(sp2_payload["loss"], rel=1e-5, abs=1e-5) == float(loss_sp1.item())
    for key, ref_g in sp1_grads.items():
        observed = sp2_payload["grads"][key]
        assert torch.allclose(observed, ref_g, atol=1e-4, rtol=1e-4), (
            f"SP2 gradient mismatch at {key}"
        )


def _dp2_fsdp_train_worker(rank: int, port: int, cfg: dict[str, Any]) -> None:
    import os

    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = "2"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        res = run_training(cfg, model_builder=_tiny_builder)
        assert res["step"] == 2
        assert res["packed_samples"] >= 1.0
    finally:
        reset_sequence_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()
        for var in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
            os.environ.pop(var, None)


@pytest.mark.parametrize("sp_size", [1, 2])
def test_multi_rank_distributed_packed_run_training(tmp_path: Path, sp_size: int) -> None:
    """Verify 2-rank distributed run_training (DP=2 and SP=2) with heterogeneous packed clips."""

    data_dir = _create_varlen_dataset(tmp_path)
    out_dir = tmp_path / "runs" / f"dist_sp{sp_size}_varlen"
    dp_size = 2 // sp_size
    cfg: dict[str, Any] = {
        "schema": "solarwm.run.v1",
        "action": "train",
        "name": f"tiny-dist-sp{sp_size}-varlen",
        "model": {
            "family": "solar_video",
            "architecture": "minimax-h3-tiny",
            "checkpoint_path": "models/tiny",
            "training_mode": "lora",
            "torch_dtype": "bfloat16",
            "num_frames_per_block": 5,
            "max_prior_clean_chunks": 5,
            "adapter": {
                "type": "lora",
                "target": "block_qkvo_ffn",
                "rank": 4,
                "alpha": 4,
                "dropout": 0.0,
                "bias": "none",
                "dtype": "bfloat16",
            },
            "training_assistant": None,
        },
        "data": {
            "input_mode": "preencoded",
            "format": "webdataset",
            "variable_length": True,
            "transport": {"kind": "local", "root": str(data_dir)},
            "index_root": str(data_dir),
            "train_index": "index.train.jsonl.gz",
            "test_index": "index.test.jsonl.gz",
            "silence_latents_path": str(data_dir / "silence" / "silence.safetensors"),
            "encoder_contract_path": str(data_dir / "encoder-contract.json"),
            "av": {"profile": "native24_158f_v1", "enabled": True},
            "pixel_frames": 158,
            "encoded_latents": 47,
            "train_target_latents": 47,
            "height": 64,
            "width": 64,
            "latent_channels": 24,
            "latent_height": 4,
            "latent_width": 4,
            "seed": 42,
        },
        "distributed": {
            "world_size": 2,
            "sequence_parallel_size": sp_size,
            "sp_peers_share_sample": True,
            "sp_peers_share_rng": True,
        },
        "train": {
            "stage": "stage0p5",
            "causal_mode": "bidirectional",
            "objective": "flow_matching",
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "global_batch_size": dp_size,
            "max_steps": 2,
            "sequence_packing": {
                "enabled": True,
                "max_tokens_per_rank": 800 // sp_size,
                "pad_to_max_tokens": (sp_size == 2),
                "packing_buffer_size": 3,
                "max_samples_per_pack": 3,
                "oversize_policy": "error",
                "loss_reduction": "sample_mean",
            },
            "video_timestep_shift": 12.0,
            "audio_timestep_shift": 3.0,
            "keyframe_noise_augmentation": 0.999,
            "audio_loss_weight": 0.5,
            "optimizer": {
                "name": "fp32_master_adamw",
                "learning_rate": 1.0e-3,
                "betas": [0.9, 0.99],
                "epsilon": 1.0e-8,
                "weight_decay": 0.0,
                "gradient_clip": 1.0,
                "warmup_steps": 0,
            },
            "fsdp": {"sharding_strategy": "FULL_SHARD", "activation_checkpointing": False},
        },
        "validation": {
            "sample_count": 1,
            "selection_seed": 42,
            "noise_seed": 42,
            "pixel_frames": 158,
            "latent_frames": 47,
            "match_sample_latents": True,
            "fps": 24,
            "num_inference_steps": 2,
            "validate_every_steps": 0,
            "smoke_step": 0,
            "passes": ["live"],
        },
        "checkpoint": {
            "save_every_steps": 2,
            "save_optimizer": True,
            "ema": {"enabled": True, "decay": 0.9, "start_step": 0, "update_every_steps": 1},
        },
        "runtime": {"output_dir": str(out_dir)},
    }
    port = _free_port()
    mp.spawn(_dp2_fsdp_train_worker, args=(port, cfg), nprocs=2, join=True)
    assert (out_dir / "checkpoints" / f"step-{2:07d}" / "COMPLETE.json").is_file()


def _create_varlen_dataset(root: Path) -> Path:
    torch.manual_seed(77)
    data_dir = root / "varlen_data"
    silence_path = data_dir / "silence" / "silence.safetensors"
    silence_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {"silence_158f": torch.zeros((2, 32, 263), dtype=torch.bfloat16)},
        str(silence_path),
    )

    # Four distinct valid 5n+2 latent lengths: 7 (22f), 12 (39f), 22 (73f), 47 (158f)
    lengths = [7, 12, 22, 47, 7, 12]
    shard_items: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    rows: list[IndexRow] = []
    for idx, t_lat in enumerate(lengths):
        sid = f"varlen_{idx:03d}_{t_lat}lat"
        p_frames = latent_frames_to_pixel_frames(t_lat)
        a_steps = audio_latents_for_video(p_frames)
        has_aud = idx % 2 == 0
        n_caption = 2 + (idx % 4)
        tags = torch.tensor([1, 1, 0, 0, 0, *([1] * n_caption)], dtype=torch.long)
        tensors: dict[str, Any] = {
            "prompt_embeds": torch.randn((int(tags.numel()), 32), dtype=torch.bfloat16),
            "text_token_tags": tags,
            "anchor_latents": torch.randn((24, 1, 4, 4), dtype=torch.bfloat16),
            "target_latents": torch.randn((24, t_lat, 4, 4), dtype=torch.bfloat16),
            "has_audio": torch.tensor([has_aud]),
        }
        if has_aud:
            tensors["audio_latents"] = torch.randn((2, 32, a_steps), dtype=torch.bfloat16)
            tensors["audio_valid_fraction"] = torch.ones((a_steps,), dtype=torch.float32)
        meta = {
            "sample_id": sid,
            "caption": f"clip {t_lat}",
            "has_audio": has_aud,
            "encoded_latents": t_lat,
            "audio_steps": a_steps,
            "prompt_tokens": int(tags.numel()),
        }
        shard_items[sid] = (tensors, meta)
        rows.append(
            IndexRow(
                sample_id=sid,
                shard="shards/train-00000.tar",
                key=sid,
                has_audio=has_aud,
                encoded_latents=t_lat,
                audio_steps=a_steps,
                prompt_tokens=int(tags.numel()),
            )
        )

    write_tar_shard(data_dir / "shards" / "train-00000.tar", shard_items)
    write_index(data_dir / "index.train.jsonl.gz", rows)
    write_index(data_dir / "index.test.jsonl.gz", rows[:2])

    contract = build_encoder_contract(
        pixel_frames=158,
        encoded_latents=47,
        height=64,
        width=64,
        latent_channels=24,
        audio_enabled=True,
        audio_steps=263,
        variable_length=True,
    )
    (data_dir / "encoder-contract.json").write_text(
        json.dumps(contract, indent=2) + "\n", encoding="utf-8"
    )
    return data_dir


def test_packed_stream_bin_packing_oversize_and_exact_resume(tmp_path: Path) -> None:
    data_dir = _create_varlen_dataset(tmp_path)
    data_cfg = {
        "transport": {"kind": "local", "root": str(data_dir)},
        "index_root": str(data_dir),
        "train_index": "index.train.jsonl.gz",
        "test_index": "index.test.jsonl.gz",
        "encoder_contract_path": str(data_dir / "encoder-contract.json"),
        "variable_length": True,
        "pixel_frames": 158,
        "encoded_latents": 47,
        "height": 64,
        "width": 64,
        "latent_channels": 24,
        "latent_height": 4,
        "latent_width": 4,
        "seed": 42,
    }

    # For 4x4 latent grid with patch (1,2,2), rows_per_frame = 4:
    # 47-latent sample = ~9 + 4 + 526 + 188 = 727 tokens
    # 7-latent sample (22f -> 37 audio steps) = ~8 + 4 + 74 + 28 = 114 tokens
    # 12-latent sample (39f -> 65 audio steps) = ~9 + 4 + 130 + 48 = 191 tokens
    # Budget 800 fits 47-lat (727) alone or multiple short clips (114 + 191 + 114 + 191 = 610)!
    base1 = PreencodedStream(data_cfg, split="train")
    packer1 = PackedPreencodedStream(
        base1,
        token_budget=800,
        latent_height=4,
        latent_width=4,
        pad_to_max_tokens=True,
        packing_buffer_size=6,
        max_samples_per_pack=4,
    )

    first_three = [packer1.next() for _ in range(3)]
    assert any(b.num_samples >= 2 for b in first_three)
    for b in first_three:
        assert b.active_tokens <= 800
        assert b.padded_tokens == 800

    saved_state = packer1.state_dict()
    expected_tail = [
        ([s.sample_id for s in b.samples], b.active_tokens)
        for b in (packer1.next() for _ in range(5))
    ]
    packer1.close()

    base2 = PreencodedStream(data_cfg, split="train")
    packer2 = PackedPreencodedStream(
        base2,
        token_budget=800,
        latent_height=4,
        latent_width=4,
        pad_to_max_tokens=True,
        packing_buffer_size=6,
        max_samples_per_pack=4,
    )
    packer2.load_state_dict(saved_state)
    resumed_tail = [
        ([s.sample_id for s in b.samples], b.active_tokens)
        for b in (packer2.next() for _ in range(5))
    ]
    packer2.close()
    assert resumed_tail == expected_tail

    # Oversize policy tests (budget=350 < 47-latent sample's 727 tokens):
    err_packer = PackedPreencodedStream(
        PreencodedStream(data_cfg, split="train"),
        token_budget=350,
        latent_height=4,
        latent_width=4,
        packing_buffer_size=2,
        oversize_policy="error",
    )
    with pytest.raises(DataContractError, match="exceeds packed sequence budget 350"):
        for _ in range(6):
            err_packer.next()
    err_packer.close()

    skip_packer = PackedPreencodedStream(
        PreencodedStream(data_cfg, split="train"),
        token_budget=350,
        latent_height=4,
        latent_width=4,
        packing_buffer_size=3,
        oversize_policy="skip",
    )
    batches_skip = [skip_packer.next() for _ in range(4)]
    assert skip_packer.skipped_oversize >= 1
    assert all(b.active_tokens <= 350 for b in batches_skip)
    skip_packer.close()

    allow_packer = PackedPreencodedStream(
        PreencodedStream(data_cfg, split="train"),
        token_budget=350,
        latent_height=4,
        latent_width=4,
        packing_buffer_size=2,
        oversize_policy="allow_single",
    )
    batches_allow = [allow_packer.next() for _ in range(6)]
    assert any(
        b.active_tokens > 350 and b.num_samples == 1 and b.pad_to_tokens is None
        for b in batches_allow
    )
    allow_packer.close()


def _tiny_builder(_cfg: Mapping[str, Any]) -> Any:
    return build_synthetic_minimax_h3_model(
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


def test_end_to_end_stage0p5_varlen_packed_training_resume_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = _create_varlen_dataset(tmp_path)
    out_dir = tmp_path / "runs" / "s0p5_varlen_packed"

    cfg: dict[str, Any] = {
        "schema": "solarwm.run.v1",
        "action": "train",
        "name": "tiny-stage0p5-varlen-packed",
        "model": {
            "family": "solar_video",
            "architecture": "minimax-h3-tiny",
            "checkpoint_path": "models/tiny",
            "training_mode": "lora",
            "torch_dtype": "bfloat16",
            "num_frames_per_block": 5,
            "max_prior_clean_chunks": 5,
            "adapter": {
                "type": "lora",
                "target": "block_qkvo_ffn",
                "rank": 4,
                "alpha": 4,
                "dropout": 0.0,
                "bias": "none",
                "dtype": "bfloat16",
            },
            "training_assistant": None,
        },
        "data": {
            "input_mode": "preencoded",
            "format": "webdataset",
            "variable_length": True,
            "min_encoded_latents": 2,
            "max_encoded_latents": 47,
            "transport": {"kind": "local", "root": str(data_dir)},
            "index_root": str(data_dir),
            "train_index": "index.train.jsonl.gz",
            "test_index": "index.test.jsonl.gz",
            "silence_latents_path": str(data_dir / "silence" / "silence.safetensors"),
            "encoder_contract_path": str(data_dir / "encoder-contract.json"),
            "av": {"profile": "native24_158f_v1", "enabled": True},
            "pixel_frames": 158,
            "encoded_latents": 47,
            "train_target_latents": 47,
            "height": 64,
            "width": 64,
            "latent_channels": 24,
            "latent_height": 4,
            "latent_width": 4,
            "seed": 42,
        },
        "distributed": {
            "world_size": 1,
            "sequence_parallel_size": 1,
            "sp_peers_share_sample": True,
            "sp_peers_share_rng": True,
        },
        "train": {
            "stage": "stage0p5",
            "causal_mode": "bidirectional",
            "objective": "flow_matching",
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 2,
            "global_batch_size": 2,
            "max_steps": 2,
            "sequence_packing": {
                "enabled": True,
                "max_tokens_per_rank": 800,
                "pad_to_max_tokens": True,
                "packing_buffer_size": 6,
                "max_samples_per_pack": 4,
                "oversize_policy": "error",
                "loss_reduction": "sample_mean",
            },
            "video_timestep_shift": 12.0,
            "audio_timestep_shift": 3.0,
            "coupled_av_timesteps": True,
            "keyframe_noise_augmentation": 0.999,
            "audio_loss_weight": 0.5,
            "inverse_cfg": {
                "enabled": True,
                "uncond_mode": "image_only",
                "scale": 3.5,
                "audio_scale": 3.5,
                "sigma_min": 0.0,
                "drop_text_prob": 0.0,
            },
            "optimizer": {
                "name": "fp32_master_adamw",
                "learning_rate": 1.0e-3,
                "betas": [0.9, 0.99],
                "epsilon": 1.0e-8,
                "weight_decay": 0.0,
                "gradient_clip": 1.0,
                "warmup_steps": 0,
            },
            "fsdp": {"sharding_strategy": "FULL_SHARD", "activation_checkpointing": True},
        },
        "validation": {
            "sample_count": 2,
            "selection_seed": 42,
            "noise_seed": 42,
            "pixel_frames": 158,
            "latent_frames": 47,
            "match_sample_latents": True,
            "fps": 24,
            "num_inference_steps": 3,
            "validate_every_steps": 2,
            "smoke_step": 0,
            "passes": ["live", "ema"],
        },
        "checkpoint": {
            "save_every_steps": 2,
            "save_optimizer": True,
            "ema": {"enabled": True, "decay": 0.9, "start_step": 0, "update_every_steps": 1},
        },
        "runtime": {"output_dir": str(out_dir)},
    }

    res = run_training(cfg, model_builder=_tiny_builder)
    assert res["step"] == 2
    assert res["packed_samples"] >= 2.0
    assert res["packed_padded_tokens"] == 1600.0  # 2 grad_accum packs * 800 padded tokens
    assert 0.0 < res["packing_utilization"] <= 1.0
    assert (out_dir / "checkpoints" / f"step-{2:07d}" / "COMPLETE.json").is_file()
    assert (out_dir / "validation" / f"step-{2:07d}" / "summary.json").is_file()

    # Resume from step 2 -> step 4 with packed stream state restoration:
    cfg_resume = copy.deepcopy(cfg)
    cfg_resume["train"]["max_steps"] = 4
    cfg_resume["checkpoint"]["resume_from"] = str(out_dir)
    res2 = run_training(cfg_resume, model_builder=_tiny_builder)
    assert res2["step"] == 4
    assert (out_dir / "checkpoints" / f"step-{4:07d}" / "COMPLETE.json").is_file()

    # CLI data inspect with packing simulation:
    rc = cli_main(
        [
            "data",
            "inspect-video",
            str(data_dir / "index.train.jsonl.gz"),
            "--max-tokens-per-rank",
            "800",
            "--sp-size",
            "1",
            "--latent-height",
            "4",
            "--latent-width",
            "4",
        ]
    )
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert "encoded_latents_histogram" in captured
    assert captured["sequence_packing_simulation"]["sequence_token_budget"] == 800
    assert captured["sequence_packing_simulation"]["oversize_samples"] == 0

    # Schema validation guards:
    bad_stage1_min_lat = copy.deepcopy(cfg)
    bad_stage1_min_lat["train"]["stage"] = "stage1"
    bad_stage1_min_lat["train"]["causal_mode"] = "teacher_forcing"
    bad_stage1_min_lat["data"]["train_target_latents"] = 45
    with pytest.raises(ConfigurationError, match="min_encoded_latents >= 7"):
        validate_config(bad_stage1_min_lat)

    bad_stage2 = copy.deepcopy(bad_stage1_min_lat)
    bad_stage2["train"]["stage"] = "stage2"
    bad_stage2["train"]["causal_mode"] = "self_gradient_forcing"
    with pytest.raises(ConfigurationError, match="stage0p5, stage1, and stage1p5"):
        validate_config(bad_stage2)

    bad_mbs = copy.deepcopy(cfg)
    bad_mbs["train"]["micro_batch_size"] = 2
    bad_mbs["train"]["global_batch_size"] = 4
    with pytest.raises(ConfigurationError, match="micro_batch_size must be 1"):
        validate_config(bad_mbs)

    # Non-(5n+2) variable-length tensor rejected cleanly:
    with pytest.raises(DataContractError, match="5n\\+2"):
        parse_sample_tensors(
            "bad_len",
            {
                "prompt_embeds": torch.randn((4, 32), dtype=torch.bfloat16),
                "anchor_latents": torch.randn((24, 1, 4, 4), dtype=torch.bfloat16),
                "target_latents": torch.randn((24, 10, 4, 4), dtype=torch.bfloat16),
            },
            latent_height=4,
            latent_width=4,
            allow_variable_length=True,
        )
