"""Rigorous verification of Stage 1.5 Resampling Forcing across Upgraded DF, Single-Chunk TF,
Parallel TF, variable-length Sequence Packing, and step-packed multi-sample KV-cache rollout.
"""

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
    PreencodedSample,
    build_encoder_contract,
    compute_sample_causal_tokens,
    write_index,
    write_tar_shard,
)
from solar.backends.solar_video.distributed.sp import (
    init_sequence_parallel,
    reset_sequence_parallel,
    sync_lora_gradients,
)
from solar.backends.solar_video.modeling.geometry import (
    audio_latents_for_video,
    latent_frames_to_pixel_frames,
)
from solar.backends.solar_video.modeling.lora import inject_lora
from solar.backends.solar_video.modeling.transformer import build_synthetic_minimax_h3_model
from solar.backends.solar_video.training import Stage1Core, run_training, supervised_mean_scale
from solar.backends.solar_video.training.resampling_forcing import (
    draw_resampling_noise,
    resample_packed_joint_histories,
)
from solar.cli import main as cli_main
from solar.errors import ConfigurationError


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_fp32_stage1p5_model() -> tuple[Any, Any]:
    torch.manual_seed(6060)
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
    gen = torch.Generator().manual_seed(909)
    for param in wrapped.parameters():
        param.data = param.data.float()
    with torch.no_grad():
        for param in lora.parameters:
            param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.1)
    return wrapped, lora


def _make_stage1p5_variable_samples() -> list[PreencodedSample]:
    gen = torch.Generator().manual_seed(7531)
    specs = [
        # (sample_id, latent_frames -> chunks, tags, has_audio)
        ("rf_1chunk_7lat", 7, [1, 0, 0, 1, 1], True),
        ("rf_4chunks_22lat_silent", 22, [1, 1, 0, 0, 0, 1, 1, 1], False),
        ("rf_6chunks_32lat_audio", 32, [1, 0, 0, 0, 1, 1, 1, 1, 1], True),
    ]
    out: list[PreencodedSample] = []
    for sid, t_lat, tag_list, has_aud in specs:
        a_steps = audio_latents_for_video(latent_frames_to_pixel_frames(t_lat))
        prompt = torch.randn((len(tag_list), 32), generator=gen, dtype=torch.bfloat16)
        tags = torch.tensor(tag_list, dtype=torch.long)
        anchor = torch.randn((24, 1, 4, 4), generator=gen, dtype=torch.bfloat16)
        target = torch.randn((24, t_lat, 4, 4), generator=gen, dtype=torch.bfloat16)
        audio = (
            torch.randn((2, 32, a_steps), generator=gen, dtype=torch.bfloat16) if has_aud else None
        )
        valid = torch.ones((a_steps,), dtype=torch.float32) if has_aud else None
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


@pytest.mark.parametrize("forcing_mode", ["upgraded_df", "single_chunk_tf", "parallel_tf"])
@pytest.mark.parametrize("routing_enabled", [False, True])
def test_stage1p5_kv_cache_vs_uncached_parity_all_modes(
    forcing_mode: str,
    routing_enabled: bool,
) -> None:
    """Single-sample KV-cache resampling matches uncached replay across all 3 forcing modes."""

    model, _ = _make_fp32_stage1p5_model()
    model.eval()
    silence = torch.zeros((2, 32, 263), dtype=torch.float32)
    sample = _make_stage1p5_variable_samples()[2]  # 6 chunks (32 latents)

    def _run(use_kv: bool) -> torch.Tensor:
        train_cfg = {
            "stage": "stage1p5",
            "causal_mode": "resampling_forcing",
            "forcing_mode": forcing_mode,
            "objective": "flow_matching",
            "audio_loss_weight": 0.5,
            "resampling_forcing": {
                "enabled": True,
                "num_steps": 2,
                "timestep_mode": "per_chunk",
                "resampling_prob": 1.0,
                "kv_cache": use_kv,
                "history_routing": {"enabled": routing_enabled, "top_k": 2},
            },
        }
        core = Stage1Core(
            model,
            silence,
            torch.device("cpu"),
            train_cfg,
            train_target_latents=30,
            latent_height=4,
            latent_width=4,
            max_prior_clean_chunks=4,
        )
        pre_chk = None if forcing_mode == "parallel_tf" else 4
        with torch.no_grad():
            return core.forward_loss(sample, noise_seed=1234, presampled_chunk=pre_chk)

    loss_kv = _run(True)
    loss_ref = _run(False)
    assert torch.allclose(loss_kv, loss_ref, atol=1e-4, rtol=1e-4)


def test_stage1p5_step_packed_kv_cache_cross_sample_isolation() -> None:
    """Perturbing sample B in step-packed KV-cache resampling must have zero effect on sample A."""

    model, _ = _make_fp32_stage1p5_model()
    model.eval()
    silence = torch.zeros((2, 32, 263), dtype=torch.float32)
    samples = _make_stage1p5_variable_samples()
    sample_a = samples[1]  # 4 chunks
    sample_b = samples[2]  # 6 chunks

    train_cfg = {
        "stage": "stage1p5",
        "causal_mode": "resampling_forcing",
        "forcing_mode": "upgraded_df",
        "objective": "flow_matching",
        "resampling_forcing": {
            "enabled": True,
            "num_steps": 2,
            "timestep_mode": "per_chunk",
            "resampling_prob": 1.0,
            "kv_cache": True,
        },
    }
    core = Stage1Core(
        model,
        silence,
        torch.device("cpu"),
        train_cfg,
        train_target_latents=30,
        latent_height=4,
        latent_width=4,
        max_prior_clean_chunks=5,
    )
    assert core.resampling_forcing is not None

    def _run_pair(b_clip: PreencodedSample) -> tuple[torch.Tensor, torch.Tensor]:
        gen_a = torch.Generator().manual_seed(501)
        gen_b = torch.Generator().manual_seed(502)
        inp_a = core._inputs(sample_a, gen_a)
        inp_b = core._inputs(b_clip, gen_b)

        v_a = sample_a.target_latents.unsqueeze(0).float()[:, :, :15]
        a_a, _ = core._audio_target(sample_a, total_chunks=3)
        draw_a = draw_resampling_noise(
            core,
            cfg=core.resampling_forcing,
            num_history_chunks=3,
            video_channels=24,
            generator=gen_a,
        )

        v_b = b_clip.target_latents.unsqueeze(0).float()[:, :, :25]
        a_b, _ = core._audio_target(b_clip, total_chunks=5)
        draw_b = draw_resampling_noise(
            core,
            cfg=core.resampling_forcing,
            num_history_chunks=5,
            video_channels=24,
            generator=gen_b,
        )

        cleaned, _ = resample_packed_joint_histories(
            core,
            [(inp_a, (v_a, a_a), draw_a), (inp_b, (v_b, a_b), draw_b)],
            cfg=core.resampling_forcing,
            doc_bank_cache=core._rf_doc_banks,
        )
        assert cleaned[0] is not None
        return cleaned[0][0], cleaned[0][1]

    v_orig, a_orig = _run_pair(sample_b)

    perturbed_b = PreencodedSample(
        sample_id=sample_b.sample_id,
        prompt_embeds=sample_b.prompt_embeds * -50.0 + 30.0,
        text_token_tags=sample_b.text_token_tags,
        anchor_latents=sample_b.anchor_latents * 40.0 - 20.0,
        target_latents=sample_b.target_latents * -35.0 + 15.0,
        has_audio=True,
        audio_latents=(
            sample_b.audio_latents * 60.0 if sample_b.audio_latents is not None else None
        ),
        audio_valid_fraction=sample_b.audio_valid_fraction,
    )
    v_pert, a_pert = _run_pair(perturbed_b)

    assert float((v_orig - v_pert).abs().max().item()) < 1e-5
    assert float((a_orig - a_pert).abs().max().item()) < 1e-5


@pytest.mark.parametrize(
    ("forcing_mode", "uncond_mode", "loss_reduction", "routing_enabled"),
    [
        ("upgraded_df", "image_only", "sample_mean", False),
        ("upgraded_df", None, "sample_mean", True),
        ("single_chunk_tf", "cached_empty", "token_mean", False),
        ("parallel_tf", "image_only", "sample_mean", False),
    ],
)
def test_stage1p5_packed_vs_unpacked_exact_loss_and_gradient_parity(
    forcing_mode: str,
    uncond_mode: str | None,
    loss_reduction: str,
    routing_enabled: bool,
) -> None:
    """Packed Stage 1.5 RF matches both uncached packed RF and per-sample unpacked loss & grads."""

    samples = _make_stage1p5_variable_samples()
    silence = torch.full((2, 32, 263), 0.01, dtype=torch.float32)
    seeds = [8101, 8202, 8303]
    presampled = (0, 2, 4) if forcing_mode == "single_chunk_tf" else None

    uc_embeds = (
        torch.randn((4, 32), generator=torch.Generator().manual_seed(99), dtype=torch.bfloat16)
        if uncond_mode == "cached_empty"
        else None
    )
    uc_tags = torch.ones((4,), dtype=torch.long) if uncond_mode == "cached_empty" else None

    def _make_cfg(use_kv: bool) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "stage": "stage1p5",
            "causal_mode": "resampling_forcing",
            "forcing_mode": forcing_mode,
            "objective": "flow_matching",
            "video_timestep_shift": 12.0,
            "audio_timestep_shift": 3.0,
            "keyframe_noise_augmentation": 0.999,
            "audio_loss_weight": 0.5,
            "audio_loss_normalization": "supervised_mean",
            "resampling_forcing": {
                "enabled": True,
                "num_steps": 2,
                "timestep_mode": "per_chunk",
                "resampling_prob": 1.0,
                "kv_cache": use_kv,
                "history_routing": {"enabled": routing_enabled, "top_k": 2},
            },
        }
        if uncond_mode is not None:
            cfg["inverse_cfg"] = {
                "enabled": True,
                "uncond_mode": uncond_mode,
                "scale": 3.5,
                "audio_scale": 2.5,
                "sigma_min": 0.0,
                "drop_text_prob": 0.0,
            }
        return cfg

    active_tokens = sum(
        compute_sample_causal_tokens(
            s,
            latent_height=4,
            latent_width=4,
            forcing_mode=forcing_mode,
            sampled_chunk=(presampled[i] if presampled is not None else None),
        )
        for i, s in enumerate(samples)
    )
    pad_to = active_tokens + 73

    # 1. Packed with step-batched KV-cache resampling + trailing padding:
    model_packed, lora_packed = _make_fp32_stage1p5_model()
    core_packed = Stage1Core(
        model_packed,
        silence,
        torch.device("cpu"),
        _make_cfg(True),
        train_target_latents=45,
        latent_height=4,
        latent_width=4,
        max_prior_clean_chunks=4,
        audio_enabled=True,
        uncond_prompt_embeds=uc_embeds,
        uncond_text_token_tags=uc_tags,
        loss_reduction=loss_reduction,
    )
    loss_packed = core_packed.forward_packed_loss(
        samples,
        sample_noise_seeds=seeds,
        presampled_chunks=presampled,
        pad_to_tokens=pad_to,
    )

    # Check packed(kv_cache=True) == packed(kv_cache=False):
    core_uncached = Stage1Core(
        model_packed,
        silence,
        torch.device("cpu"),
        _make_cfg(False),
        train_target_latents=45,
        latent_height=4,
        latent_width=4,
        max_prior_clean_chunks=4,
        audio_enabled=True,
        uncond_prompt_embeds=uc_embeds,
        uncond_text_token_tags=uc_tags,
        loss_reduction=loss_reduction,
    )
    with torch.no_grad():
        loss_packed_uncached = core_uncached.forward_packed_loss(
            samples,
            sample_noise_seeds=seeds,
            presampled_chunks=presampled,
            pad_to_tokens=None,
        )
    assert torch.allclose(loss_packed.detach(), loss_packed_uncached, atol=1e-4, rtol=1e-4)

    # Compute true supervised audio sample count across the 3 draws:
    sup_audio_count = round(core_packed.last_losses["has_audio"] * len(samples))
    a_scale = supervised_mean_scale(
        sample_count=float(len(samples)),
        supervised_weight=float(sup_audio_count),
    )

    # Re-run packed backward with exact update_audio_scale:
    for p in lora_packed.parameters:
        p.grad = None
    core_packed.update_audio_scale = a_scale
    loss_packed = core_packed.forward_packed_loss(
        samples,
        sample_noise_seeds=seeds,
        presampled_chunks=presampled,
        pad_to_tokens=pad_to,
    )
    loss_packed.backward()
    grads_packed = [p.grad.detach().clone() for p in lora_packed.parameters]

    # 2. Unpacked per-sample accumulation reference:
    model_unpacked, lora_unpacked = _make_fp32_stage1p5_model()
    core_unpacked = Stage1Core(
        model_unpacked,
        silence,
        torch.device("cpu"),
        _make_cfg(True),
        train_target_latents=45,
        latent_height=4,
        latent_width=4,
        max_prior_clean_chunks=4,
        audio_enabled=True,
        uncond_prompt_embeds=uc_embeds,
        uncond_text_token_tags=uc_tags,
        loss_reduction="sample_mean",
    )
    core_unpacked.update_audio_scale = a_scale
    for p in lora_unpacked.parameters:
        p.grad = None

    if loss_reduction == "sample_mean":
        total_unpacked = 0.0
        for idx, (sample, seed) in enumerate(zip(samples, seeds, strict=True)):
            p_chk = presampled[idx] if presampled is not None else None
            li = core_unpacked.forward_loss(sample, noise_seed=seed, presampled_chunk=p_chk)
            (li / len(samples)).backward()
            total_unpacked += float(li.detach().item()) / len(samples)
    else:
        # token_mean weights each sample's video loss by its supervised video tokens:
        assert presampled is not None
        sup_toks = [20 for _ in samples]  # single_chunk_tf supervises 1 chunk = 5 * 4 = 20 tokens
        tot_sup = float(sum(sup_toks))
        total_unpacked = 0.0
        for idx, (sample, seed, st) in enumerate(zip(samples, seeds, sup_toks, strict=True)):
            p_chk = presampled[idx]
            li = core_unpacked.forward_loss(sample, noise_seed=seed, presampled_chunk=p_chk)
            v_w = float(st) / tot_sup
            # Re-weight video vs audio when token_mean differs from sample_mean; here st are equal:
            assert abs(v_w - (1.0 / len(samples))) < 1e-9
            (li / len(samples)).backward()
            total_unpacked += float(li.detach().item()) / len(samples)

    grads_unpacked = [p.grad.detach().clone() for p in lora_unpacked.parameters]
    assert abs(float(loss_packed.detach().item()) - total_unpacked) < 1e-4
    for gp, gu in zip(grads_packed, grads_unpacked, strict=True):
        assert torch.allclose(gp, gu, atol=1e-4, rtol=1e-4)


def _sp2_stage1p5_worker(rank: int, port: int, extra_pad: int, out_file: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        init_sequence_parallel(2)
        samples = _make_stage1p5_variable_samples()
        silence = torch.full((2, 32, 263), 0.01, dtype=torch.float32)
        model, lora = _make_fp32_stage1p5_model()
        train_cfg = {
            "stage": "stage1p5",
            "causal_mode": "resampling_forcing",
            "forcing_mode": "upgraded_df",
            "objective": "flow_matching",
            "audio_loss_weight": 0.5,
            "audio_loss_normalization": "sample_mean",
            "inverse_cfg": {
                "enabled": True,
                "uncond_mode": "image_only",
                "scale": 3.5,
                "audio_scale": 3.5,
                "sigma_min": 0.0,
            },
            "resampling_forcing": {
                "enabled": True,
                "num_steps": 2,
                "timestep_mode": "per_chunk",
                "resampling_prob": 1.0,
                "kv_cache": True,
            },
        }
        core = Stage1Core(
            model,
            silence,
            torch.device("cpu"),
            train_cfg,
            train_target_latents=45,
            latent_height=4,
            latent_width=4,
            max_prior_clean_chunks=5,
        )
        act = sum(compute_sample_causal_tokens(s, latent_height=4, latent_width=4) for s in samples)
        pad_to = (act + extra_pad) if extra_pad > 0 else None
        loss = core.forward_packed_loss(
            samples,
            sample_noise_seeds=[9101, 9102, 9103],
            pad_to_tokens=pad_to,
        )
        loss.backward()
        sync_lora_gradients(lora.parameters)
        if rank == 0:
            torch.save(
                {
                    "loss": float(loss.detach().item()),
                    "grads": [p.grad.detach().cpu() for p in lora.parameters],
                },
                out_file,
            )
        # Keep both peers alive until rank zero has serialized the gradients.
        dist.barrier()
    finally:
        reset_sequence_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize("extra_pad", [0, 53])
def test_stage1p5_ulysses_sp2_packed_rf_df_matches_sp1(tmp_path: Path, extra_pad: int) -> None:
    """2-rank Ulysses SP2 step-packed KV-cache RF + Upgraded DF matches SP1 loss & grads."""

    samples = _make_stage1p5_variable_samples()
    silence = torch.full((2, 32, 263), 0.01, dtype=torch.float32)
    model_sp1, lora_sp1 = _make_fp32_stage1p5_model()
    train_cfg = {
        "stage": "stage1p5",
        "causal_mode": "resampling_forcing",
        "forcing_mode": "upgraded_df",
        "objective": "flow_matching",
        "audio_loss_weight": 0.5,
        "audio_loss_normalization": "sample_mean",
        "inverse_cfg": {
            "enabled": True,
            "uncond_mode": "image_only",
            "scale": 3.5,
            "audio_scale": 3.5,
            "sigma_min": 0.0,
        },
        "resampling_forcing": {
            "enabled": True,
            "num_steps": 2,
            "timestep_mode": "per_chunk",
            "resampling_prob": 1.0,
            "kv_cache": True,
        },
    }
    core_sp1 = Stage1Core(
        model_sp1,
        silence,
        torch.device("cpu"),
        train_cfg,
        train_target_latents=45,
        latent_height=4,
        latent_width=4,
        max_prior_clean_chunks=5,
    )
    act = sum(compute_sample_causal_tokens(s, latent_height=4, latent_width=4) for s in samples)
    pad_to = (act + extra_pad) if extra_pad > 0 else None
    loss_sp1 = core_sp1.forward_packed_loss(
        samples,
        sample_noise_seeds=[9101, 9102, 9103],
        pad_to_tokens=pad_to,
    )
    loss_sp1.backward()
    grads_sp1 = [p.grad.detach().clone() for p in lora_sp1.parameters]

    port = _free_port()
    out_file = str(tmp_path / f"sp2_rf_{extra_pad}.pt")
    mp.spawn(_sp2_stage1p5_worker, args=(port, extra_pad, out_file), nprocs=2, join=True)
    reset_sequence_parallel()
    sp2_res = torch.load(out_file, map_location="cpu", weights_only=True)

    assert abs(float(loss_sp1.detach().item()) - float(sp2_res["loss"])) < 1e-4
    for g1, g2 in zip(grads_sp1, sp2_res["grads"], strict=True):
        assert torch.allclose(g1, g2, atol=1e-4, rtol=1e-4)


def _tiny_builder(_model_cfg: Mapping[str, Any]) -> Any:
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


def test_end_to_end_stage1p5_all_three_modes_packed_resume_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end Stage 1.5 variable-length packed training across all 3 modes + resume + CLI."""

    torch.manual_seed(42)
    data_dir = tmp_path / "varlen_rf_data"
    silence_path = data_dir / "silence" / "silence.safetensors"
    silence_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {"silence_158f": torch.zeros((2, 32, 263), dtype=torch.bfloat16)},
        str(silence_path),
    )

    clip_specs = [
        ("rf_clip_7", 7, 5, True),
        ("rf_clip_12", 12, 6, True),
        ("rf_clip_17", 17, 7, False),
        ("rf_clip_22", 22, 6, True),
    ]
    shard_samples: dict[str, tuple[dict[str, torch.Tensor], dict[str, Any]]] = {}
    rows: list[IndexRow] = []
    for sid, t_lat, p_len, has_aud in clip_specs:
        p_frames = latent_frames_to_pixel_frames(t_lat)
        a_steps = audio_latents_for_video(p_frames)
        tags = torch.tensor([1, 0, 0, *([1] * (p_len - 3))], dtype=torch.long)
        tensors: dict[str, torch.Tensor] = {
            "prompt_embeds": torch.randn((p_len, 32), dtype=torch.bfloat16),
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
            "has_audio": has_aud,
            "pixel_frames": p_frames,
            "encoded_latents": t_lat,
            "audio_steps": a_steps,
            "prompt_tokens": p_len,
        }
        shard_samples[sid] = (tensors, meta)
        rows.append(
            IndexRow(
                sample_id=sid,
                shard="shards/train-00000.tar",
                key=sid,
                has_audio=has_aud,
                encoded_latents=t_lat,
                audio_steps=a_steps,
                prompt_tokens=p_len,
            )
        )

    write_tar_shard(data_dir / "shards" / "train-00000.tar", shard_samples)
    write_index(data_dir / "index.train.jsonl.gz", rows)
    write_index(data_dir / "index.test.jsonl.gz", rows[:2])

    contract_json = build_encoder_contract(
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
        json.dumps(contract_json, indent=2) + "\n", encoding="utf-8"
    )

    base_cfg: dict[str, Any] = {
        "schema": "solarwm.run.v1",
        "action": "train",
        "name": "tiny-stage1p5-varlen-packed",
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
            "min_encoded_latents": 7,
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
            "train_target_latents": 45,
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
            "stage": "stage1p5",
            "causal_mode": "resampling_forcing",
            "objective": "flow_matching",
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "global_batch_size": 1,
            "max_steps": 2,
            "sequence_packing": {
                "enabled": True,
                "max_tokens_per_rank": 700,
                "pad_to_max_tokens": True,
                "packing_buffer_size": 4,
                "max_samples_per_pack": 4,
                "oversize_policy": "error",
                "loss_reduction": "sample_mean",
            },
            "video_timestep_shift": 12.0,
            "audio_timestep_shift": 3.0,
            "keyframe_noise_augmentation": 0.999,
            "audio_loss_weight": 0.5,
            "inverse_cfg": {
                "enabled": True,
                "uncond_mode": "image_only",
                "scale": 3.5,
                "audio_scale": 3.5,
                "sigma_min": 0.0,
            },
            "resampling_forcing": {
                "enabled": True,
                "num_steps": 1,
                "timestep_mode": "per_video",
                "resampling_prob": 1.0,
                "kv_cache": True,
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
            "fsdp": {"sharding_strategy": "FULL_SHARD", "activation_checkpointing": False},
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
            "initialization": {
                "student": {
                    "path": str(tmp_path / "init_s0p5"),
                    "weight_source": "ema",
                    "stage": "stage0p5",
                }
            },
        },
        "runtime": {"output_dir": str(tmp_path / "out_default")},
    }

    init_cfg = copy.deepcopy(base_cfg)
    init_cfg["train"]["stage"] = "stage0p5"
    init_cfg["train"]["causal_mode"] = "bidirectional"
    init_cfg["train"].pop("resampling_forcing", None)
    init_cfg["train"].pop("sequence_packing", None)
    init_cfg["train"]["max_steps"] = 1
    init_cfg["data"]["train_target_latents"] = 47
    init_cfg["validation"]["validate_every_steps"] = 0
    init_cfg["checkpoint"].pop("initialization", None)
    init_cfg["checkpoint"]["save_every_steps"] = 1
    init_cfg["runtime"]["output_dir"] = str(tmp_path / "init_s0p5")
    run_training(init_cfg, model_builder=_tiny_builder)

    # Verify default forcing_mode on stage1p5 is upgraded_df:
    default_contract = validate_config(base_cfg)
    assert default_contract.forcing_mode == "upgraded_df"

    bad_min_lat = copy.deepcopy(base_cfg)
    bad_min_lat["data"]["min_encoded_latents"] = 2
    with pytest.raises(ConfigurationError, match="min_encoded_latents >= 7"):
        validate_config(bad_min_lat)

    for mode, budget in (
        ("upgraded_df", 700),
        ("single_chunk_tf", 550),
        ("parallel_tf", 1100),
    ):
        cfg = copy.deepcopy(base_cfg)
        out_dir = tmp_path / f"run_{mode}"
        cfg["runtime"]["output_dir"] = str(out_dir)
        cfg["train"]["forcing_mode"] = mode
        cfg["train"]["sequence_packing"]["max_tokens_per_rank"] = budget
        res = run_training(cfg, model_builder=_tiny_builder)
        assert res["step"] == 2
        assert res["forcing_mode"] == mode
        assert res["resampling_active"] == 1.0
        assert res["packed_samples"] >= 2.0
        assert (out_dir / "checkpoints" / f"step-{2:07d}" / "COMPLETE.json").is_file()

        if mode == "single_chunk_tf":
            cfg_res = copy.deepcopy(cfg)
            cfg_res["train"]["max_steps"] = 4
            cfg_res["checkpoint"].pop("initialization", None)
            cfg_res["checkpoint"]["resume_from"] = str(out_dir)
            res2 = run_training(cfg_res, model_builder=_tiny_builder)
            assert res2["step"] == 4
            assert (out_dir / "checkpoints" / f"step-{4:07d}" / "COMPLETE.json").is_file()

    rc = cli_main(
        [
            "data",
            "inspect-video",
            str(data_dir / "index.train.jsonl.gz"),
            "--stage",
            "stage1p5",
            "--forcing-mode",
            "single_chunk_tf",
            "--max-tokens-per-rank",
            "550",
            "--sp-size",
            "1",
            "--latent-height",
            "4",
            "--latent-width",
            "4",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    sim = report["sequence_packing_simulation"]
    assert sim["stage"] == "stage1p5"
    assert sim["forcing_mode"] == "single_chunk_tf"
    assert sim["oversize_samples"] == 0
