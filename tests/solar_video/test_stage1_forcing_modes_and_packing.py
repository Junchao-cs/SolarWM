"""Rigorous verification of Stage 1 forcing modes (Upgraded DF / Single-Chunk TF / Parallel TF)
and variable-length multi-video causal sequence packing.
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
    PackedPreencodedStream,
    PreencodedSample,
    PreencodedStream,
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
    audio_edge,
    audio_latents_for_video,
    latent_frames_to_pixel_frames,
)
from solar.backends.solar_video.modeling.layout import (
    CLEAN_ROLE,
    CONDITION_ROLE,
    NOISY_ROLE,
    build_causal_joint_layout,
    build_packed_causal_joint_layout,
    estimate_causal_tokens,
    patchify_video,
)
from solar.backends.solar_video.modeling.lora import inject_lora
from solar.backends.solar_video.modeling.transformer import build_synthetic_minimax_h3_model
from solar.backends.solar_video.training import Stage1Core, run_training, supervised_mean_scale
from solar.cli import main as cli_main
from solar.errors import ConfigurationError


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_fp32_stage1_model(*, enable_anyflow: bool = False) -> tuple[Any, Any]:
    torch.manual_seed(3030)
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
    if enable_anyflow:
        base.enable_anyflow_conditioning(gate=0.25)
    wrapped, lora = inject_lora(
        base,
        {"type": "lora", "target": "block_qkvo_ffn", "rank": 4, "alpha": 4},
    )
    gen = torch.Generator().manual_seed(808)
    for param in wrapped.parameters():
        param.data = param.data.float()
    with torch.no_grad():
        for param in lora.parameters:
            param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.1)
    return wrapped, lora


def _make_stage1_variable_samples() -> list[PreencodedSample]:
    gen = torch.Generator().manual_seed(4321)
    specs = [
        # (sample_id, latent_frames -> chunks, tags, has_audio)
        ("s1_1chunk_7lat", 7, [1, 0, 0, 1, 1], True),
        ("s1_3chunks_17lat_silent", 17, [1, 1, 0, 0, 0, 1, 1, 1], False),
        # 52 latents -> 10 chunks (audio_edge(10)=283 > 263 reference silence!)
        ("s1_10chunks_52lat", 52, [1, 0, 0, 0, 1, 1, 1, 1, 1], True),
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


def test_block_lower_triangular_layouts_and_token_estimates() -> None:
    """Verify exact token counts and block lower-triangular visibility across all 3 modes."""

    tags = [1, 0, 0, 1, 1]
    total_chunks = 6

    # 1. parallel_tf duplicates clean + noisy streams:
    ptf = build_causal_joint_layout(
        tags, chunks=total_chunks, current_only=False, height=4, width=4, max_prior_clean_chunks=8
    )
    assert len(ptf.tags) == estimate_causal_tokens(
        len(tags), total_chunks, 4, 4, forcing_mode="parallel_tf"
    )

    # 2. upgraded_df has constant 1x length across all split points s = 0 .. C-1:
    df_expected = estimate_causal_tokens(len(tags), total_chunks, 4, 4, forcing_mode="upgraded_df")
    assert df_expected < len(ptf.tags)
    for split_s in range(total_chunks):
        df_layout = build_causal_joint_layout(
            tags,
            chunks=total_chunks,
            num_clean_chunks=split_s,
            lower_triangular=True,
            height=4,
            width=4,
            max_prior_clean_chunks=8,
        )
        assert len(df_layout.tags) == df_expected
        # Segment 0 is CONDITION; segments 1..total_chunks are chunk_0..chunk_{C-1}.
        # Under W9 (max_prior=8 >= 6), every chunk segment c has one prefix span (0, stop)!
        assert len(df_layout.plan.segments) == 1 + total_chunks
        cond_start, cond_stop, cond_spans, _, _ = df_layout.plan.segments[0]
        assert int(df_layout.roles[cond_start]) == CONDITION_ROLE
        assert cond_spans == ((0, cond_stop),)
        for c in range(total_chunks):
            seg_start, seg_stop, spans, _, _ = df_layout.plan.segments[c + 1]
            expected_role = CLEAN_ROLE if c < split_s else NOISY_ROLE
            assert int(df_layout.roles[seg_start]) == expected_role
            assert int(df_layout.chunks[seg_start]) == c
            assert spans == ((0, seg_stop),)

    # 3. single_chunk_tf truncates document to k + 1 chunks and only supervises chunk k:
    for k in range(total_chunks):
        stf_layout = build_causal_joint_layout(
            tags,
            chunks=k + 1,
            num_clean_chunks=k,
            lower_triangular=True,
            height=4,
            width=4,
            max_prior_clean_chunks=8,
        )
        assert len(stf_layout.tags) == estimate_causal_tokens(
            len(tags), total_chunks, 4, 4, forcing_mode="single_chunk_tf", sampled_chunk=k
        )
        assert len(stf_layout.plan.segments) == 1 + (k + 1)
        last_start, last_stop, last_spans, _, _ = stf_layout.plan.segments[-1]
        assert int(stf_layout.roles[last_start]) == NOISY_ROLE
        assert int(stf_layout.chunks[last_start]) == k
        assert last_spans == ((0, last_stop),)

    # 4. Sliding window W6 (max_prior=5) on 9 chunks in upgraded_df:
    df_w6 = build_causal_joint_layout(
        tags,
        chunks=9,
        num_clean_chunks=2,
        lower_triangular=True,
        height=4,
        width=4,
        max_prior_clean_chunks=5,
    )
    # Chunk 8 (segment 9) sees CONDITION + chunks 3..8 (which mixes clean/noisy chunks 3..8!):
    c8_spans = df_w6.plan.segments[9][2]
    visible_chunks: set[int] = set()
    for a, b in c8_spans:
        chunk_ids = df_w6.chunks[a:b]
        visible_chunks.update(int(x) for x in chunk_ids[chunk_ids >= 0].tolist())
    assert visible_chunks == {3, 4, 5, 6, 7, 8}


def test_strict_causal_and_cross_sample_non_leakage() -> None:
    """Perturbing a future noisy chunk or a neighbor sample must change earlier outputs by 0.0."""

    wrapped, _lora = _make_fp32_stage1_model()
    wrapped.eval()

    tags_a = torch.tensor([1, 0, 0, 1], dtype=torch.long)
    tags_b = torch.tensor([1, 0, 1, 1, 1], dtype=torch.long)
    # Pack two samples under upgraded_df:
    # Sample A: 4 chunks, split s=1 (chunk 0 clean; chunks 1, 2, 3 noisy)
    # Sample B: 2 chunks, split s=0 (chunks 0, 1 noisy)
    packed = build_packed_causal_joint_layout(
        [(tags_a.numpy(), 4, 1), (tags_b.numpy(), 2, 0)],
        forcing_mode="upgraded_df",
        height=4,
        width=4,
        max_prior_clean_chunks=8,
        pad_to_length=950,
    ).to(torch.device("cpu"))

    gen = torch.Generator().manual_seed(55)
    p_a = torch.randn((1, 4, 32), generator=gen)
    p_b = torch.randn((1, 5, 32), generator=gen)
    anc_a = patchify_video(torch.randn((1, 24, 1, 4, 4), generator=gen))
    anc_b = patchify_video(torch.randn((1, 24, 1, 4, 4), generator=gen))

    clean_v_a = torch.randn((1, 24, 5, 4, 4), generator=gen)
    noisy_v_a1 = torch.randn((1, 24, 15, 4, 4), generator=gen)  # chunks 1, 2, 3
    clean_a_a = torch.randn((1, 2, audio_edge(1), 32), generator=gen)
    noisy_a_a1 = torch.randn((1, 2, audio_edge(4) - audio_edge(1), 32), generator=gen)

    noisy_v_b1 = torch.randn((1, 24, 10, 4, 4), generator=gen)
    noisy_a_b1 = torch.randn((1, 2, audio_edge(2), 32), generator=gen)

    def _run(nv_a: torch.Tensor, nv_b: torch.Tensor, pb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        v_rows = torch.cat(
            (
                anc_a,
                patchify_video(clean_v_a),
                patchify_video(nv_a),
                anc_b,
                patchify_video(nv_b),
            ),
            dim=1,
        )
        a_rows = torch.cat(
            (clean_a_a.flatten(1, 2), noisy_a_a1.flatten(1, 2), noisy_a_b1.flatten(1, 2)),
            dim=1,
        )
        t, _r, idx = packed.times(
            [torch.full((15,), 0.4), torch.full((10,), 0.6)],
            [
                torch.full((audio_edge(4) - audio_edge(1),), 0.5),
                torch.full((audio_edge(2),), 0.7),
            ],
        )
        with torch.no_grad():
            vp, _ap = wrapped(
                hidden_states=v_rows,
                audio_hidden_states=a_rows,
                encoder_hidden_states=torch.cat((p_a, pb), dim=1),
                timestep=t,
                timestep_indices=idx,
                return_dict=False,
                **packed.transformer_kwargs(),
            )
        out_a = vp[:, packed.noisy_video_output_slices[0]]
        out_b = vp[:, packed.noisy_video_output_slices[1]]
        return out_a, out_b

    base_a, base_b = _run(noisy_v_a1, noisy_v_b1, p_b)

    # Perturb Sample A's LAST noisy chunk (chunk 3 = frames 10..15 of nv_a) AND Sample B completely:
    nv_a_perturbed = noisy_v_a1.clone()
    nv_a_perturbed[:, :, 10:15] += 500.0
    nv_b_perturbed = noisy_v_b1 + 500.0
    pb_perturbed = p_b + 500.0

    pert_a, pert_b = _run(nv_a_perturbed, nv_b_perturbed, pb_perturbed)

    # Sample A's earlier noisy chunks (chunks 1 & 2 = first 10 frames * 4 rows/frame = 40 rows)
    # must NOT change at all when chunk 3 or Sample B is perturbed!
    assert torch.allclose(base_a[:, :40], pert_a[:, :40], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(base_a[:, 40:], pert_a[:, 40:])
    assert not torch.allclose(base_b, pert_b)


@pytest.mark.parametrize(
    ("forcing_mode", "objective", "inv_mode", "loss_reduction"),
    [
        ("upgraded_df", "flow_matching", "image_only", "sample_mean"),
        ("upgraded_df", "anyflow_forward_map", None, "sample_mean"),
        ("single_chunk_tf", "flow_matching", "cached_empty", "token_mean"),
        ("single_chunk_tf", "anyflow_forward_map", None, "sample_mean"),
        ("parallel_tf", "flow_matching", "image_only", "sample_mean"),
    ],
)
def test_stage1_packed_vs_unpacked_exact_loss_and_gradient_parity(
    forcing_mode: str,
    objective: str,
    inv_mode: str | None,
    loss_reduction: str,
) -> None:
    """Prove packed Stage 1 (unpadded and padded) equals individual single-sample training."""

    use_anyflow = objective == "anyflow_forward_map"
    wrapped, lora = _make_fp32_stage1_model(enable_anyflow=use_anyflow)
    silence = torch.linspace(-0.1, 0.1, steps=2 * 32 * 263, dtype=torch.float32).reshape(2, 32, 263)
    uc_embeds = torch.randn((5, 32), dtype=torch.bfloat16)
    uc_tags = torch.ones((5,), dtype=torch.long)

    samples = _make_stage1_variable_samples()
    seeds = [311, 419, 523]
    # Note: in single_chunk_tf / upgraded_df, whether a sample has supervised audio depends on
    # sample.has_audio (all chunks of has_audio samples have valid=1.0 here):
    audio_count = sum(1.0 for s in samples if s.has_audio)
    sup_scale = supervised_mean_scale(
        sample_count=float(len(samples)), supervised_weight=audio_count
    )

    train_cfg: dict[str, Any] = {
        "stage": "stage1",
        "causal_mode": "teacher_forcing",
        "forcing_mode": forcing_mode,
        "objective": objective,
        "audio_loss_weight": 0.35,
        "audio_loss_normalization": "supervised_mean",
        "video_timestep_shift": 12.0,
        "audio_timestep_shift": 3.0,
        "keyframe_noise_augmentation": 0.999,
        "diffusion_ratio": 0.5,
        "consistency_ratio": 0.25,
        "finite_difference_epsilon": 5.0,
    }
    if inv_mode is not None:
        train_cfg["inverse_cfg"] = {
            "enabled": True,
            "uncond_mode": inv_mode,
            "scale": 3.5,
            "audio_scale": 2.5,
            "sigma_min": 0.0,
            "drop_text_prob": 0.3 if inv_mode == "image_only" else 0.0,
        }

    core = Stage1Core(
        wrapped,
        silence,
        torch.device("cpu"),
        train_cfg,
        train_target_latents=45,
        latent_channels=24,
        latent_height=4,
        latent_width=4,
        max_prior_clean_chunks=8,
        audio_enabled=True,
        uncond_prompt_embeds=uc_embeds if inv_mode == "cached_empty" else None,
        uncond_text_token_tags=uc_tags if inv_mode == "cached_empty" else None,
        loss_reduction=loss_reduction,
    )
    core.update_audio_scale = sup_scale

    # 1. Reference unpacked single-sample runs:
    # Note: for token_mean in single_chunk_tf, every sample supervises 1 chunk (20 video tokens),
    # so token_mean weight == 1/N == sample_mean weight!
    for p in lora.parameters:
        p.grad = None
    n_samples = float(len(samples))
    ref_loss = 0.0
    for sample, sd in zip(samples, seeds, strict=True):
        li = core.forward_loss(sample, noise_seed=sd)
        scaled = li / n_samples
        scaled.backward()
        ref_loss += float(scaled.detach().item())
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
    active_toks = int(core.last_losses["packed_active_tokens"])

    # 3. Packed WITH arbitrary odd trailing padding (+113 tokens):
    for p in lora.parameters:
        p.grad = None
    loss_padded = core.forward_packed_loss(
        samples,
        sample_noise_seeds=seeds,
        pad_to_tokens=active_toks + 113,
        loss_reduction=loss_reduction,
    )
    loss_padded.backward()
    padded_grads = {k: p.grad.detach().clone() for k, p in lora.parameter_by_key.items()}

    assert core.last_losses["packed_padded_tokens"] == float(active_toks + 113)
    assert pytest.approx(float(loss_unpadded.item()), rel=1e-5, abs=1e-5) == ref_loss
    assert pytest.approx(float(loss_padded.item()), rel=1e-5, abs=1e-5) == ref_loss

    for key, rg in ref_grads.items():
        assert torch.allclose(rg, unpadded_grads[key], atol=1e-4, rtol=1e-4), (
            f"[{forcing_mode}/{objective}] unpadded grad mismatch at {key}: "
            f"{(rg - unpadded_grads[key]).abs().max().item()}"
        )
        assert torch.allclose(rg, padded_grads[key], atol=1e-4, rtol=1e-4), (
            f"[{forcing_mode}/{objective}] padded grad mismatch at {key}: "
            f"{(rg - padded_grads[key]).abs().max().item()}"
        )


def _sp2_stage1_worker(rank: int, port: int, pad_extra: int, out_file: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        init_sequence_parallel(2)
        wrapped, lora = _make_fp32_stage1_model()
        silence = torch.zeros((2, 32, 263), dtype=torch.float32)
        samples = _make_stage1_variable_samples()[:2]
        active = sum(
            compute_sample_causal_tokens(
                s, latent_height=4, latent_width=4, forcing_mode="upgraded_df"
            )
            for s in samples
        )
        pad_to = (active + pad_extra) if pad_extra > 0 else None

        core = Stage1Core(
            wrapped,
            silence,
            torch.device("cpu"),
            {
                "stage": "stage1",
                "causal_mode": "teacher_forcing",
                "forcing_mode": "upgraded_df",
                "objective": "flow_matching",
                "audio_loss_weight": 0.5,
                "inverse_cfg": {
                    "enabled": True,
                    "uncond_mode": "image_only",
                    "scale": 3.0,
                    "sigma_min": 0.0,
                },
            },
            train_target_latents=45,
            latent_height=4,
            latent_width=4,
            max_prior_clean_chunks=8,
        )
        for p in lora.parameters:
            p.grad = None
        loss = core.forward_packed_loss(
            samples, sample_noise_seeds=[701, 702], pad_to_tokens=pad_to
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


@pytest.mark.parametrize("pad_extra", [0, 67])
def test_stage1_ulysses_sp2_packed_df_matches_sp1(tmp_path: Path, pad_extra: int) -> None:
    reset_sequence_parallel()
    wrapped, lora = _make_fp32_stage1_model()
    silence = torch.zeros((2, 32, 263), dtype=torch.float32)
    samples = _make_stage1_variable_samples()[:2]
    active = sum(
        compute_sample_causal_tokens(s, latent_height=4, latent_width=4, forcing_mode="upgraded_df")
        for s in samples
    )
    pad_to = (active + pad_extra) if pad_extra > 0 else None

    core_sp1 = Stage1Core(
        wrapped,
        silence,
        torch.device("cpu"),
        {
            "stage": "stage1",
            "causal_mode": "teacher_forcing",
            "forcing_mode": "upgraded_df",
            "objective": "flow_matching",
            "audio_loss_weight": 0.5,
            "inverse_cfg": {
                "enabled": True,
                "uncond_mode": "image_only",
                "scale": 3.0,
                "sigma_min": 0.0,
            },
        },
        train_target_latents=45,
        latent_height=4,
        latent_width=4,
        max_prior_clean_chunks=8,
    )
    for p in lora.parameters:
        p.grad = None
    loss_sp1 = core_sp1.forward_packed_loss(
        samples, sample_noise_seeds=[701, 702], pad_to_tokens=pad_to
    )
    loss_sp1.backward()
    sp1_grads = {k: p.grad.detach().clone() for k, p in lora.parameter_by_key.items()}

    out_pt = tmp_path / f"s1_sp2_{pad_extra}.pt"
    port = _free_port()
    mp.spawn(_sp2_stage1_worker, args=(port, pad_extra, str(out_pt)), nprocs=2, join=True)
    reset_sequence_parallel()

    payload = torch.load(out_pt, map_location="cpu", weights_only=True)
    assert pytest.approx(payload["loss"], rel=1e-5, abs=1e-5) == float(loss_sp1.item())
    for key, rg in sp1_grads.items():
        assert torch.allclose(payload["grads"][key], rg, atol=1e-4, rtol=1e-4)


def _create_stage1_varlen_dataset(root: Path) -> Path:
    torch.manual_seed(88)
    data_dir = root / "s1_varlen_data"
    silence_path = data_dir / "silence" / "silence.safetensors"
    silence_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {"silence_158f": torch.zeros((2, 32, 263), dtype=torch.bfloat16)},
        str(silence_path),
    )

    # Valid Stage 1 5n+2 lengths (>= 7): 7 (1 chunk), 12 (2 chunks), 22 (4 chunks), 47 (9 chunks)
    lengths = [7, 12, 22, 47, 7, 12]
    shard_items: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    rows: list[IndexRow] = []
    for idx, t_lat in enumerate(lengths):
        sid = f"s1_clip_{idx:03d}_{t_lat}lat"
        a_steps = audio_latents_for_video(latent_frames_to_pixel_frames(t_lat))
        has_aud = idx % 2 == 0
        tags = torch.tensor([1, 1, 0, 0, 0, 1, 1], dtype=torch.long)
        tensors: dict[str, Any] = {
            "prompt_embeds": torch.randn((7, 32), dtype=torch.bfloat16),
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
            "caption": f"s1 {t_lat}",
            "has_audio": has_aud,
            "encoded_latents": t_lat,
            "audio_steps": a_steps,
            "prompt_tokens": 7,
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
                prompt_tokens=7,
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


def test_end_to_end_stage1_all_three_modes_packed_resume_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = _create_stage1_varlen_dataset(tmp_path)

    # First run 1-step Stage 0.5 to produce an initializer checkpoint for Stage 1:
    s0p5_out = tmp_path / "runs" / "init_s0p5"
    base_cfg: dict[str, Any] = {
        "schema": "solarwm.run.v1",
        "action": "train",
        "name": "tiny-init-s0p5",
        "model": {
            "family": "solar_video",
            "architecture": "minimax-h3-tiny",
            "checkpoint_path": "models/tiny",
            "training_mode": "lora",
            "torch_dtype": "bfloat16",
            "num_frames_per_block": 5,
            "max_prior_clean_chunks": 8,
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
            "gradient_accumulation_steps": 1,
            "global_batch_size": 1,
            "max_steps": 1,
            "sequence_packing": {
                "enabled": True,
                "max_tokens_per_rank": 800,
                "pad_to_max_tokens": True,
            },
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
            "pixel_frames": 158,
            "latent_frames": 47,
            "match_sample_latents": True,
            "num_inference_steps": 2,
            "validate_every_steps": 0,
            "smoke_step": 0,
            "passes": ["live"],
        },
        "checkpoint": {
            "save_every_steps": 1,
            "save_optimizer": True,
            "ema": {"enabled": True, "decay": 0.9, "start_step": 0, "update_every_steps": 1},
        },
        "runtime": {"output_dir": str(s0p5_out)},
    }
    run_training(base_cfg, model_builder=_tiny_builder)

    # Verify Stage 1 defaults to forcing_mode == "upgraded_df" when omitted!
    s1_default = copy.deepcopy(base_cfg)
    s1_default["train"]["stage"] = "stage1"
    s1_default["train"]["causal_mode"] = "teacher_forcing"
    s1_default["data"]["train_target_latents"] = 45
    s1_default["checkpoint"]["initialization"] = {
        "student": {"path": str(s0p5_out), "weight_source": "ema", "stage": "stage0p5"}
    }
    contract_def = validate_config(s1_default)
    assert contract_def.forcing_mode == "upgraded_df"

    # Run all 3 Stage 1 forcing modes with variable-length sequence packing
    # (and test checkpoint resume on single_chunk_tf):
    for mode, budget in (
        ("upgraded_df", 750),
        ("single_chunk_tf", 750),
        ("parallel_tf", 1500),
    ):
        run_dir = tmp_path / "runs" / f"s1_{mode}"
        s1_cfg = copy.deepcopy(s1_default)
        s1_cfg["name"] = f"tiny-s1-{mode}"
        if mode != "upgraded_df":
            s1_cfg["train"]["forcing_mode"] = mode
        s1_cfg["train"]["max_steps"] = 2
        s1_cfg["train"]["sequence_packing"] = {
            "enabled": True,
            "max_tokens_per_rank": budget,
            "pad_to_max_tokens": True,
            "packing_buffer_size": 6,
            "max_samples_per_pack": 4,
        }
        s1_cfg["train"]["inverse_cfg"] = {
            "enabled": True,
            "uncond_mode": "image_only",
            "scale": 3.0,
            "sigma_min": 0.0,
        }
        s1_cfg["validation"]["validate_every_steps"] = 2
        s1_cfg["checkpoint"]["save_every_steps"] = 2
        s1_cfg["runtime"]["output_dir"] = str(run_dir)

        res = run_training(s1_cfg, model_builder=_tiny_builder)
        assert res["step"] == 2
        assert res["forcing_mode"] == mode
        assert res["packed_samples"] >= 1.0
        assert res["supervised_chunks"] >= 1.0

        if mode == "single_chunk_tf":
            # Resume single_chunk_tf from step 2 -> 4 (verifies sampled_chunk buffer state restore):
            s1_res = copy.deepcopy(s1_cfg)
            s1_res["train"]["max_steps"] = 4
            s1_res["checkpoint"].pop("initialization", None)
            s1_res["checkpoint"]["resume_from"] = str(run_dir)
            res_resumed = run_training(s1_res, model_builder=_tiny_builder)
            assert res_resumed["step"] == 4

    # Verify PackedPreencodedStream exact resume determinism on single_chunk_tf:
    dcfg = s1_default["data"]
    p1 = PackedPreencodedStream(
        PreencodedStream(dcfg, split="train", default_min_encoded_latents=7),
        token_budget=750,
        latent_height=4,
        latent_width=4,
        stage="stage1",
        forcing_mode="single_chunk_tf",
        packing_buffer_size=6,
    )
    _ = [p1.next() for _ in range(2)]
    st = p1.state_dict()
    tail1 = [
        ([s.sample_id for s in b.samples], b.sampled_chunks, b.active_tokens)
        for b in (p1.next() for _ in range(4))
    ]
    p1.close()

    p2 = PackedPreencodedStream(
        PreencodedStream(dcfg, split="train", default_min_encoded_latents=7),
        token_budget=750,
        latent_height=4,
        latent_width=4,
        stage="stage1",
        forcing_mode="single_chunk_tf",
        packing_buffer_size=6,
    )
    p2.load_state_dict(st)
    tail2 = [
        ([s.sample_id for s in b.samples], b.sampled_chunks, b.active_tokens)
        for b in (p2.next() for _ in range(4))
    ]
    p2.close()
    assert tail1 == tail2

    # CLI token simulation across all 3 Stage 1 modes confirms token ordering:
    # parallel_tf max_tokens > upgraded_df max_tokens >= single_chunk_tf max_tokens
    max_by_mode: dict[str, int] = {}
    for mode in ("parallel_tf", "upgraded_df", "single_chunk_tf"):
        rc = cli_main(
            [
                "data",
                "inspect-video",
                str(data_dir / "index.train.jsonl.gz"),
                "--stage",
                "stage1",
                "--forcing-mode",
                mode,
                "--max-tokens-per-rank",
                "1500",
                "--latent-height",
                "4",
                "--latent-width",
                "4",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        max_by_mode[mode] = int(payload["sequence_packing_simulation"]["sample_tokens_max"])
    assert max_by_mode["parallel_tf"] > max_by_mode["upgraded_df"]
    assert max_by_mode["upgraded_df"] >= max_by_mode["single_chunk_tf"]

    # Invalid forcing_mode rejected:
    bad_mode = copy.deepcopy(s1_default)
    bad_mode["train"]["forcing_mode"] = "unknown_tf"
    with pytest.raises(ConfigurationError, match="forcing_mode"):
        validate_config(bad_mode)
