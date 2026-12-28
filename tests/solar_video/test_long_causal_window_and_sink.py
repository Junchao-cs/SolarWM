"""Contract tests for full causal training window, whole-chunk budget cropping,
and compacted W6 + 3-frame Video Sink streaming rollout.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from solar.backends.solar_video.config import validate_config
from solar.backends.solar_video.data import (
    IndexRow,
    PackedPreencodedStream,
    PreencodedSample,
    PreencodedStream,
    build_encoder_contract,
    write_index,
    write_tar_shard,
)
from solar.backends.solar_video.modeling.geometry import (
    audio_edge,
    audio_latents_for_video,
    latent_frames_to_pixel_frames,
)
from solar.backends.solar_video.modeling.layout import (
    CLEAN_ROLE,
    NOISY_ROLE,
    build_causal_joint_layout,
    estimate_causal_tokens,
)
from solar.backends.solar_video.modeling.lora import inject_lora
from solar.backends.solar_video.modeling.transformer import build_synthetic_minimax_h3_model
from solar.backends.solar_video.training import Stage1Core
from solar.errors import ConfigurationError, DataContractError

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "configs" / "solar_video_audio"


def _make_fp32_causal_model() -> tuple[Any, Any]:
    torch.manual_seed(4096)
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
    gen = torch.Generator().manual_seed(612)
    for param in wrapped.parameters():
        param.data = param.data.float()
    with torch.no_grad():
        for param in lora.parameters:
            param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.1)
    return wrapped, lora


def _make_long_sample(sample_id: str, chunks: int, *, seed: int = 17) -> PreencodedSample:
    gen = torch.Generator().manual_seed(seed)
    t_lat = 5 * chunks + 2
    a_steps = audio_latents_for_video(latent_frames_to_pixel_frames(t_lat))
    tags = torch.tensor([1, 0, 0, 1, 1], dtype=torch.long)
    return PreencodedSample(
        sample_id=sample_id,
        prompt_embeds=torch.randn((5, 32), generator=gen, dtype=torch.bfloat16),
        text_token_tags=tags,
        anchor_latents=torch.randn((24, 1, 4, 4), generator=gen, dtype=torch.bfloat16),
        target_latents=torch.randn((24, t_lat, 4, 4), generator=gen, dtype=torch.bfloat16),
        has_audio=True,
        audio_latents=torch.randn((2, 32, a_steps), generator=gen, dtype=torch.bfloat16),
        audio_valid_fraction=torch.ones((a_steps,), dtype=torch.float32),
    )


def test_canonical_varlen_causal_configs_and_validator_bounds() -> None:
    for fname in (
        "stage1-varlen-df-inversecfg-audio-lora384-sp2.yaml",
        "stage1p5-varlen-rf-df-inversecfg-audio-lora384-sp2.yaml",
    ):
        cfg = yaml.safe_load((EXAMPLES_DIR / fname).read_text(encoding="utf-8"))
        contract = validate_config(cfg)
        assert cfg["model"]["causal_training_history"] == "full"
        assert cfg["model"]["rollout_max_prior_clean_chunks"] == 5
        assert cfg["model"]["video_sink_latents"] == 3
        assert contract.sequence_packing is not None
        assert contract.sequence_packing.oversize_policy == "crop_chunks"

    bad_sink = yaml.safe_load(
        (EXAMPLES_DIR / "stage1-varlen-df-inversecfg-audio-lora384-sp2.yaml").read_text(
            encoding="utf-8"
        )
    )
    bad_sink["model"]["video_sink_latents"] = 6
    with pytest.raises(ConfigurationError, match="video_sink_latents"):
        validate_config(bad_sink)

    bad_hist = yaml.safe_load(
        (EXAMPLES_DIR / "stage0p5-varlen-inversecfg-audio-lora384-sp2.yaml").read_text(
            encoding="utf-8"
        )
    )
    bad_hist["model"]["causal_training_history"] = "full"
    with pytest.raises(ConfigurationError, match="causal_training_history"):
        validate_config(bad_hist)


def test_crop_chunks_oversize_policy_across_stages_and_resume(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(101)
    shard_items: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    rows: list[IndexRow] = []
    # Mix 2-chunk (12 latents) and 12-chunk (62 latents, oversize for 5-chunk budget) clips:
    for idx, t_lat in enumerate([62, 12, 62, 17, 62, 12]):
        sid = f"var_{idx:02d}_{t_lat}lat"
        a_steps = audio_latents_for_video(latent_frames_to_pixel_frames(t_lat))
        tensors: dict[str, Any] = {
            "prompt_embeds": torch.randn((5, 32), generator=gen, dtype=torch.bfloat16),
            "text_token_tags": torch.tensor([1, 0, 0, 1, 1], dtype=torch.long),
            "anchor_latents": torch.randn((24, 1, 4, 4), generator=gen, dtype=torch.bfloat16),
            "target_latents": torch.randn((24, t_lat, 4, 4), generator=gen, dtype=torch.bfloat16),
            "has_audio": torch.tensor([True]),
            "audio_latents": torch.randn((2, 32, a_steps), generator=gen, dtype=torch.bfloat16),
            "audio_valid_fraction": torch.ones((a_steps,), dtype=torch.float32),
        }
        meta = {
            "sample_id": sid,
            "has_audio": True,
            "encoded_latents": t_lat,
            "audio_steps": a_steps,
            "prompt_tokens": 5,
        }
        shard_items[sid] = (tensors, meta)
        rows.append(
            IndexRow(
                sample_id=sid,
                shard="shards/train-00000.tar",
                key=sid,
                has_audio=True,
                encoded_latents=t_lat,
                audio_steps=a_steps,
                prompt_tokens=5,
            )
        )

    write_tar_shard(tmp_path / "shards" / "train-00000.tar", shard_items)
    write_index(tmp_path / "index.train.jsonl.gz", rows)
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
    (tmp_path / "encoder-contract.json").write_text(json.dumps(contract), encoding="utf-8")

    data_cfg = {
        "variable_length": True,
        "transport": {"kind": "local", "root": str(tmp_path)},
        "index_root": str(tmp_path),
        "train_index": "index.train.jsonl.gz",
        "test_index": "index.train.jsonl.gz",
        "encoder_contract_path": str(tmp_path / "encoder-contract.json"),
        "pixel_frames": 158,
        "encoded_latents": 47,
        "height": 64,
        "width": 64,
        "latent_channels": 24,
        "latent_height": 4,
        "latent_width": 4,
        "seed": 42,
    }

    # Exact budget for 5 causal chunks under upgraded_df (5 text + 4 anchor + 5*(20 + 2*~28.3)):
    budget_5c = estimate_causal_tokens(5, 5, 4, 4, forcing_mode="upgraded_df")
    budget_6c = estimate_causal_tokens(5, 6, 4, 4, forcing_mode="upgraded_df")
    assert budget_5c < budget_6c

    p1 = PackedPreencodedStream(
        PreencodedStream(data_cfg, split="train", default_min_encoded_latents=7),
        token_budget=budget_5c + 10,
        latent_height=4,
        latent_width=4,
        stage="stage1p5",
        forcing_mode="upgraded_df",
        packing_buffer_size=4,
        oversize_policy="crop_chunks",
    )
    first_pack = p1.next()
    assert first_pack.active_tokens <= budget_5c + 10
    assert p1.cropped_oversize >= 1
    for s in first_pack.samples:
        assert s.target_latents is not None
        obs_lat = int(s.target_latents.shape[1])
        assert obs_lat <= 5 * 5 + 2
        assert (obs_lat - 2) % 5 == 0
        assert s.audio_latents is not None
        assert int(s.audio_latents.shape[-1]) == audio_latents_for_video(
            latent_frames_to_pixel_frames(obs_lat)
        )

    st = p1.state_dict()
    tail_1 = [
        ([(s.sample_id, int(s.target_latents.shape[1])) for s in b.samples], b.active_tokens)
        for b in (p1.next() for _ in range(3))
    ]
    p1.close()

    p2 = PackedPreencodedStream(
        PreencodedStream(data_cfg, split="train", default_min_encoded_latents=7),
        token_budget=budget_5c + 10,
        latent_height=4,
        latent_width=4,
        stage="stage1p5",
        forcing_mode="upgraded_df",
        packing_buffer_size=4,
        oversize_policy="crop_chunks",
    )
    p2.load_state_dict(st)
    tail_2 = [
        ([(s.sample_id, int(s.target_latents.shape[1])) for s in b.samples], b.active_tokens)
        for b in (p2.next() for _ in range(3))
    ]
    p2.close()
    assert tail_1 == tail_2

    # If budget is smaller than even 1 causal chunk, crop_chunks fails closed with DataContractError
    too_small = PackedPreencodedStream(
        PreencodedStream(data_cfg, split="train", default_min_encoded_latents=7),
        token_budget=20,
        latent_height=4,
        latent_width=4,
        stage="stage1",
        forcing_mode="upgraded_df",
        packing_buffer_size=2,
        oversize_policy="crop_chunks",
    )
    with pytest.raises(DataContractError, match="exceeds packed sequence budget"):
        too_small.next()
    too_small.close()


def test_full_causal_training_history_stage1_and_stage1p5_parity() -> None:
    model, lora = _make_fp32_causal_model()
    silence = torch.zeros((2, 32, 263), dtype=torch.float32)
    long_clip = _make_long_sample("long_10c", chunks=10, seed=77)
    short_clip = _make_long_sample("short_3c", chunks=3, seed=88)

    # 1. Verify full causal history makes chunk 9 attend all the way back to chunk 0 (even when
    # max_prior_clean_chunks=4), while windowed mode truncates chunk 9 to chunks 5..9:
    core_win = Stage1Core(
        model,
        silence,
        torch.device("cpu"),
        {"stage": "stage1", "causal_mode": "teacher_forcing", "forcing_mode": "upgraded_df"},
        train_target_latents=45,
        latent_height=4,
        latent_width=4,
        max_prior_clean_chunks=4,
        causal_training_history="windowed",
    )
    core_full = Stage1Core(
        model,
        silence,
        torch.device("cpu"),
        {"stage": "stage1", "causal_mode": "teacher_forcing", "forcing_mode": "upgraded_df"},
        train_target_latents=45,
        latent_height=4,
        latent_width=4,
        max_prior_clean_chunks=4,
        causal_training_history="full",
    )
    inp = core_full._inputs(long_clip, torch.Generator().manual_seed(1))
    lay_win = core_win.layout(inp, chunks=10, num_clean_chunks=5, lower_triangular=True)
    lay_full = core_full.layout(inp, chunks=10, num_clean_chunks=5, lower_triangular=True)

    def _seen_chunks(lay: Any, seg_idx: int) -> set[int]:
        out: set[int] = set()
        for a, b in lay.plan.segments[seg_idx][2]:
            c_arr = lay.chunks[a:b]
            out.update(int(c) for c in c_arr[c_arr >= 0].tolist())
        return out

    assert _seen_chunks(lay_win, 10) == {5, 6, 7, 8, 9}
    assert _seen_chunks(lay_full, 10) == set(range(10))

    # 2. Stage 1.5 Resampling Forcing with causal_training_history='full' over 10 chunks:
    # kv_cache=True matches kv_cache=False AND packed matches unpacked loss & gradients!
    def _make_rf_cfg(use_kv: bool) -> dict[str, Any]:
        return {
            "stage": "stage1p5",
            "causal_mode": "resampling_forcing",
            "forcing_mode": "upgraded_df",
            "objective": "flow_matching",
            "audio_loss_weight": 0.4,
            "audio_loss_normalization": "sample_mean",
            "resampling_forcing": {
                "enabled": True,
                "num_steps": 2,
                "timestep_mode": "per_chunk",
                "resampling_prob": 1.0,
                "kv_cache": use_kv,
            },
        }

    model.eval()
    rf_kv = Stage1Core(
        model,
        silence,
        torch.device("cpu"),
        _make_rf_cfg(True),
        train_target_latents=45,
        latent_height=4,
        latent_width=4,
        max_prior_clean_chunks=4,
        causal_training_history="full",
    )
    rf_uncached = Stage1Core(
        model,
        silence,
        torch.device("cpu"),
        _make_rf_cfg(False),
        train_target_latents=45,
        latent_height=4,
        latent_width=4,
        max_prior_clean_chunks=4,
        causal_training_history="full",
    )
    with torch.no_grad():
        # presampled_chunk=8 resamples 8 clean chunks (exceeding max_prior_clean_chunks=4!)
        l_kv = rf_kv.forward_loss(long_clip, noise_seed=901, presampled_chunk=8)
        l_ref = rf_uncached.forward_loss(long_clip, noise_seed=901, presampled_chunk=8)
    assert torch.allclose(l_kv, l_ref, atol=1e-4, rtol=1e-4)

    # Packed vs unpacked gradient parity with full causal history:
    pair = [long_clip, short_clip]
    seeds = [901, 902]
    presampled = (8, 2)
    for p in lora.parameters:
        p.grad = None
    packed_loss = rf_kv.forward_packed_loss(
        pair, sample_noise_seeds=seeds, presampled_chunks=presampled
    )
    packed_loss.backward()
    grads_packed = [p.grad.detach().clone() for p in lora.parameters]

    for p in lora.parameters:
        p.grad = None
    unpacked_total = 0.0
    for clip, sd, p_chk in zip(pair, seeds, presampled, strict=True):
        li = rf_kv.forward_loss(clip, noise_seed=sd, presampled_chunk=p_chk)
        (li / len(pair)).backward()
        unpacked_total += float(li.detach().item()) / len(pair)
    grads_unpacked = [p.grad.detach().clone() for p in lora.parameters]

    assert pytest.approx(float(packed_loss.item()), rel=1e-4, abs=1e-4) == unpacked_total
    for gp, gu in zip(grads_packed, grads_unpacked, strict=True):
        assert torch.allclose(gp, gu, atol=1e-4, rtol=1e-4)


def test_w6_plus_3frame_video_sink_rollout_visibility_and_non_leakage() -> None:
    tags = [1, 0, 0, 1, 1]
    # Chunk 8 (chunks=9 > 6): should compact clean history to
    # [chunk 0 first 3 video frames] + [chunks 3..7 video & audio] + [noisy chunk 8]!
    compacted = build_causal_joint_layout(
        tags,
        chunks=9,
        current_only=True,
        height=4,
        width=4,
        max_prior_clean_chunks=5,
        video_sink_latents=3,
        compact_clean_history=True,
    )
    full_ref = build_causal_joint_layout(
        tags,
        chunks=9,
        current_only=True,
        height=4,
        width=4,
        max_prior_clean_chunks=8,
        compact_clean_history=False,
    )

    rp = 4  # 4x4 grid with (1,2,2) patch
    assert compacted.clean_video_rows == (3 + 5 * 5) * rp
    assert compacted.clean_audio_rows == 2 * (audio_edge(8) - audio_edge(3))

    # Last segment is NOISY chunk 8 and must see CLEAN chunk 0 (video sink) + CLEAN chunks 3..7,
    # while chunks 1 and 2 are completely absent from the compacted document!
    last_start, _last_stop, last_spans, _, _ = compacted.plan.segments[-1]
    assert int(compacted.roles[last_start]) == NOISY_ROLE
    assert int(compacted.chunks[last_start]) == 8

    present_clean_chunks = set(
        int(c) for c in compacted.chunks[compacted.roles == CLEAN_ROLE].tolist()
    )
    assert present_clean_chunks == {0, 3, 4, 5, 6, 7}

    visible_clean_from_noisy: set[int] = set()
    for a, b in last_spans:
        mask = compacted.roles[a:b] == CLEAN_ROLE
        visible_clean_from_noisy.update(int(c) for c in compacted.chunks[a:b][mask].tolist())
    assert visible_clean_from_noisy == {0, 3, 4, 5, 6, 7}

    # Verify native 3D MM-RoPE coordinates of the 3-frame chunk-0 video sink and noisy chunk 8
    # match the uncompacted 9-chunk layout verbatim!
    comp_sink_rows = compacted.roles == CLEAN_ROLE
    comp_c0_mask = comp_sink_rows & (compacted.chunks == 0)
    assert int(comp_c0_mask.sum()) == 3 * rp
    ref_c0_rows = (full_ref.roles == CLEAN_ROLE) & (full_ref.chunks == 0)
    # In full_ref, chunk 0 has 5*rp video rows then 2*28 audio rows; first 3*rp are frames 0..2:
    ref_c0_idx = [i for i, flag in enumerate(ref_c0_rows.tolist()) if flag][: 3 * rp]
    assert (compacted.positions[comp_c0_mask] == full_ref.positions[ref_c0_idx]).all()
    assert (
        compacted.positions[compacted.roles == NOISY_ROLE]
        == full_ref.positions[full_ref.roles == NOISY_ROLE]
    ).all()

    # Verify perturbations to the 3-frame video sink affect noisy chunk 8, while Stage1Core.generate
    # streams 10 chunks (decode_latents=47) cleanly at bounded O(1) document length:
    model, _ = _make_fp32_causal_model()
    model.eval()
    silence = torch.zeros((2, 32, 263), dtype=torch.float32)
    core_sink = Stage1Core(
        model,
        silence,
        torch.device("cpu"),
        {
            "stage": "stage1p5",
            "causal_mode": "resampling_forcing",
            "forcing_mode": "upgraded_df",
            "resampling_forcing": {"enabled": True, "num_steps": 1},
        },
        train_target_latents=45,
        latent_height=4,
        latent_width=4,
        max_prior_clean_chunks=8,
        causal_training_history="full",
        rollout_max_prior_clean_chunks=5,
        video_sink_latents=3,
    )
    sample = _make_long_sample("rollout_sample", chunks=9, seed=33)
    inp = core_sink._inputs(sample, torch.Generator().manual_seed(12))
    gen = torch.Generator().manual_seed(44)
    sink_v = torch.randn((1, 24, 3, 4, 4), generator=gen)
    win_v = torch.randn((1, 24, 25, 4, 4), generator=gen)
    win_a = torch.randn((1, 2, audio_edge(8) - audio_edge(3), 32), generator=gen)
    noisy_pair = (
        torch.randn((1, 24, 5, 4, 4), generator=gen),
        torch.randn((1, 2, audio_edge(9) - audio_edge(8), 32), generator=gen),
    )
    with torch.no_grad():
        v_out_1, _ = core_sink._forward(
            inp,
            chunks=9,
            current_only=True,
            compact_rollout=True,
            clean=(torch.cat((sink_v, win_v), dim=2), win_a),
            noisy=noisy_pair,
            times=(0.5, 0.5),
        )
        v_out_2, _ = core_sink._forward(
            inp,
            chunks=9,
            current_only=True,
            compact_rollout=True,
            clean=(torch.cat((sink_v + 50.0, win_v), dim=2), win_a),
            noisy=noisy_pair,
            times=(0.5, 0.5),
        )
    assert not torch.allclose(v_out_1, v_out_2)

    generated = core_sink.generate(sample, noise_seed=99, num_inference_steps=2, decode_latents=47)
    assert tuple(generated.video.shape) == (1, 24, 47, 4, 4)
    assert tuple(generated.audio.shape) == (2, 32, 263)


def test_chunk_kv_cache_clones_views_and_evicts_completed_samples() -> None:
    """ChunkKVCache.put must never pin oversized parent sub-document storage."""

    from solar.backends.solar_video.modeling.segmented_attention import ChunkKVCache

    cache = ChunkKVCache()
    big_k = torch.randn((1, 2048, 4, 16), dtype=torch.bfloat16)
    big_v = torch.randn((1, 2048, 4, 16), dtype=torch.bfloat16)
    slice_k = big_k[:, 128:256]
    slice_v = big_v[:, 128:256]
    cache.put(0, 65536 + 0, slice_k, slice_v)
    cache.put(0, 65536 + 1, slice_k, slice_v)
    cache.put(0, 0, slice_k, slice_v)

    ck, cv = cache.get(0, 65536 + 0)
    assert ck.untyped_storage().nbytes() == slice_k.numel() * slice_k.element_size()
    assert cv.untyped_storage().nbytes() == slice_v.numel() * slice_v.element_size()

    cache.evict_prefix_range(65536, 2 * 65536)
    assert (65536 + 0) not in cache.layers[0]
    assert (65536 + 1) not in cache.layers[0]
    assert 0 in cache.layers[0]
