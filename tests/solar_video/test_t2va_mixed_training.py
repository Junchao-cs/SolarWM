"""Contract tests for Stage 0.5 mixed t2va/i2va conditioning and per-DP stream checkpointing."""

from __future__ import annotations

import copy
import json
import socket
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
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
from solar.backends.solar_video.modeling.geometry import (
    audio_latents_for_video,
    latent_frames_to_pixel_frames,
)
from solar.backends.solar_video.modeling.lora import inject_lora
from solar.backends.solar_video.modeling.transformer import build_synthetic_minimax_h3_model
from solar.backends.solar_video.training import Stage0p5Core, supervised_mean_scale
from solar.backends.solar_video.training.checkpoint import resume_full_checkpoint, save_checkpoint
from solar.errors import ConfigurationError, DataContractError
from tests.solar_video.recipes import H3_RECIPES


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_fp32_stage0p5_model() -> tuple[Any, Any]:
    torch.manual_seed(2048)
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
    gen = torch.Generator().manual_seed(777)
    for param in wrapped.parameters():
        param.data = param.data.float()
    with torch.no_grad():
        for param in lora.parameters:
            param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.1)
    return wrapped, lora


def _make_dual_samples() -> list[PreencodedSample]:
    gen = torch.Generator().manual_seed(1357)
    specs = [
        ("mix_i2va_7lat", 7, [1, 0, 0, 1, 1], [1, 1, 1], True, "i2va"),
        ("mix_t2va_12lat", 12, [1, 0, 0, 1, 1, 1], [1, 1, 1, 1], True, "t2va"),
        ("mix_i2va_17lat_silent", 17, [1, 1, 0, 0, 1, 1], [1, 1, 1], False, "i2va"),
    ]
    samples: list[PreencodedSample] = []
    for sid, t_lat, i2_tags, t2_tags, has_aud, mode in specs:
        a_steps = audio_latents_for_video(latent_frames_to_pixel_frames(t_lat))
        tensors: dict[str, Any] = {
            "prompt_embeds": torch.randn((len(i2_tags), 32), generator=gen, dtype=torch.bfloat16),
            "text_token_tags": torch.tensor(i2_tags, dtype=torch.long),
            "t2va_embeds": torch.randn((len(t2_tags), 32), generator=gen, dtype=torch.bfloat16),
            "t2va_tags": torch.tensor(t2_tags, dtype=torch.long),
            "anchor_latents": torch.randn((24, 1, 4, 4), generator=gen, dtype=torch.bfloat16),
            "target_latents": torch.randn((24, t_lat, 4, 4), generator=gen, dtype=torch.bfloat16),
            "has_audio": torch.tensor([has_aud]),
        }
        if has_aud:
            tensors["audio_latents"] = torch.randn(
                (2, 32, a_steps), generator=gen, dtype=torch.bfloat16
            )
            tensors["audio_valid_fraction"] = torch.ones((a_steps,), dtype=torch.float32)
        samples.append(
            parse_sample_tensors(
                sid,
                tensors,
                latent_channels=24,
                encoded_latents=47,
                latent_height=4,
                latent_width=4,
                allow_variable_length=True,
                min_encoded_latents=2,
                cond_mode=mode,
            )
        )
    return samples


def test_dual_conditioning_sample_switching_and_token_accounting() -> None:
    samples = _make_dual_samples()
    i2_sample = samples[0]
    assert i2_sample.cond_mode == "i2va"
    assert i2_sample.has_anchor is True
    assert i2_sample.anchor_latents is not None

    t2_view = i2_sample.as_cond_mode("t2va")
    assert t2_view.cond_mode == "t2va"
    assert t2_view.has_anchor is False
    assert t2_view.anchor_latents is None
    assert int(t2_view.text_token_tags.numel()) == 3

    # 4x4 latent grid with (1,2,2) patch -> 4 rows per anchor frame + (5 - 3) text tokens = 6 delta
    tok_i2 = compute_sample_bidirectional_tokens(i2_sample, latent_height=4, latent_width=4)
    tok_t2 = compute_sample_bidirectional_tokens(t2_view, latent_height=4, latent_width=4)
    assert tok_i2 - tok_t2 == 4 + (5 - 3)

    roundtrip = t2_view.as_cond_mode("i2va")
    assert roundtrip.cond_mode == "i2va"
    assert roundtrip.has_anchor is True
    assert roundtrip.anchor_latents is not None
    assert torch.equal(roundtrip.anchor_latents, i2_sample.anchor_latents)

    i2_only = PreencodedSample(
        sample_id="only_i2",
        prompt_embeds=torch.randn((4, 32), dtype=torch.bfloat16),
        text_token_tags=torch.tensor([1, 0, 0, 1], dtype=torch.long),
        anchor_latents=torch.randn((24, 1, 4, 4), dtype=torch.bfloat16),
        target_latents=torch.randn((24, 7, 4, 4), dtype=torch.bfloat16),
    )
    with pytest.raises(DataContractError, match="t2va"):
        i2_only.as_cond_mode("t2va")


def test_deterministic_blake2s_t2va_prob_and_validator_contracts(tmp_path: Path) -> None:
    cfg = yaml.safe_load(
        (H3_RECIPES / "stage0p5-varlen-inversecfg-audio-lora384-sp2.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert cfg["data"]["t2va_prob"] == 0.7
    validate_config(cfg)

    missing_uc = copy.deepcopy(cfg)
    missing_uc["data"]["text_encoding"] = "preencoded"
    missing_uc["data"].pop("chunking")
    missing_uc["train"]["inverse_cfg"].pop("uncond_cache_path", None)
    with pytest.raises(ConfigurationError, match="uncond_cache_path"):
        validate_config(missing_uc)

    causal = yaml.safe_load(
        (H3_RECIPES / "stage1-varlen-df-inversecfg-audio-lora384-sp2.yaml").read_text(
            encoding="utf-8"
        )
    )
    causal["data"]["t2va_prob"] = 0.25
    validate_config(causal)

    # Build a 16-sample dual-cond shard and verify deterministic blake2s mode selection:
    gen = torch.Generator().manual_seed(91)
    shard_items: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    rows: list[IndexRow] = []
    for idx in range(16):
        sid = f"dual_{idx:03d}"
        a_steps = audio_latents_for_video(latent_frames_to_pixel_frames(7))
        tensors: dict[str, Any] = {
            "prompt_embeds": torch.randn((5, 32), generator=gen, dtype=torch.bfloat16),
            "text_token_tags": torch.tensor([1, 0, 0, 1, 1], dtype=torch.long),
            "t2va_embeds": torch.randn((3, 32), generator=gen, dtype=torch.bfloat16),
            "t2va_tags": torch.tensor([1, 1, 1], dtype=torch.long),
            "anchor_latents": torch.randn((24, 1, 4, 4), generator=gen, dtype=torch.bfloat16),
            "target_latents": torch.randn((24, 7, 4, 4), generator=gen, dtype=torch.bfloat16),
            "has_audio": torch.tensor([False]),
        }
        meta = {
            "sample_id": sid,
            "has_audio": False,
            "encoded_latents": 7,
            "audio_steps": a_steps,
            "prompt_tokens": 5,
        }
        shard_items[sid] = (tensors, meta)
        rows.append(
            IndexRow(
                sample_id=sid,
                shard="shards/train-00000.tar",
                key=sid,
                has_audio=False,
                encoded_latents=7,
                audio_steps=a_steps,
                prompt_tokens=5,
            )
        )

    write_tar_shard(tmp_path / "shards" / "train-00000.tar", shard_items)
    write_index(tmp_path / "index.train.jsonl.gz", rows)
    write_index(tmp_path / "index.test.jsonl.gz", rows[:4])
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
        "test_index": "index.test.jsonl.gz",
        "encoder_contract_path": str(tmp_path / "encoder-contract.json"),
        "pixel_frames": 158,
        "encoded_latents": 47,
        "height": 64,
        "width": 64,
        "latent_channels": 24,
        "latent_height": 4,
        "latent_width": 4,
        "seed": 42,
        "t2va_prob": 0.5,
    }
    s_train_1 = PreencodedStream(data_cfg, split="train")
    s_train_2 = PreencodedStream(data_cfg, split="train")
    modes_1 = [
        (s.sample_id, s.cond_mode, s.has_anchor) for s in (s_train_1.next() for _ in range(16))
    ]
    modes_2 = [
        (s.sample_id, s.cond_mode, s.has_anchor) for s in (s_train_2.next() for _ in range(16))
    ]
    s_train_1.close()
    s_train_2.close()
    assert modes_1 == modes_2
    assert any(m == "t2va" and not ha for _, m, ha in modes_1)
    assert any(m == "i2va" and ha for _, m, ha in modes_1)

    s_test = PreencodedStream(data_cfg, split="test")
    test_modes = [s.cond_mode for s in s_test.fixed_samples(4)]
    s_test.close()
    assert test_modes == ["i2va"] * 4


def _sp2_mixed_stage0p5_worker(rank: int, port: int, out_file: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        init_sequence_parallel(2)
        wrapped, lora = _make_fp32_stage0p5_model()
        silence = torch.zeros((2, 32, 263), dtype=torch.float32)
        gen_uc = torch.Generator().manual_seed(321)
        uc_embeds = torch.randn((4, 32), generator=gen_uc, dtype=torch.bfloat16)
        uc_tags = torch.ones((4,), dtype=torch.long)
        samples = _make_dual_samples()
        audio_cnt = sum(1.0 for s in samples if s.has_audio)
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
            audio_loss_normalization="supervised_mean",
            inverse_cfg_enabled=True,
            inverse_cfg_scale=3.5,
            inverse_cfg_audio_scale=2.5,
            inverse_cfg_sigma_min=0.0,
            inverse_cfg_uncond_mode="image_only",
            uncond_prompt_embeds=uc_embeds,
            uncond_text_token_tags=uc_tags,
        )
        core.update_audio_scale = supervised_mean_scale(
            sample_count=float(len(samples)), supervised_weight=audio_cnt
        )
        active = sum(
            compute_sample_bidirectional_tokens(s, latent_height=4, latent_width=4) for s in samples
        )
        loss = core.forward_packed_loss(
            samples, sample_noise_seeds=[11, 22, 33], pad_to_tokens=active + 39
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


def test_stage0p5_mixed_i2va_t2va_packed_vs_unpacked_and_sp2_parity(tmp_path: Path) -> None:
    reset_sequence_parallel()
    wrapped, lora = _make_fp32_stage0p5_model()
    silence = torch.zeros((2, 32, 263), dtype=torch.float32)
    gen_uc = torch.Generator().manual_seed(321)
    uc_embeds = torch.randn((4, 32), generator=gen_uc, dtype=torch.bfloat16)
    uc_tags = torch.ones((4,), dtype=torch.long)
    samples = _make_dual_samples()
    seeds = [11, 22, 33]
    audio_cnt = sum(1.0 for s in samples if s.has_audio)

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
        audio_loss_normalization="supervised_mean",
        inverse_cfg_enabled=True,
        inverse_cfg_scale=3.5,
        inverse_cfg_audio_scale=2.5,
        inverse_cfg_sigma_min=0.0,
        inverse_cfg_uncond_mode="image_only",
        uncond_prompt_embeds=uc_embeds,
        uncond_text_token_tags=uc_tags,
    )
    core.update_audio_scale = supervised_mean_scale(
        sample_count=float(len(samples)), supervised_weight=audio_cnt
    )

    # 1. Unpacked reference across mixed i2va + t2va samples:
    for p in lora.parameters:
        p.grad = None
    ref_loss = 0.0
    for sample, sd in zip(samples, seeds, strict=True):
        li = core.forward_loss(sample, noise_seed=sd)
        (li / len(samples)).backward()
        ref_loss += float(li.detach().item()) / len(samples)
    ref_grads = {k: p.grad.detach().clone() for k, p in lora.parameter_by_key.items()}

    # 2. Packed with trailing padding:
    active = sum(
        compute_sample_bidirectional_tokens(s, latent_height=4, latent_width=4) for s in samples
    )
    for p in lora.parameters:
        p.grad = None
    packed_loss = core.forward_packed_loss(
        samples, sample_noise_seeds=seeds, pad_to_tokens=active + 39
    )
    packed_loss.backward()
    packed_grads = {k: p.grad.detach().clone() for k, p in lora.parameter_by_key.items()}

    assert pytest.approx(float(packed_loss.item()), rel=1e-5, abs=1e-5) == ref_loss
    assert pytest.approx(core.last_losses["t2va_ratio"], abs=1e-6) == 1.0 / 3.0
    for key, rg in ref_grads.items():
        assert torch.allclose(rg, packed_grads[key], atol=1e-4, rtol=1e-4)

    # 3. Euler generation works for both i2va and anchorless t2va samples:
    gen_i2 = core.generate(samples[0], noise_seed=5, num_inference_steps=2, decode_latents=7)
    gen_t2 = core.generate(samples[1], noise_seed=5, num_inference_steps=2, decode_latents=12)
    assert tuple(gen_i2.video.shape) == (1, 24, 7, 4, 4)
    assert tuple(gen_t2.video.shape) == (1, 24, 12, 4, 4)

    # 4. SP=2 parity on mixed i2va/t2va packed batch:
    port = _free_port()
    out_pt = tmp_path / "sp2_mixed_s0p5.pt"
    mp.spawn(_sp2_mixed_stage0p5_worker, args=(port, str(out_pt)), nprocs=2, join=True)
    reset_sequence_parallel()
    sp2_payload = torch.load(out_pt, map_location="cpu", weights_only=True)
    assert pytest.approx(sp2_payload["loss"], rel=1e-5, abs=1e-5) == ref_loss
    for key, rg in ref_grads.items():
        assert torch.allclose(sp2_payload["grads"][key], rg, atol=1e-4, rtol=1e-4)


def test_per_dp_stream_checkpoint_and_cross_dp_resume(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(55)
    data_dir = tmp_path / "dp_resume_data"
    shard_items: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    rows: list[IndexRow] = []
    for s_idx in range(4):
        shard_rel = f"shards/train-{s_idx:05d}.tar"
        per_shard: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for item_idx in range(4):
            sid = f"clip_{s_idx}_{item_idx}"
            a_steps = audio_latents_for_video(latent_frames_to_pixel_frames(7))
            tensors: dict[str, Any] = {
                "prompt_embeds": torch.randn((4, 32), generator=gen, dtype=torch.bfloat16),
                "text_token_tags": torch.tensor([1, 0, 0, 1], dtype=torch.long),
                "t2va_embeds": torch.randn((3, 32), generator=gen, dtype=torch.bfloat16),
                "t2va_tags": torch.tensor([1, 1, 1], dtype=torch.long),
                "anchor_latents": torch.randn((24, 1, 4, 4), generator=gen, dtype=torch.bfloat16),
                "target_latents": torch.randn((24, 7, 4, 4), generator=gen, dtype=torch.bfloat16),
                "has_audio": torch.tensor([False]),
            }
            meta = {
                "sample_id": sid,
                "has_audio": False,
                "encoded_latents": 7,
                "audio_steps": a_steps,
                "prompt_tokens": 4,
            }
            per_shard[sid] = (tensors, meta)
            shard_items[sid] = (tensors, meta)
            rows.append(
                IndexRow(
                    sample_id=sid,
                    shard=shard_rel,
                    key=sid,
                    has_audio=False,
                    encoded_latents=7,
                    audio_steps=a_steps,
                    prompt_tokens=4,
                )
            )
        write_tar_shard(data_dir / shard_rel, per_shard)

    write_index(data_dir / "index.train.jsonl.gz", rows)
    save_file(
        {"silence_158f": torch.zeros((2, 32, 263), dtype=torch.bfloat16)},
        str(data_dir / "silence.safetensors"),
    )
    contract = build_encoder_contract(
        pixel_frames=158,
        encoded_latents=47,
        height=64,
        width=64,
        latent_channels=24,
        audio_enabled=False,
        audio_steps=0,
        variable_length=True,
    )
    (data_dir / "encoder-contract.json").write_text(json.dumps(contract), encoding="utf-8")

    data_cfg = {
        "variable_length": True,
        "transport": {"kind": "local", "root": str(data_dir)},
        "index_root": str(data_dir),
        "train_index": "index.train.jsonl.gz",
        "test_index": "index.train.jsonl.gz",
        "encoder_contract_path": str(data_dir / "encoder-contract.json"),
        "pixel_frames": 158,
        "encoded_latents": 47,
        "height": 64,
        "width": 64,
        "latent_channels": 24,
        "latent_height": 4,
        "latent_width": 4,
        "seed": 42,
        "shuffle_mode": "shard_window",
        "active_shard_window": 2,
        "t2va_prob": 0.5,
    }

    def _make_packed(dp_r: int, dp_w: int) -> PackedPreencodedStream:
        return PackedPreencodedStream(
            PreencodedStream(data_cfg, split="train", dp_rank=dp_r, dp_world_size=dp_w),
            token_budget=300,
            latent_height=4,
            latent_width=4,
            stage="stage0p5",
            dp_rank=dp_r,
            packing_buffer_size=3,
        )

    s_dp0 = _make_packed(0, 2)
    s_dp1 = _make_packed(1, 2)
    _ = s_dp0.next()
    _ = s_dp1.next()
    st_dp0 = s_dp0.state_dict()
    st_dp1 = s_dp1.state_dict()
    expected_dp1_tail = [
        [(x.sample_id, x.cond_mode) for x in s_dp1.next().samples] for _ in range(3)
    ]
    s_dp0.close()
    s_dp1.close()

    # Save a checkpoint where both stream_state_dp00.json and stream_state_dp01.json were written:
    _wrapped, lora = _make_fp32_stage0p5_model()
    out_dir = tmp_path / "ckpt_run"
    ckpt_step_dir = out_dir / "checkpoints" / f"step-{10:07d}"
    ckpt_step_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_step_dir / "stream_state_dp00.json").write_text(json.dumps(st_dp0), encoding="utf-8")
    (ckpt_step_dir / "stream_state_dp01.json").write_text(json.dumps(st_dp1), encoding="utf-8")
    saved_dir = save_checkpoint(
        out_dir,
        step=10,
        stage="stage0p5",
        causal_mode="bidirectional",
        objective="flow_matching",
        lora=lora,
        stream_state=st_dp0,
    )
    manifest = json.loads((saved_dir / "checkpoint-manifest.json").read_text(encoding="utf-8"))
    assert "stream_state_dp00.json" in manifest["components"]
    assert "stream_state_dp01.json" in manifest["components"]

    # Same-topology DP rank 1 restores exact per-DP stream & cond_mode buffer:
    resumed_dp1 = _make_packed(1, 2)
    step, _ = resume_full_checkpoint(out_dir, lora=lora, stream=resumed_dp1, dp_rank=1)
    assert step == 10
    observed_dp1_tail = [
        [(x.sample_id, x.cond_mode) for x in resumed_dp1.next().samples] for _ in range(3)
    ]
    resumed_dp1.close()
    assert observed_dp1_tail == expected_dp1_tail

    # Cross-DP / topology-changed resume (e.g. world shrunk from 4 DP ranks to 3 DP ranks
    # or rank 2 falling back to rank 0's stream_state.json) advances cleanly without error:
    resumed_cross = _make_packed(2, 3)
    resumed_cross.load_state_dict(st_dp0)
    batch_cross = resumed_cross.next()
    assert batch_cross.num_samples >= 1
    resumed_cross.close()


@pytest.mark.parametrize("forcing_mode", ["upgraded_df", "single_chunk_tf", "parallel_tf"])
def test_stage1_crop_chunks_preencoded_t2va_accounting_and_resume(forcing_mode: str) -> None:
    """Crop preencoded T2VA without anchor tokens and replay the same batch."""
    from solar.backends.solar_video.data import compute_sample_causal_tokens
    from solar.backends.solar_video.training import Stage1Core

    gen = torch.Generator().manual_seed(909)
    t2va_3chunks = PreencodedSample(
        sample_id="t2va_preencoded_17lat",
        prompt_embeds=torch.randn((3, 32), generator=gen, dtype=torch.bfloat16),
        text_token_tags=torch.ones((3,), dtype=torch.long),
        anchor_latents=None,
        target_latents=torch.randn((24, 17, 4, 4), generator=gen, dtype=torch.bfloat16),
        has_audio=True,
        audio_latents=torch.randn((2, 32, 93), generator=gen, dtype=torch.bfloat16),
        audio_valid_fraction=torch.ones((93,), dtype=torch.float32),
        cond_mode="t2va",
    )

    class _ReplayStream:
        def __init__(self, sample: PreencodedSample) -> None:
            self.sample = sample
            self.draws = 0

        def next_with_locator(self) -> tuple[dict[str, Any], PreencodedSample]:
            self.draws += 1
            loc = {
                "sample_id": self.sample.sample_id,
                "shard": "train-00000.tar",
                "key": self.sample.sample_id,
                "cond_mode": self.sample.cond_mode,
            }
            return loc, self.sample

        def read_from_locator(self, locator: dict[str, Any]) -> PreencodedSample:
            assert locator["cond_mode"] == "t2va"
            return self.sample

        def state_dict(self) -> dict[str, Any]:
            return {"draws": self.draws}

        def load_state_dict(self, state: dict[str, Any]) -> None:
            self.draws = int(state["draws"])

        def close(self) -> None:
            pass

    # Exact 2-chunk T2VA cost (without phantom 4-token anchor):
    # upgraded_df / single_chunk_tf (chunk=1): 3 + 10*4 + 2*56 = 155 (with phantom anchor: 159)
    # parallel_tf: 3 + 2*(10*4 + 2*56) = 307 (with phantom anchor: 311)
    expected_2chunk = 307 if forcing_mode == "parallel_tf" else 155
    # 1. Tight budget strictly between true T2VA cost and phantom-anchor cost must keep 2 chunks:
    tight = PackedPreencodedStream(
        _ReplayStream(t2va_3chunks),
        token_budget=expected_2chunk + 1,
        latent_height=4,
        latent_width=4,
        stage="stage1",
        forcing_mode=forcing_mode,
        packing_buffer_size=2,
        max_samples_per_pack=1,
        oversize_policy="crop_chunks",
    )
    if forcing_mode == "single_chunk_tf":
        # Force deterministic draw of chunk 2 so 3-chunk sample is oversized and crops to 2 chunks.
        tight._next_sampled_chunk = lambda _n: 2  # type: ignore[method-assign]
    pack_tight = tight.next()
    sample_tight = pack_tight.samples[0]
    true_tokens = compute_sample_causal_tokens(
        sample_tight,
        latent_height=4,
        latent_width=4,
        forcing_mode=forcing_mode,
        sampled_chunk=pack_tight.sampled_chunks[0],
    )
    assert sample_tight.target_latents is not None
    assert sample_tight.target_latents.shape[1] == 12
    assert pack_tight.sample_tokens == (expected_2chunk,)
    assert pack_tight.active_tokens == true_tokens == expected_2chunk

    # Verify Stage1Core packed layout active tokens match PackedSampleBatch.active_tokens exactly:
    model, _ = _make_fp32_stage0p5_model()
    core = Stage1Core(
        model,
        torch.zeros((2, 32, 263), dtype=torch.float32),
        torch.device("cpu"),
        {"stage": "stage1", "forcing_mode": forcing_mode},
        latent_height=4,
        latent_width=4,
    )
    loss = core.forward_loss(pack_tight, noise_seed=19)
    assert loss.isfinite()
    assert int(core.last_losses["packed_active_tokens"]) == pack_tight.active_tokens

    # 2. Resume with buffered cropped T2VA sample must match unresumed sample_tokens/active_tokens:
    def _make_stream() -> PackedPreencodedStream:
        s = PackedPreencodedStream(
            _ReplayStream(t2va_3chunks),
            token_budget=expected_2chunk + 10,
            latent_height=4,
            latent_width=4,
            stage="stage1",
            forcing_mode=forcing_mode,
            packing_buffer_size=3,
            max_samples_per_pack=1,
            oversize_policy="crop_chunks",
        )
        if forcing_mode == "single_chunk_tf":
            s._next_sampled_chunk = lambda _n: 2  # type: ignore[method-assign]
        return s

    live = _make_stream()
    _ = live.next()
    saved = json.loads(json.dumps(live.state_dict()))
    resumed = _make_stream()
    resumed.load_state_dict(saved)
    for _ in range(3):
        a = live.next()
        b = resumed.next()
        assert a.sample_tokens == b.sample_tokens == (expected_2chunk,)
        assert a.active_tokens == b.active_tokens == expected_2chunk
        assert a.sampled_chunks == b.sampled_chunks
