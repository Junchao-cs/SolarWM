"""Run with the H3-capable Diffusers environment in the renderer CI jobs."""

from __future__ import annotations

import json
import math
from functools import partial
from pathlib import Path

import pytest
import torch
import yaml
from diffusers.models.activations import SwiGLU
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3Transformer3DModel,
    MiniMaxH3TransformerBlock,
)
from peft.tuners.lora.layer import Linear
from safetensors.torch import save_file

from solar.backends.solar_video import training
from solar.backends.solar_video.data import IndexRow, write_index
from solar.backends.solar_video.data.archive import (
    decode_member_payload,
    read_tar_shard,
    write_tar_shard,
)
from solar.backends.solar_video.modeling.geometry import latent_frames_to_pixel_frames
from solar.cli import main
from solar.config import load_config
from tests.solar_video.recipes import H3_RECIPES, H3_WHOLE_GROUP, SIGMA_OVERRIDES
from tests.solar_video.test_cfg_adapter_and_lora import _make_fused_qkv_mlp_synthetic_state
from tests.solar_video.test_stage0p5_variable_length_packing import _create_varlen_dataset


def _create_online_dataset(root: Path) -> Path:
    data = _create_varlen_dataset(root)
    shard = data / "shards" / "train-00000.tar"
    samples = {}
    for key, payload in read_tar_shard(shard).items():
        tensors, meta = decode_member_payload(payload)
        del tensors["prompt_embeds"], tensors["text_token_tags"], meta["prompt_tokens"]
        tensors["first_frame"] = torch.zeros(64, 64, 3, dtype=torch.uint8)
        end = latent_frames_to_pixel_frames(meta["encoded_latents"]) / 24
        cut = end * 0.45
        meta["global_caption"] = "Room."
        meta["shots"] = [
            {"start_sec": 0, "end_sec": cut, "caption": "Enter."},
            {"start_sec": cut, "end_sec": end, "caption": "Exit."},
        ]
        samples[key] = tensors, meta
    write_tar_shard(shard, samples)
    return data


def _paired_indexes(root: Path) -> list[dict]:
    """Two encodings of one source force alternating pack sizes across epochs."""
    shard = read_tar_shard(root / "shards" / "train-00000.tar")
    key = next(key for key in shard if key.endswith("_47lat"))
    tensors, meta = decode_member_payload(shard[key])
    # The longest entry in the validation fixture is silent. Give both
    # training versions the same stereo target to exercise the AV loss.
    meta["has_audio"] = True
    tensors.update(
        has_audio=torch.tensor([True]),
        audio_latents=torch.randn(2, 32, meta["audio_steps"]),
        audio_valid_fraction=torch.ones(meta["audio_steps"]),
    )
    resolutions = []
    for width, budget in ((64, 512), (96, 1024)):
        folder = root / str(width)
        folder.mkdir()
        frame = torch.zeros(64, width, 3, dtype=torch.uint8)
        anchor = torch.randn(24, 1, 4, width // 16)
        paired = dict(
            tensors,
            target_latents=torch.randn(24, 47, 4, width // 16),
            first_frame=frame,
            anchor_latents=anchor,
            window_start_frames=torch.tensor([round(158 * 0.45)]),
            window_first_frames=torch.ones_like(frame)[None],
            window_anchor_latents=torch.randn_like(anchor)[None],
        )
        write_tar_shard(folder / "movie.tar", {key: (paired, meta)})
        write_index(folder / "train.jsonl", [IndexRow(key, "movie.tar", key)])
        resolutions.append(
            dict(
                height=64,
                width=width,
                shard_prefix=str(width),
                train_index=f"{width}/train.jsonl",
                max_tokens_per_rank=budget,
            )
        )
    return resolutions


class _TinyEncoder:
    def __init__(self, multi: bool) -> None:
        self.multi = multi
        self.empty_calls = 0

    def encode(
        self, text: str, image: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.multi:
            assert text.startswith("Room.\n<shot_")
            assert ("Enter." in text) != ("Exit." in text)
            if image is not None:
                assert ("Enter." if image[0, 0, 0] == 0 else "Exit.") in text
        else:
            assert text.startswith("clip ")
        prefix = []
        if image is not None:
            assert image.dtype == torch.uint8 and image.shape in ((64, 64, 3), (64, 96, 3))
            prefix = [1, 1, 0, 0, 0]
        tags = torch.tensor([*prefix, *([1] * len(text))], dtype=torch.long)
        states = torch.linspace(-1, 1, len(tags) * 32, dtype=torch.bfloat16).reshape(-1, 32)
        return states, tags

    def count_tokens(self, text, image=None):
        return len(text) + (5 if image is not None else 0)

    def empty_prompt(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.empty_calls += 1
        return torch.zeros((1, 32), dtype=torch.bfloat16), torch.ones(1, dtype=torch.long)


@pytest.mark.parametrize(
    "multi, mixed",
    [(False, False), (True, False), (True, True)],
    ids=["default", "multi-variable", "mixed-resolutions"],
)
def test_train_packed_h3_through_three_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multi: bool, mixed: bool
) -> None:
    original = Linear.forward, MiniMaxH3TransformerBlock.forward, SwiGLU.forward
    data = _create_online_dataset(tmp_path)
    resolutions = _paired_indexes(data) if mixed else []
    encoder = _TinyEncoder(multi)
    monkeypatch.setattr(
        training, "run_training", partial(training.run_training, text_encoder=encoder)
    )
    _backbone(tmp_path)
    assistant = tmp_path / "assistant.safetensors"
    save_file(
        _make_fused_qkv_mlp_synthetic_state(
            num_main_blocks=2,
            num_refiner_blocks=1,
            hidden_size=64,
            attn_inner=64,
            ffn_inner=128,
            rank=4,
        ),
        str(assistant),
    )
    # Stage 1 starts from matching Stage 0.5 EMA weights. Stage 1.5 uses the DF run.
    checkpoints = {}
    recipes = sorted(H3_RECIPES.glob("stage*-varlen-*-lora384-*.yaml"))
    assert len(recipes) == 7
    for recipe in recipes:
        cfg = yaml.safe_load(recipe.read_text())
        stage = cfg["train"]["stage"]
        inverse = cfg["train"]["inverse_cfg"]["enabled"]
        assert cfg["data"]["text_encoding"] == "online"
        assert cfg["data"]["t2va_prob"] == 0.7
        assert cfg["data"]["shot_mode"] == "single"
        assert cfg["data"]["chunking"]["mode"] == "fixed"
        assert cfg["train"]["inverse_cfg"]["schedule"] == "constant"
        if multi:
            cfg["data"]["shot_mode"] = "multi"
            # Scale the preferred interval down to exercise both shots even on 22-frame clips.
            cfg["data"]["chunking"].update(
                mode="variable", min_duration_sec=0.35, max_duration_sec=0.7
            )
            if inverse:
                cfg["train"]["inverse_cfg"]["schedule"] = "sigma"
        if cfg["model"]["training_assistant"] is not None:
            cfg["model"]["training_assistant"]["path"] = str(assistant)
        cfg["model"].update(
            checkpoint_path=str(tmp_path / "backbone"),
            latent_width=4,
            latent_height=4,
            rows_per_latent=4,
        )
        cfg["model"]["adapter"].update(
            rank=4, alpha=4, expected_target_linear_modules=18, expected_trainable_parameters=None
        )
        cfg["data"].update(
            index_root=str(data),
            height=64,
            width=64,
            latent_width=4,
            latent_height=4,
            silence_latents_path=str(data / "silence" / "silence.safetensors"),
            encoder_contract_path=str(data / "encoder-contract.json"),
        )
        cfg["data"]["transport"]["root"] = str(data)
        cfg["distributed"].update(world_size=1, sequence_parallel_size=1)
        cfg["train"].update(global_batch_size=1, max_steps=1)
        cfg["train"]["sequence_packing"].update(
            max_tokens_per_rank=4096, packing_buffer_size=6, max_samples_per_pack=6
        )
        if mixed:
            multiplier = 2 if cfg["train"].get("forcing_mode") == "parallel_tf" else 1
            cfg["data"]["resolutions"] = [
                dict(r, max_tokens_per_rank=multiplier * r["max_tokens_per_rank"])
                for r in resolutions
            ]
            cfg["train"].update(max_steps=4)
            cfg["train"]["sequence_packing"].update(packing_buffer_size=2, max_samples_per_pack=1)
        cfg["train"]["fsdp"].update(frozen_base_shard_size=1, sharding_strategy="FULL_SHARD")
        if stage != "stage0p5":
            init = cfg["checkpoint"]["initialization"]["student"]
            init["path"] = str(checkpoints[init["stage"], inverse])
        cfg["validation"].update(
            media_samples_per_mode=0, num_inference_steps=2, sample_count=1, smoke_step=1
        )
        out = tmp_path / recipe.stem
        if cfg["train"].get("forcing_mode", "upgraded_df") == "upgraded_df":
            checkpoints[stage, inverse] = out
        cfg["runtime"]["output_dir"] = str(out)
        path = tmp_path / recipe.name
        path.write_text(yaml.safe_dump(cfg))
        encoder.empty_calls = 0
        assert main(["train", "--config", str(path)]) == 0
        assert encoder.empty_calls == int(inverse)
        steps = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
        assert len(steps) == cfg["train"]["max_steps"]
        for results in steps:
            assert math.isfinite(results["loss"])
            assert math.isfinite(results["grad_norm"])
            assert results["packed_samples"] == (1 if mixed else 6)
            if not mixed:
                assert 0 < results["t2va_ratio"] < 1
        if mixed:
            for width in (64, 96):
                rows = [row for row in steps if row[f"global_samples_{width}x64"]]
                assert len(rows) == 2
                assert {row["t2va_ratio"] for row in rows} == {0, 1}
                assert all(row["audio_loss"] > 0 and row["grad_norm"] > 0 for row in rows)
        assert json.loads((out / "run-result.json").read_text())["status"] == "complete"
        (validation,) = (out / "validation").glob("*/summary.json")
        passes = json.loads(validation.read_text())["passes"]
        assert set(passes) == {"live", "ema"}
        for report in passes.values():
            assert report["samples"] == 2
            assert set(report["by_mode"]) == {"t2va", "i2va"}
            for mode in report["by_mode"].values():
                assert mode["samples"] == 1 and math.isfinite(mode["mean_video_rms"])
        assert original == (Linear.forward, MiniMaxH3TransformerBlock.forward, SwiGLU.forward)


def _backbone(tmp_path):
    torch.manual_seed(42)
    model = MiniMaxH3Transformer3DModel(
        num_attention_heads=4,
        attention_head_dim=16,
        hidden_size=64,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=128,
        text_dim=32,
        freq_dim=32,
        time_embed_hidden_dim=64,
        time_embed_dim=32,
        rope_freq_dim=2,
    )
    model.save_pretrained(tmp_path / "backbone" / "transformer")
    return model


def test_full_h3_trajectory_and_strict_resume(tmp_path, monkeypatch):
    import sys

    import diffusers
    import transformers
    from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

    from solar.backends.minimax_h3 import optional
    from solar.errors import CheckpointError

    # Only bypass the production GPU requirement. Exercise both native decoders.
    monkeypatch.setattr(optional, "require_h3_runtime", lambda: (torch, diffusers, transformers))
    base, cfg = _full_config(tmp_path, SIGMA_OVERRIDES)
    if sys.platform == "darwin":
        # Some arm64 oneDNN builds cannot compile the grouped low-pass filter.
        monkeypatch.setattr(torch.backends.mkldnn, "enabled", False)
    video = AutoencoderKLMiniMaxH3(
        block_out_channels=(8,) * 6,
        layers_per_block=1,
        norm_num_groups=4,
        decoder_num_layers=1,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=32,
    )
    audio = AutoencoderKLMiniMaxH3Audio(
        encoder_dim=2,
        latent_dim=64,
        num_attention_heads=2,
        decoder_dim=128,
        latents_mean=[0.0] * 32,
        latents_std=[1.0] * 32,
        resblock_kernel_sizes=(3,),
        resblock_dilation_sizes=((1, 3, 5),),
    )
    video.save_pretrained(tmp_path / "backbone" / "vae")
    audio.save_pretrained(tmp_path / "backbone" / "audio_vae")

    def run(name):
        cfg["runtime"]["output_dir"] = str(tmp_path / name)
        return training.run_training(cfg, text_encoder=_TinyEncoder(True))

    cfg["train"]["smoke_largest_window"] = True
    from solar.errors import DataContractError

    budget = cfg["train"]["sequence_packing"]["max_tokens_per_rank"]
    cfg["train"]["sequence_packing"]["max_tokens_per_rank"] = 128
    with pytest.raises(DataContractError, match="budget"):
        run("oversize")
    cfg["train"]["sequence_packing"]["max_tokens_per_rank"] = budget
    probe = run("smoke")
    assert probe["smoke_target"] == 1 and probe["smoke_tokens"] == probe["packed_active_tokens"]
    assert probe["smoke_sample"].endswith("_47lat")
    assert probe["step"] == 1 and probe["grad_norm"] > 0 and probe["smoke_windows_scanned"] > 1
    assert not list((tmp_path / "smoke").rglob("COMPLETE.json"))
    cfg["train"]["smoke_largest_window"] = False
    continuous = run("reference")
    assert continuous["training_mode"] == "full"
    assert continuous["trainable_parameters"] == sum(p.numel() for p in base.parameters())
    summary = tmp_path / "reference" / "validation" / "step-0000001" / "summary.json"
    movies = json.loads(summary.read_text())["media"]
    assert {x["weights"] for x in movies} == {"live", "ema"}
    for x in movies:
        assert (summary.parent / x["path"]).is_file()
        assert x["audio_rms"] > 0 and abs(x["av_skew_ms"]) <= 32
    cfg["checkpoint"]["stop_after_step"] = 2
    run("resumed")
    cfg["checkpoint"]["stop_after_step"] = None
    folder = tmp_path / "resumed" / "checkpoints" / "step-0000002"
    cfg["checkpoint"]["resume_from"] = str(folder)
    for component in (
        "optimizer-rank00000.pt",
        "stream_state_dp00.json",
        "rng-rank00000.pt",
        "ema-rank00000.pt",
        "model-rank00000.pt",
        "COMPLETE.json",
    ):
        file = folder / component
        old = file.rename(folder / "hidden")
        with pytest.raises(CheckpointError):
            run("resumed")
        old.rename(file)
    path = folder / "optimizer-rank00000.pt"
    original = path.read_bytes()
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(CheckpointError, match="Digest"):
        run("resumed")
    path.write_bytes(original)
    cfg["data"]["seed"] += 1
    with pytest.raises(CheckpointError, match="contract"):
        run("resumed")
    cfg["data"]["seed"] -= 1
    resumed = run("resumed")
    assert (folder.parent / "step-0000003" / "stream_state_dp00.json").read_bytes() == (
        tmp_path / "reference" / "checkpoints" / "step-0000003" / "stream_state_dp00.json"
    ).read_bytes()
    assert resumed["loss"] == continuous["loss"] and resumed["grad_norm"] == continuous["grad_norm"]
    for kind in ("model", "optimizer", "ema", "rng"):

        def load(run_name, kind=kind):
            return torch.load(
                tmp_path / run_name / "checkpoints" / "step-0000003" / f"{kind}-rank00000.pt",
                map_location="cpu",
                weights_only=True,
            )

        actual = load("resumed")
        expected = load("reference")
        if kind in {"ema", "rng"}:
            key = "schema" if kind == "ema" else "numpy"
            assert expected.pop(key) == actual.pop(key)
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)
        if kind == "model":
            assert set(actual) == set(dict(base.named_parameters()))
            assert not torch.equal(
                actual["proj_out.weight"].float(), base.proj_out.weight.detach().bfloat16().float()
            )


def _full_config(tmp_path, overrides=()):
    data = _create_online_dataset(tmp_path)
    base = _backbone(tmp_path)
    cfg = load_config(H3_WHOLE_GROUP, overrides).values
    cfg["model"].update(
        checkpoint_path=str(tmp_path / "backbone"),
        latent_width=4,
        latent_height=4,
        rows_per_latent=4,
    )
    cfg["data"].update(
        index_root=str(data),
        height=64,
        width=64,
        latent_width=4,
        latent_height=4,
        silence_latents_path=str(data / "silence" / "silence.safetensors"),
        encoder_contract_path=str(data / "encoder-contract.json"),
    )
    cfg["data"]["transport"]["root"] = str(data)
    cfg["data"]["chunking"].update(min_duration_sec=0.35, max_duration_sec=0.7)
    cfg["distributed"].update(world_size=1, sequence_parallel_size=1)
    cfg["train"].update(global_batch_size=1, max_steps=3)
    cfg["train"]["optimizer"].update(warmup_steps=0, learning_rate=1e-3)
    cfg["validation"].update(
        media_samples_per_mode=1, num_inference_steps=1, sample_count=1, smoke_step=1
    )
    cfg["checkpoint"]["save_steps"] = []

    return base, cfg


def _full_worker(rank, rendezvous, cfg):
    from datetime import timedelta

    import torch.distributed as dist

    from solar.backends.solar_video.distributed.sp import reset_sequence_parallel

    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=50)
    )
    try:
        cfg["checkpoint"]["stop_after_step"] = 1
        training.run_training(cfg, text_encoder=_TinyEncoder(True))
        cfg["checkpoint"]["resume_from"] = cfg["runtime"]["output_dir"]
        cfg["checkpoint"]["stop_after_step"] = None
        result = training.run_training(cfg, text_encoder=_TinyEncoder(True))
        assert result["step"] == 2 and result["grad_norm"] > 0
    finally:
        reset_sequence_parallel()
        dist.destroy_process_group()


def test_native_h3_sharded_whole_group(tmp_path, monkeypatch):
    import torch.multiprocessing as mp

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    model, cfg = _full_config(tmp_path)
    cfg["distributed"].update(world_size=2, sequence_parallel_size=2)
    cfg["train"].update(max_steps=2)
    cfg["validation"].update(media_samples_per_mode=0, smoke_step=2)
    out = tmp_path / "run"
    cfg["runtime"]["output_dir"] = str(out)
    mp.spawn(_full_worker, args=((tmp_path / "rdv").as_uri(), cfg), nprocs=2)
    step = out / "checkpoints" / "step-0000002"
    shards = [torch.load(step / f"model-rank{rank:05d}.pt", weights_only=True) for rank in range(2)]
    total = sum(p.numel() for p in model.parameters())
    counts = [sum(t.numel() for t in s.values()) for s in shards]
    assert sum(counts) == total and all(0 < n < total for n in counts)
