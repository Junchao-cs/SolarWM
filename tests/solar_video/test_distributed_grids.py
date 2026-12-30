"""Exercise mixed-resolution training and base-resolution validation on two CPU ranks."""

from __future__ import annotations

import json
import math
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from safetensors.torch import save_file

from solar.backends.solar_video.data import IndexRow, write_index, write_tar_shard
from solar.backends.solar_video.distributed.sp import reset_sequence_parallel
from solar.backends.solar_video.training import run_training
from tests.solar_video.recipes import H3_RECIPES
from tests.solar_video.test_stage1_forcing_modes_and_packing import _tiny_builder


class _Encoder:
    def encode(self, text, image=None):
        tags = torch.tensor([1, 1] if image is None else [1, 0, 0, 1])
        return torch.ones(len(tags), 32), tags

    def empty_prompt(self):
        return self.encode(" ")


def _worker(rank, rendezvous, config):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        if config["model"]["training_mode"] == "full":
            config["checkpoint"]["stop_after_step"] = 1
            run_training(config, text_encoder=_Encoder(), model_builder=_tiny_builder)
            config["checkpoint"]["stop_after_step"] = None
            config["checkpoint"]["resume_from"] = config["runtime"]["output_dir"]
        result = run_training(config, text_encoder=_Encoder(), model_builder=_tiny_builder)
        assert result["step"] == 2
        assert math.isfinite(result["loss"]) and result["grad_norm"] > 0
    finally:
        reset_sequence_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize("sp", [1, 2])
@pytest.mark.parametrize("mode", ["lora", "full"])
def test_two_rank_training_metrics_and_validation(tmp_path, monkeypatch, sp, mode):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    recipe = H3_RECIPES / "stage0p5-varlen-inversecfg-audio-lora384-sp2.yaml"
    config = yaml.safe_load(recipe.read_text())
    config["model"]["training_mode"] = mode
    resolutions = []
    for width, budget in [(64, 128), (96, 144)]:
        key = f"clip-{width}"
        tensors = {
            "first_frame": torch.zeros(64, width, 3, dtype=torch.uint8),
            "anchor_latents": torch.randn(24, 1, 4, width // 16),
            "target_latents": torch.randn(24, 7, 4, width // 16),
            "audio_latents": torch.randn(2, 32, 37),
        }
        write_tar_shard(tmp_path / f"{key}.tar", {key: (tensors, {"caption": "A quiet pond."})})
        write_index(tmp_path / f"{key}.jsonl", [IndexRow(key, f"{key}.tar", key)])
        resolutions.append(
            dict(
                height=64, width=width, train_index=f"{key}.jsonl", max_tokens_per_rank=budget // sp
            )
        )
    silence = tmp_path / "silence.safetensors"
    save_file({"silence_158f": torch.zeros(2, 32, 263, dtype=torch.bfloat16)}, str(silence))
    config["model"].update(
        architecture="minimax-h3-tiny", latent_height=4, latent_width=4, rows_per_latent=4
    )
    config["model"]["adapter"].update(
        rank=4, alpha=4, expected_target_linear_modules=18, expected_trainable_parameters=None
    )
    data = config["data"]
    data["transport"]["root"] = str(tmp_path)
    data.pop("encoder_contract_path")
    data.update(
        index_root=str(tmp_path),
        resolutions=resolutions,
        height=64,
        width=64,
        latent_height=4,
        latent_width=4,
        silence_latents_path=str(silence),
        test_index="clip-64.jsonl",
    )
    config["distributed"].update(world_size=2, sequence_parallel_size=sp)
    config["train"].update(max_steps=2, speedup=False)
    config["train"]["sequence_packing"].update(
        packing_buffer_size=2, max_samples_per_pack=1, pad_to_max_tokens=True
    )
    config["train"]["fsdp"].update(frozen_base_shard_size=2, sharding_strategy="FULL_SHARD")
    config["validation"].update(
        media_samples_per_mode=0, num_inference_steps=1, sample_count=1, smoke_step=2
    )
    out = tmp_path / "output"
    config["runtime"]["output_dir"] = str(out)

    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(), config), nprocs=2, join=True)
    metrics = [json.loads(row) for row in (out / "metrics.jsonl").read_text().splitlines()]
    assert len(metrics) == 2
    for row in metrics:
        assert row["global_samples_64x64"] + row["global_samples_96x64"] == 2 // sp
        assert row["packed_padded_tokens"] in (128, 144)
        assert row["packed_active_tokens"] <= row["packed_padded_tokens"]
    for width in (64, 96):
        assert sum(row[f"global_samples_{width}x64"] for row in metrics) == 2 // sp
    summary = json.loads((out / "validation" / "step-0000002" / "summary.json").read_text())
    assert set(summary["passes"]) == {"live", "ema"}
    for report in summary["passes"].values():
        assert report["samples"] == 2 and math.isfinite(report["mean_video_rms"])
    assert (out / "checkpoints" / "step-0000002" / "COMPLETE.json").is_file()
