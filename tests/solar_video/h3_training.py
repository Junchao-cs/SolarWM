"""Run with the H3-capable Diffusers environment in the renderer CI jobs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import yaml
from diffusers.models.activations import SwiGLU
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3Transformer3DModel,
    MiniMaxH3TransformerBlock,
)
from peft.tuners.lora.layer import Linear
from safetensors.torch import save_file

from solar.cli import main
from tests.solar_video.test_stage0p5_variable_length_packing import _create_varlen_dataset

RECIPES = Path(__file__).resolve().parents[2] / "configs" / "solar_video_audio"


def test_train_packed_h3_through_three_stages(tmp_path: Path) -> None:
    original = Linear.forward, MiniMaxH3TransformerBlock.forward, SwiGLU.forward
    data = _create_varlen_dataset(tmp_path)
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
    save_file(
        {"prompt_embeds": torch.zeros(5, 32, dtype=torch.bfloat16)},
        str(data / "empty-prompt.safetensors"),
    )
    for stage in ("stage0p5", "stage1", "stage1p5"):
        (recipe,) = RECIPES.glob(f"{stage}-varlen-*inversecfg*sp2.yaml")
        cfg = yaml.safe_load(recipe.read_text())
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
            t2va_prob=0.0,
            silence_latents_path=str(data / "silence" / "silence.safetensors"),
            encoder_contract_path=str(data / "encoder-contract.json"),
        )
        cfg["data"]["transport"]["root"] = str(data)
        cfg["distributed"].update(world_size=1, sequence_parallel_size=1)
        cfg["train"].update(global_batch_size=1, max_steps=1)
        cfg["train"]["sequence_packing"].update(
            max_tokens_per_rank=800, packing_buffer_size=6, max_samples_per_pack=4
        )
        cfg["train"]["fsdp"].update(frozen_base_shard_size=1, sharding_strategy="FULL_SHARD")
        if stage == "stage0p5":
            cfg["train"]["inverse_cfg"]["uncond_cache_path"] = str(
                data / "empty-prompt.safetensors"
            )
        else:
            init = cfg["checkpoint"]["initialization"]["student"]
            init["path"] = str(tmp_path / init["stage"])
        cfg["validation"].update(num_inference_steps=2, sample_count=1, smoke_step=1)
        out = tmp_path / stage
        cfg["runtime"]["output_dir"] = str(out)
        path = tmp_path / f"{stage}.yaml"
        path.write_text(yaml.safe_dump(cfg))
        assert main(["train", "--config", str(path)]) == 0
        results = json.loads((out / "metrics.jsonl").read_text())
        assert math.isfinite(results["loss"])
        assert results["packed_samples"] > 1
        assert json.loads((out / "run-result.json").read_text())["status"] == "complete"
        (validation,) = (out / "validation").glob("*/summary.json")
        assert set(json.loads(validation.read_text())["passes"]) == {"live", "ema"}
        assert original == (Linear.forward, MiniMaxH3TransformerBlock.forward, SwiGLU.forward)
