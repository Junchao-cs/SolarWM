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
from tests.solar_video.recipes import H3_RECIPES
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
    recipes = sorted(H3_RECIPES.glob("stage*-varlen-*.yaml"))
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
        cfg["validation"].update(num_inference_steps=2, sample_count=1, smoke_step=1)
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
