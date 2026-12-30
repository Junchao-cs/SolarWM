"""End-to-end tests of temporal prompts with causal training, packing, and resume."""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import pytest
import torch
import yaml

from solar.backends.solar_video.config import validate_config
from solar.backends.solar_video.data import (
    CanonicalSampler,
    IndexRow,
    PackedPreencodedStream,
    PreencodedStream,
    ReaderIdentity,
    compute_sample_causal_tokens,
    write_index,
    write_tar_shard,
)
from solar.backends.solar_video.training import Stage1Core
from solar.errors import ConfigurationError, DataContractError
from tests.solar_video.recipes import H3_RECIPES
from tests.solar_video.test_stage1_forcing_modes_and_packing import _make_fp32_stage1_model


class _Text:
    def encode(self, text, image=None):
        tags = [1, 0, 0, 1] if image is not None else [1, 1]
        gen = torch.Generator().manual_seed(sum(map(ord, text)))
        return torch.randn((len(tags), 32), generator=gen), torch.tensor(tags)


@pytest.fixture
def dataset(tmp_path: Path):
    samples = {}
    rows = []
    for i in range(5):
        key = str(i)
        tensors = {
            "target_latents": torch.randn(24, 17, 4, 4),
            "first_frame": torch.zeros(64, 64, 3, dtype=torch.uint8),
            "anchor_latents": torch.randn(24, 1, 4, 4),
            "audio_latents": torch.randn(2, 32, 93),
        }
        times = [0.0, 0.55, 1.35, 56 / 24]
        meta = {
            "global_caption": "A river",
            "shots": [
                {"start_sec": a, "end_sec": b, "caption": str(j)}
                for j, (a, b) in enumerate(pairwise(times))
            ],
        }
        samples[key] = tensors, meta
        rows.append(IndexRow(key, "train.tar", key))
    write_tar_shard(tmp_path / "train.tar", samples)
    write_index(tmp_path / "index.jsonl", rows)
    return dict(
        transport=dict(root=str(tmp_path), kind="local"),
        index_root=str(tmp_path),
        train_index="index.jsonl",
        variable_length=True,
        latent_width=4,
        latent_height=4,
        shot_mode="multi",
        text_encoding="online",
        t2va_prob=0.7,
        chunking=dict(mode="variable", min_duration_sec=0.5, max_duration_sec=1.0),
    )


@pytest.mark.parametrize("mode", ["upgraded_df", "parallel_tf", "single_chunk_tf"])
@pytest.mark.parametrize("rf", [False, True])
def test_online_mixed_training_and_rollout(dataset, mode, rf):
    stream = PreencodedStream(dataset, text_encoder=_Text())
    samples = [
        stream.read_row(row, cond_mode=condition)
        for row, condition in zip(stream.rows[:2], ["t2va", "i2va"], strict=True)
    ]
    stream.close()
    assert samples[0].segments.audio_ends == (22, 54, 93)
    model, lora = _make_fp32_stage1_model()
    cfg = dict(
        stage="stage1",
        forcing_mode=mode,
        inverse_cfg=dict(enabled=True, schedule="sigma", scale=3.5),
    )
    if rf:
        cfg.update(
            stage="stage1p5",
            resampling_forcing=dict(
                enabled=True,
                num_steps=2,
                timestep_mode="per_chunk",
                resampling_prob=1.0,
                kv_cache=True,
            ),
        )
    core = Stage1Core(
        model,
        torch.zeros(2, 32, 263),
        torch.device("cpu"),
        cfg,
        latent_height=4,
        latent_width=4,
        uncond_prompt_embeds=torch.zeros(1, 32),
        uncond_text_token_tags=torch.tensor([1]),
        rollout_max_prior_clean_chunks=1,
        video_sink_latents=5,
    )
    chosen = [0, 2] if mode != "parallel_tf" else [None, None]
    seeds = [11, 22]
    costs = [
        compute_sample_causal_tokens(
            sample, latent_height=4, latent_width=4, forcing_mode=mode, sampled_chunk=i
        )
        for sample, i in zip(samples, chosen, strict=True)
    ]
    separate = torch.stack(
        [
            core.forward_loss(sample, noise_seed=seed, presampled_chunk=i)
            for sample, seed, i in zip(samples, seeds, chosen, strict=True)
        ]
    ).mean()
    separate.backward()
    grads = [p.grad.detach().clone() for p in lora.parameters]
    model.zero_grad(set_to_none=True)
    packed = core.forward_packed_loss(
        samples, sample_noise_seeds=seeds, presampled_chunks=chosen, pad_to_tokens=sum(costs) + 17
    )
    assert packed.isfinite()
    torch.testing.assert_close(separate, packed, rtol=1e-5, atol=1e-5)
    packed.backward()
    for p, ref in zip(lora.parameters, grads, strict=True):
        torch.testing.assert_close(p.grad, ref, rtol=1e-4, atol=1e-4)
    for s in samples:
        gen = core.generate(s, num_inference_steps=1)
        assert gen.video.shape[2] == 17 and gen.audio.shape[-1] == 93
    if mode != "parallel_tf":
        first, _ = core._prepare_sample(samples[0], None, presampled_chunk=0)
        assert first.clean_part is None and first.inputs.anchor.shape[1] == 0
        assert first.noisy_audio_sizes == ((22,) if mode == "single_chunk_tf" else (22, 32, 39))
        assert first.inputs.tags.numel() == (2 if mode == "single_chunk_tf" else 6)


def test_resume_uses_identical_condition_and_complete_boundaries(dataset):
    def packed_stream():
        return PackedPreencodedStream(
            PreencodedStream(dataset, text_encoder=_Text()),
            stage="stage1",
            forcing_mode="single_chunk_tf",
            token_budget=152,
            latent_height=4,
            latent_width=4,
            packing_buffer_size=4,
            oversize_policy="crop_chunks",
            max_samples_per_pack=1,
        )

    stream = packed_stream()
    stream.next()
    state = json.loads(json.dumps(stream.state_dict()))
    assert state["buffer"]
    replay = packed_stream()
    replay.load_state_dict(state)
    for _ in range(16):
        a, b = stream.next(), replay.next()
        assert a.active_tokens == b.active_tokens <= 152 and a.sampled_chunks == b.sampled_chunks
        x, y = a.samples[0], b.samples[0]
        assert (x.sample_id, x.cond_mode, x.segments) == (y.sample_id, y.cond_mode, y.segments)
        torch.testing.assert_close(x.prompt_embeds, y.prompt_embeds)
        assert x.segments.audio_ends[-1] == x.audio_latents.shape[-1]
        assert x.segments.video_ends[-1] == x.target_latents.shape[1]
        assert x.prompt_embeds.shape[0] == sum(x.segments.text_lengths)
    assert stream.cropped_oversize > 0
    dataset["chunking"]["max_duration_sec"] = 1.5
    with pytest.raises(DataContractError, match="changed"):
        packed_stream().load_state_dict(state)


@pytest.mark.parametrize(
    "shuffle,shards", [("global", 1), ("shard_window", 1), ("shard_window", 5)]
)
def test_one_source_visit_per_epoch_across_data_replicas(shuffle, shards):
    rows = [IndexRow(str(i), str(i % shards), str(i), source_group=str(i % 13)) for i in range(29)]
    samplers = [
        CanonicalSampler(
            rows, identity=ReaderIdentity(rank, 3), shuffle_mode=shuffle, unique_sources=True
        )
        for rank in range(3)
    ]
    result = [[] for _ in range(3)]
    for sampler in samplers:
        while sampler.epoch < 3:
            item = sampler.next_row()
            if sampler.epoch < 3:
                result[sampler.epoch].append(item.source_group)
    for epoch in result:
        assert sorted(epoch) == sorted({r.source_group for r in rows})


def test_online_config_bounds():
    for path in H3_RECIPES.glob("*.yaml"):
        cfg = yaml.safe_load(path.read_text())
        if cfg["train"].get("whole_group_causal"):
            assert cfg["data"]["shot_mode"] == "multi"
            assert cfg["data"]["window_sampling"] == "prefix"
            validate_config(cfg)
            continue
        assert cfg["data"]["t2va_prob"] == 0.7
        assert cfg["data"]["text_encoding"] == "online"
        assert cfg["data"]["shot_mode"] == "single"
        assert cfg["data"]["chunking"] == dict(
            mode="fixed", duration_sec=5, min_duration_sec=10, max_duration_sec=15
        )
        assert cfg["train"]["inverse_cfg"]["schedule"] == "constant"
        validate_config(cfg)
    cfg["data"]["chunking"]["min_duration_sec"] = 20
    with pytest.raises(ConfigurationError, match="min_duration_sec"):
        validate_config(cfg)
