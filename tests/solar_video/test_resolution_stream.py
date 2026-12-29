"""End-to-end window scheduling across shared WebDataset sources and resolutions."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from solar.backends.minimax_h3.official_codec import OfficialH3Codec
from solar.backends.solar_video.config import validate_config
from solar.backends.solar_video.data import (
    IndexRow,
    PreencodedStream,
    build_training_stream,
    write_index,
    write_tar_shard,
)
from solar.backends.solar_video.data.anchors import encode_window_anchors
from solar.errors import ConfigurationError, DataContractError
from tests.solar_video.recipes import H3_RECIPES

_META = {
    "clip_frame_count": 1440,
    "global_caption": "A journey",
    "shots": [
        {"start_sec": i * 10, "end_sec": (i + 1) * 10, "caption": f"View {i}"} for i in range(6)
    ],
}


class _Encoder:
    def count_tokens(self, text, image=None):
        return 3 if image is None else 5

    def encode(self, text, image=None):
        size = self.count_tokens(text, image)
        key = int(text[-1])
        if image is not None:
            assert image[0, 0, 0].item() == key
        return torch.full((size, 32), float(key)), torch.ones(size, dtype=torch.long)


def _dataset(root: Path, *, sources=1):
    data = dict(
        transport=dict(kind="local", root=str(root)),
        index_root=str(root),
        variable_length=True,
        shot_mode="multi",
        text_encoding="online",
        chunking=dict(mode="variable"),
        window_sampling="rotate",
        t2va_prob=0.7,
        resolutions=[],
        test_index="64/index.jsonl",
        latent_height=4,
        latent_width=4,
    )
    for width, cap in [(64, 3600), (96, 1350)]:
        folder = root / str(width)
        folder.mkdir()
        image = torch.zeros((64, width, 3), dtype=torch.uint8)

        def encode(pixels, *, seed, width=width):
            assert seed == 42 and pixels.shape == (1, 3, 1, 64, width)
            return torch.full((1, 24, 1, 4, width // 16), float(pixels[0, 0, 0, 0, 0]))

        codec = SimpleNamespace(device="cpu", _video_latents=encode)
        tensors = dict(
            first_frame=image.clone(),
            anchor_latents=torch.zeros(24, 1, 4, width // 16),
            target_latents=torch.randn(24, 427, 4, width // 16),
            audio_latents=torch.randn(2, 32, 2417),
        )
        tensors.update(
            encode_window_anchors(
                _META,
                data_cfg=data,
                num_latents=427,
                read_frame=lambda i, image=image: image.fill_(i // 240),
                encode_frame=lambda frame, codec=codec: OfficialH3Codec.encode_rgb_anchor(
                    codec, frame
                ),
            )
        )
        assert tensors["window_start_frames"].tolist() == [240, 480, 720, 960, 1200]
        write_tar_shard(folder / "train.tar", {"row": (tensors, _META)})
        rows = [IndexRow(f"movie{i}", "train.tar", "row") for i in range(sources)]
        write_index(folder / "index.jsonl", rows)
        data["resolutions"].append(
            dict(
                height=64,
                width=width,
                train_index=f"{width}/index.jsonl",
                shard_prefix=str(width),
                max_tokens_per_rank=cap,
            )
        )
        if width == 64:
            write_tar_shard(root / "train.tar", {"row": (tensors, _META)})
    return data


def _stream(data, **packing):
    return build_training_stream(
        data,
        text_encoder=_Encoder(),
        stage="stage1",
        sp_size=2,
        packing_cfg=dict(
            enabled=True,
            max_tokens_per_rank=50,
            packing_buffer_size=5,
            pad_to_max_tokens=True,
            **packing,
        ),
    )


@pytest.mark.parametrize("shuffle", ["global", "shard_window"])
def test_two_resolutions_preserve_coverage_and_replay(tmp_path, shuffle):
    data = _dataset(tmp_path)
    data["shuffle_mode"] = shuffle
    stream = _stream(data, max_samples_per_pack=1)
    replay = _stream(data, max_samples_per_pack=1)
    starts, modes, widths = [], set(), []
    for i in range(12):
        batch = stream.next()
        if i == 0:
            state = json.loads(json.dumps(stream.state_dict()))
            assert len(state["buffer"]) == 4
            replay.load_state_dict(state)
        else:
            other = replay.next()
            assert batch.sample_tokens == other.sample_tokens
            a, b = batch.samples[0], other.samples[0]
            assert (a.cond_mode, a.segments) == (b.cond_mode, b.segments)
            torch.testing.assert_close(a.target_latents, b.target_latents)
            torch.testing.assert_close(a.prompt_embeds, b.prompt_embeds)
        sample = batch.samples[0]
        spec = sample.segments
        width = sample.target_latents.shape[-1]
        modes.add(sample.cond_mode)
        widths.append(width)
        assert batch.active_tokens <= batch.padded_tokens == (7200 if width == 4 else 2700)
        assert batch.active_tokens == (
            sample.target_latents.shape[1] * width
            + 2 * sample.audio_latents.shape[-1]
            + len(sample.prompt_embeds)
            + int(sample.has_anchor) * width
        )
        if width == 4:
            assert spec.video_offset == 0 and spec.video_ends[-1] == 427
        else:
            starts.append(spec.audio_offset // 400)
            if sample.has_anchor:
                assert sample.anchor_latents[0, 0, 0, 0].item() == starts[-1]
    assert modes == {"i2va", "t2va"}
    assert widths[0] != widths[1] and widths == widths[:2] * 6
    assert sorted(starts[:3]) == [0, 2, 4] and sorted(starts[3:5]) == [1, 3]
    assert starts[0] == starts[5]
    data["resolutions"][1]["max_tokens_per_rank"] += 10
    with pytest.raises(DataContractError, match="changed"):
        _stream(data).load_state_dict(state)
    stream.close()
    replay.close()


@pytest.mark.parametrize("strategy", ["first_fit", "best_fit"])
def test_mixed_lookahead_only_packs_equal_shapes(tmp_path, strategy):
    data = _dataset(tmp_path, sources=8)
    for entry in data["resolutions"]:
        entry["max_tokens_per_rank"] = 12000
    stream = _stream(data, strategy=strategy)
    sizes = set()
    for _ in range(12):
        batch = stream.next()
        assert len({s.target_latents.shape[-2:] for s in batch.samples}) == 1
        sizes.add(batch.samples[0].target_latents.shape[-1])
        assert 0 < batch.active_tokens <= 24000
    assert sizes == {4, 6}
    stream.close()
    validation = PreencodedStream(data, split="test", text_encoder=_Encoder())
    sample = validation.fixed_samples(1, cond_mode="t2va")[0]
    assert sample.target_latents.shape == (24, 427, 4, 4)
    validation.close()


@pytest.mark.parametrize(
    "entry",
    [
        dict(weight=True),
        dict(weight=0),
        dict(width=720),
        dict(shard_prefix="../outside"),
        dict(max_tokens_per_rank=0),
        dict(unknown_field=1),
    ],
)
def test_invalid_resolution_entries(entry):
    config = yaml.safe_load(next(H3_RECIPES.glob("*.yaml")).read_text())
    base = dict(height=480, width=864, train_index="low.jsonl")
    config["data"]["resolutions"] = [base | entry]
    with pytest.raises(ConfigurationError, match="resolutions"):
        validate_config(config)


def test_single_resolution_recipe_can_resume_legacy_prefix_policy(tmp_path):
    data = _dataset(tmp_path)
    data.pop("resolutions")
    data.update(train_index=data["test_index"], t2va_prob=1.0)

    def make():
        return build_training_stream(
            data,
            text_encoder=_Encoder(),
            stage="stage1",
            packing_cfg=dict(
                enabled=True,
                max_tokens_per_rank=2300,
                packing_buffer_size=2,
                max_samples_per_pack=1,
                oversize_policy="crop_chunks",
            ),
        )

    rotating = make()
    assert {rotating.next().samples[0].segments.audio_offset for _ in range(3)} == {0, 800, 1600}
    rotating.close()
    data.pop("window_sampling")
    old = make()
    assert old.next().samples[0].segments.audio_offset == 0
    saved = old.state_dict()
    old.close()
    data["window_sampling"] = "prefix"
    restored = make()
    restored.load_state_dict(saved)
    assert {restored.next().samples[0].segments.audio_offset for _ in range(5)} == {0}
    restored.close()
    data["window_sampling"] = "rotate"
    with pytest.raises(DataContractError, match="changed"):
        make().load_state_dict(saved)
