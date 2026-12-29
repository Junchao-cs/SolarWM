"""Native time grids and online text/image conditioning without model downloads."""

from __future__ import annotations

import sys
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from solar.backends.solar_video.data.online import OnlineTextEncoder
from solar.backends.solar_video.data.segments import plan_segments, prepare_online_sample
from solar.errors import BackendContractError, DataContractError


def test_absolute_fixed_seconds_no_drift_and_complete_tail() -> None:
    spec = plan_segments({}, data_cfg={}, num_latents=427, has_anchor=False)
    assert not spec.has_anchor and not spec.text_lengths
    assert spec.video_ends == (36, 71, 107, 142, 177, 212, 248, 283, 318, 353, 389, 424, 427)
    assert spec.audio_ends == (*range(200, 2401, 200), 2417)
    custom = plan_segments({}, data_cfg={"chunking": {"duration_sec": 2.5}}, num_latents=47)
    assert custom.audio_ends == (100, 200, 263)
    assert custom.video_ends[-1] == 47
    short = plan_segments({}, data_cfg={}, num_latents=2)
    assert short.video_sizes == (2,) and short.audio_sizes == (8,)
    # The 15-second cut rounds to the final latent of a 362-frame source.
    tail = plan_segments({}, data_cfg={}, num_latents=107)
    assert tail.video_sizes == (36, 35, 36) and tail.audio_sizes == (200, 200, 203)


def test_preferred_durations_use_original_cuts_with_unbounded_shot_count() -> None:
    cfg = {"chunking": {"mode": "variable"}}
    # Only 12 seconds yields two in-range segments. The first contains twelve shots.
    meta = {"shot_cuts_sec": [*range(13), 24.29]}
    spec = plan_segments(meta, data_cfg=cfg, num_latents=172)
    assert spec.video_ends == (85, 172) and spec.audio_ends == (480, 972)
    # A single long shot remains whole, despite the soft upper bound.
    uncut = plan_segments({"shot_cuts_sec": [0, 24.29]}, data_cfg=cfg, num_latents=172)
    assert uncut.video_ends == (172,) and uncut.audio_ends == (972,)
    cfg["chunking"].update(min_duration_sec=7.0, max_duration_sec=9.0)
    meta = {"shot_cuts_sec": [0, 4, 8, 12, 16, 20, 24.29]}
    assert plan_segments(meta, data_cfg=cfg, num_latents=172).audio_ends == (320, 640, 972)


@pytest.mark.parametrize(
    "cuts", [[], [0, 0, 6.58], [1, 6.58], [0, 5.8], [0, 4, 2, 6.58], [0, float("nan"), 6.58]]
)
def test_no_synthetic_shot_cuts(cuts: list[float]) -> None:
    with pytest.raises(DataContractError):
        plan_segments(
            {"shot_cuts_sec": cuts}, data_cfg={"chunking": {"mode": "variable"}}, num_latents=47
        )


class _Recorder:
    def __init__(self):
        self.calls = []

    def encode(self, text, image=None):
        self.calls.append((text, image is not None))
        tags = torch.ones(len(text), dtype=torch.long)
        if image is not None:
            tags[0] = 0
        return torch.tensor([ord(c) for c in text]).reshape(-1, 1), tags


@pytest.mark.parametrize("mode", ["t2va", "i2va"])
def test_crossing_shots_are_clipped_to_absolute_intervals(mode: str) -> None:
    meta = {
        "caption": "Full clip caption with a future event",
        "global_caption": "Room.",
        "shots": [
            {"id": i, "start_sec": a, "end_sec": b, "caption": f"Cut {i}."}
            for i, (a, b) in enumerate(pairwise((0, 1.5, 5.5, 6.58)), 7)
        ],
    }
    tensors = {"first_frame": torch.zeros(3, 4, 6, dtype=torch.uint8)}
    encoder = _Recorder()
    payload, spec = prepare_online_sample(
        tensors,
        meta,
        encoder=encoder,
        data_cfg={"shot_mode": "multi"},
        cond_mode=mode,
        num_latents=47,
    )
    first = "Room.\n<shot_7> <0.00-1.50> Cut 7.\n<shot_8> <1.50-5.00> Cut 8."
    last = "Room.\n<shot_8> <5.00-5.50> Cut 8.\n<shot_9> <5.50-6.58> Cut 9."
    assert encoder.calls == [(first, mode == "i2va"), (last, False)]
    assert spec.text_lengths == (len(first), len(last))
    assert spec.has_anchor == (mode == "i2va")
    key, tag_key = (
        ("prompt_embeds", "text_token_tags") if mode == "i2va" else ("t2va_embeds", "t2va_tags")
    )
    assert key not in tensors
    assert payload[key].shape == (len(first + last), 1)
    assert payload[tag_key].eq(0).sum() == (mode == "i2va")
    n = sum(spec.prefix(1).text_lengths)
    assert "".join(chr(x) for x in payload[key][:n, 0].tolist()) == first


def test_single_prompt_reused_and_missing_inputs_rejected() -> None:
    recorder = _Recorder()
    kwargs = dict(encoder=recorder, data_cfg={}, num_latents=47)
    _, spec = prepare_online_sample({}, {"caption": "one"}, cond_mode="t2va", **kwargs)
    assert spec.text_lengths == () and len(spec.video_ends) == 2
    assert recorder.calls == [("one", False)]
    with pytest.raises(DataContractError, match="first_frame"):
        prepare_online_sample({}, {"caption": "one"}, cond_mode="i2va", **kwargs)
    with pytest.raises(DataContractError, match="caption"):
        prepare_online_sample({}, {}, cond_mode="t2va", **kwargs)
    kwargs["data_cfg"] = {"shot_mode": "multi"}
    with pytest.raises(DataContractError, match="shot cuts"):
        prepare_online_sample({}, {"caption": "one"}, cond_mode="t2va", **kwargs)


class _Tokenizer:
    def __call__(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [ord(c) for c in text]}

    def convert_tokens_to_ids(self, token):
        return {"<|vision_start|>": 200, "<|image_pad|>": 201, "<|vision_end|>": 202}[token]


class _Vision:
    merge_size = 2

    def __call__(self, *, images, return_tensors):
        assert return_tensors == "pt" and images[0].size == (6, 4)
        assert images[0].getpixel((0, 0)) == (1, 2, 3)
        return {"image_grid_thw": torch.tensor([[1, 2, 4]]), "pixel_values": torch.ones(1)}


class _Qwen(torch.nn.Module):
    dtype = torch.bfloat16

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=51))
        self.calls = 0

    def model(self, *, input_ids, attention_mask, use_cache, output_hidden_states, **kwargs):
        assert not self.training and not self.weight.requires_grad and not torch.is_grad_enabled()
        assert not use_cache and output_hidden_states and attention_mask.all()
        assert ("pixel_values" in kwargs) == bool((input_ids == 201).any())
        self.calls += 1
        states = input_ids.unsqueeze(-1).expand(-1, -1, 5120)
        return SimpleNamespace(hidden_states=[None] * 50 + [states, None])


def test_frozen_encoder_preserves_tokens_and_caches_empty_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Qwen()
    processor = SimpleNamespace(image_processor=_Vision(), create_mm_token_type_ids=lambda x: x)

    def factory(name, result):
        def load(path, *, local_files_only, **kwargs):
            assert local_files_only and Path(path) == tmp_path / name
            return result

        return SimpleNamespace(from_pretrained=load)

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            Qwen3VLForConditionalGeneration=factory("text_encoder", model),
            Qwen2TokenizerFast=factory("tokenizer", _Tokenizer()),
            Qwen3VLProcessor=factory("processor", processor),
        ),
    )
    encoder = OnlineTextEncoder.from_config({"checkpoint_path": tmp_path}, "cpu")
    empty = encoder.empty_prompt()
    assert encoder.empty_prompt() is empty and model.calls == 1
    assert empty[0][0, 0] == ord(" ") and empty[1].tolist() == [1]
    image = torch.tensor([1, 2, 3], dtype=torch.uint8).expand(4, 6, 3)
    for pixels in [image, image.permute(2, 0, 1)]:
        hidden, tags = encoder.encode("go", pixels)
        assert hidden.dtype == torch.bfloat16 and hidden.device.type == "cpu"
        assert tags.tolist() == [1] * len("<Picture 1>: ") + [0, 0, 0, 0, 1, 1]
        assert hidden[-6:, 0].tolist() == [200, 201, 201, 202, ord("g"), ord("o")]
    with pytest.raises(DataContractError, match="uint8"):
        encoder.encode("go", image.float())

    model.config.text_config.num_hidden_layers = 50
    with pytest.raises(BackendContractError, match="more than 50"):
        OnlineTextEncoder.from_config({"checkpoint_path": tmp_path}, "cpu")


@pytest.mark.parametrize("mode", ["t2va", "i2va"])
def test_cached_prompts_are_discarded_in_both_modes(mode: str) -> None:
    tensors = {
        "first_frame": torch.zeros(3, 4, 6, dtype=torch.uint8),
        "target_latents": torch.zeros(24, 47, 4, 4),
        "anchor_latents": torch.zeros(24, 1, 4, 4),
        "prompt_embeds": "stale",
        "text_token_tags": "stale",
        "t2va_embeds": "stale",
        "t2va_tags": "stale",
    }
    payload, _ = prepare_online_sample(
        tensors,
        {"caption": "text"},
        encoder=_Recorder(),
        data_cfg={},
        cond_mode=mode,
        num_latents=47,
    )
    active = (
        {"t2va_embeds", "t2va_tags"} if mode == "t2va" else {"prompt_embeds", "text_token_tags"}
    )
    if mode == "i2va":
        active.add("anchor_latents")
    assert set(payload) == active | {"target_latents"}
    assert all(torch.is_tensor(value) for value in payload.values())
    assert "first_frame" in tensors


@pytest.mark.parametrize(
    "seconds,num_latents", [(5, 37), (10, 72), (15, 107), (20, 142), (30, 217), (60, 427)]
)
def test_last_real_shot_absorbs_codec_padding(seconds: int, num_latents: int) -> None:
    meta = {
        "global_caption": "Room.",
        "shots": [{"start_sec": 0, "end_sec": seconds, "caption": "Enter."}],
    }
    encoder = _Recorder()
    _, spec = prepare_online_sample(
        {},
        meta,
        encoder=encoder,
        data_cfg={"shot_mode": "multi"},
        cond_mode="t2va",
        num_latents=num_latents,
    )
    assert len(spec.video_ends) == seconds // 5
    assert spec.video_ends[-1] == num_latents
    assert encoder.calls[-1][0].endswith(f"-{seconds:.2f}> Enter.")
    explicit = plan_segments(
        {"clip_frame_count": seconds * 24}, data_cfg={}, num_latents=num_latents
    )
    assert explicit.video_ends == spec.video_ends and explicit.audio_ends == spec.audio_ends
    variable = plan_segments(
        {"shot_cuts_sec": [0, seconds]},
        data_cfg={"chunking": {"mode": "variable"}},
        num_latents=num_latents,
    )
    assert variable.video_ends == (num_latents,)
    assert variable.audio_ends == spec.audio_ends[-1:]


def test_explicit_clip_length_checks_encode_padding_and_one_frame_tolerance() -> None:
    cfg = {"chunking": {"mode": "variable"}}
    with pytest.raises(DataContractError, match="clip_frame_count"):
        plan_segments({"clip_frame_count": 470}, data_cfg={}, num_latents=47)
    meta = {"clip_frame_count": 481, "shot_cuts_sec": [0.0, 20.0]}
    spec = plan_segments(meta, data_cfg=cfg, num_latents=142)
    assert spec.video_ends == (142,) and spec.audio_ends == (802,)
    meta["shot_cuts_sec"] = [0, 19.9]
    with pytest.raises(DataContractError, match="Final shot"):
        plan_segments(meta, data_cfg=cfg, num_latents=142)
