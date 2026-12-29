"""Window scheduling, source-aligned A/V slicing, and online prompt contracts."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from solar.backends.solar_video.data.contracts import parse_sample_tensors
from solar.backends.solar_video.data.online import OnlineTextEncoder
from solar.backends.solar_video.data.segments import (
    plan_segments,
    prepare_online_sample,
    window_start_frames,
)
from solar.backends.solar_video.data.windows import WindowRequest
from solar.backends.solar_video.modeling.geometry import temporal_position_grid
from solar.backends.solar_video.modeling.layout import build_bidirectional_layout
from solar.errors import DataContractError

_META = {
    "caption": "Entire clip",
    "global_caption": "Street",
    "shots": [
        {"start_sec": 10 * i, "end_sec": 10 * (i + 1), "caption": f"scene {i}"} for i in range(6)
    ],
}
_CFG = {"shot_mode": "multi", "chunking": {"mode": "variable"}}
_REQ = WindowRequest(17, "clip", 0, 2300, "stage1", "upgraded_df", (1, 2, 2))


class _Encoder:
    def __init__(self):
        self.calls = []

    def count_tokens(self, text, image=None):
        return 5 if image is None else 9

    def encode(self, text, image=None):
        self.calls.append((text, int(image[0, 0, 0]) if image is not None else None))
        size = self.count_tokens(text, image)
        return torch.ones(size, 8), torch.ones(size, dtype=torch.long)


def _source():
    return {
        "target_latents": torch.arange(427).view(1, 427, 1, 1).expand(2, -1, 4, 4),
        "audio_latents": torch.arange(2417).view(1, 1, -1).expand(2, 32, -1),
        "audio_valid_fraction": torch.linspace(0, 1, 2417),
        "first_frame": torch.zeros(4, 4, 3, dtype=torch.uint8),
        "anchor_latents": torch.zeros(2, 1, 4, 4),
        "window_start_frames": torch.arange(240, 1440, 240),
        "window_first_frames": torch.arange(1, 6, dtype=torch.uint8)
        .view(5, 1, 1, 1)
        .expand(-1, 4, 4, 3),
        "window_anchor_latents": torch.arange(1, 6)
        .view(5, 1, 1, 1, 1)
        .expand(-1, 2, 1, 4, 4)
        .float(),
    }


def _read(source, mode, req, cfg=_CFG):
    encoder = _Encoder()
    tensors, spec = prepare_online_sample(
        source, _META, encoder=encoder, data_cfg=cfg, cond_mode=mode, num_latents=427, window=req
    )
    assert not any(k.startswith("window_") for k in tensors)
    sample = parse_sample_tensors(
        "clip",
        tensors,
        _META,
        cond_mode=mode,
        allow_variable_length=True,
        latent_height=4,
        latent_width=4,
        latent_channels=2,
        segments=spec,
    )
    return sample, encoder.calls


@pytest.mark.parametrize("mode", ["i2va", "t2va"])
@pytest.mark.parametrize(
    ("stage", "forcing", "budget"),
    [
        ("stage0p5", "upgraded_df", 2300),
        ("stage1", "upgraded_df", 2300),
        ("stage1", "single_chunk_tf", 2300),
        ("stage1", "parallel_tf", 4500),
        ("stage1p5", "upgraded_df", 2300),
    ],
)
def test_complete_coverage_then_overlaps(stage, forcing, budget, mode):
    source = _source()
    full = plan_segments(_META, data_cfg=_CFG, num_latents=427)
    assert window_start_frames(_META, data_cfg=_CFG, num_latents=427) == (240, 480, 720, 960, 1200)
    starts = []
    for epoch in range(6):
        request = replace(_REQ, stage=stage, forcing_mode=forcing, budget=budget, epoch=epoch)
        sample, calls = _read(source, mode, request)
        spec = sample.segments
        start = spec.audio_offset // 400
        starts.append(start)
        assert len(calls) == len(spec.video_ends) == 2
        assert spec.video_offset == (0, *full.video_ends)[start]
        v0, v1 = spec.video_offset, full.video_ends[start + 1]
        a0, a1 = spec.audio_offset, full.audio_ends[start + 1]
        assert torch.equal(sample.target_latents, source["target_latents"][:, v0:v1].bfloat16())
        assert torch.equal(sample.audio_latents, source["audio_latents"][..., a0:a1].bfloat16())
        assert torch.equal(sample.audio_valid_fraction, source["audio_valid_fraction"][a0:a1])
        assert request.tokens(spec, len(sample.text_token_tags), 4, 4) <= budget
        assert calls[0][0] == f"Street\n<shot_{start + 1}> <0.00-10.00> scene {start}"
        assert calls[1] == (f"Street\n<shot_{start + 2}> <10.00-20.00> scene {start + 1}", None)
        if mode == "i2va":
            assert calls[0][1] == start
            assert sample.anchor_latents.eq(start).all()
        else:
            assert calls[0][1] is None and sample.anchor_latents is None
    assert sorted(starts[:3]) == [0, 2, 4]
    assert sorted(starts[3:5]) == [1, 3]
    assert starts[5] == starts[0]


def test_shared_caption_and_clock_phase_after_rebasing():
    cfg = {"chunking": {"mode": "fixed", "duration_sec": 10}}
    sample, calls = _read(_source(), "t2va", replace(_REQ, epoch=3), cfg)
    assert calls == [("Entire clip", None)]
    spec = sample.segments.prefix(1)
    assert spec.video_offset % 5 and spec.audio_offset > 0
    layout = build_bidirectional_layout(
        sample.text_token_tags, spec.video_ends[-1], 4, 4, spec.audio_ends[-1], segments=spec
    )
    times = layout.position_ids[layout.noisy_video_indices[::4], 0]
    expected = temporal_position_grid(427)[spec.video_offset : spec.video_offset + len(times)]
    np.testing.assert_allclose(times, expected - spec.audio_offset + 5)
    assert layout.position_ids[layout.audio_indices[0], 0] == 5


def test_legacy_anchor_warning_and_full_clip():
    source = {k: v for k, v in _source().items() if not k.startswith("window_")}
    with pytest.warns(UserWarning, match="I2VA keeps the prefix"):
        sample, _ = _read(source, "i2va", replace(_REQ, epoch=3))
    assert sample.segments.video_offset == 0 and sample.segments.audio_ends[-1] == 800
    full, calls = _read(source, "i2va", replace(_REQ, budget=10000))
    assert full.target_latents.shape[1] == 427 and len(calls) == 6
    sample, _ = _read(source, "t2va", replace(_REQ, epoch=3))
    assert sample.segments.video_offset > 0


def test_bad_window_cache_and_incomplete_source_rejected():
    source = _source()
    source["window_start_frames"][0] = 480
    with pytest.raises(DataContractError, match="unique"):
        _read(source, "i2va", _REQ)
    del source["window_anchor_latents"]
    with pytest.raises(DataContractError, match="anchor latents"):
        _read(source, "i2va", _REQ)
    source["audio_valid_fraction"] = torch.zeros(2416)
    with pytest.raises(DataContractError, match="audio_valid_fraction"):
        _read(source, "t2va", _REQ)
    with pytest.raises(DataContractError, match="standalone window"):
        _read(_source(), "t2va", replace(_REQ, budget=100))


def test_prompt_length_changes_window_and_is_checked_after_encoding():
    spec = plan_segments(_META, data_cfg=_CFG, num_latents=427, has_anchor=False)
    start, end = _REQ.choose(spec, 4, 4, starts=range(6), prompt_length=lambda first, index: 200)
    assert end == start + 1

    class _Underestimate(_Encoder):
        def encode(self, text, image=None):
            return torch.ones(200, 8), torch.ones(200, dtype=torch.long)

    with pytest.raises(DataContractError, match="encoded window requires"):
        prepare_online_sample(
            _source(),
            _META,
            encoder=_Underestimate(),
            data_cfg=_CFG,
            cond_mode="t2va",
            num_latents=427,
            window=_REQ,
        )


def test_count_native_tokens_without_model_forward():
    sizes = []

    def patches(h, w):
        sizes.append((h, w))
        return 24

    processor = SimpleNamespace(
        image_processor=SimpleNamespace(merge_size=2, get_number_of_image_patches=patches)
    )

    def tokenizer(text, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": list(text)}

    encoder = OnlineTextEncoder(
        text_encoder=torch.nn.Identity(),
        tokenizer=tokenizer,
        processor=processor,
        device="cpu",
    )
    assert encoder.count_tokens("room") == 4
    for shape in ((6, 4, 3), (3, 6, 4)):
        assert encoder.count_tokens("room", torch.zeros(shape, dtype=torch.uint8)) == (
            len("<Picture 1>: room") + 6 + 2
        )
    assert sizes == [(6, 4)]


def test_window_choose_ignores_prepopulated_text_lengths_and_handles_missing_meta(tmp_path) -> None:
    """WindowRequest.choose must not double-count spec.text_lengths into anchor cost."""
    from solar.backends.solar_video.data import IndexRow, PreencodedStream, write_index
    from solar.backends.solar_video.modeling.layout import SegmentSpec

    # Stage 1 causal tokens for 2 segments (10+10 video latents @4x4 -> 80 rows, 50+50 audio -> 200)
    # plus 4-token anchor + 10 text tokens = 294 <= 300; pre-populated text_lengths=(100, 100)
    # must not inflate anchor cost by +199 tokens.
    req = WindowRequest(17, "clip", 0, 300, "stage1", "upgraded_df", (1, 2, 2))
    spec = SegmentSpec((10, 20), (50, 100), text_lengths=(100, 100), has_anchor=True)
    assert req.choose(spec, 4, 4, starts=(0, 1), prompt_length=lambda _f, _i: 5) == (0, 2)

    # Condition-only rows may have no metadata.
    import io
    import tarfile

    from safetensors.torch import save as save_safetensors

    tar_path = tmp_path / "cond_only.tar"
    raw = save_safetensors(
        {
            "first_frame": torch.zeros(64, 64, 3, dtype=torch.uint8),
            "anchor_latents": torch.zeros(24, 1, 4, 4, dtype=torch.bfloat16),
        }
    )
    with tarfile.open(tar_path, "w") as tf:
        info = tarfile.TarInfo(name="row0.safetensors")
        info.size = len(raw)
        tf.addfile(info, io.BytesIO(raw))
    write_index(tmp_path / "test.jsonl", [IndexRow("s0", "cond_only.tar", "row0")])
    stream = PreencodedStream(
        {
            "transport": {"kind": "local", "root": str(tmp_path)},
            "index_root": str(tmp_path),
            "test_index": "test.jsonl",
            "text_encoding": "online",
            "latent_height": 4,
            "latent_width": 4,
            "encoded_latents": 7,
        },
        split="test",
        allow_condition_only=True,
        text_encoder=_Encoder(),
    )
    try:
        # Missing caption raises DataContractError (not AttributeError on meta=None).
        with pytest.raises(DataContractError, match="caption"):
            stream.read_row(stream.rows[0])
    finally:
        stream.close()
