"""Segment boundaries, prompt isolation, and token accounting for joint AV training."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from solar.backends.solar_video.modeling.geometry import audio_edge
from solar.backends.solar_video.modeling.layout import (
    NOISY_ROLE,
    SegmentSpec,
    build_bidirectional_layout,
    build_causal_joint_layout,
    build_packed_bidirectional_layout,
    build_packed_causal_joint_layout,
    estimate_causal_tokens,
)
from solar.backends.solar_video.modeling.transformer import build_synthetic_minimax_h3_model


def test_segment_boundaries_and_prefix() -> None:
    spec = SegmentSpec((2, 7, 9), (3, 9, 12), (2, 7, 3), False)
    assert spec.video_sizes == (2, 5, 2)
    assert spec.audio_sizes == (3, 6, 3)
    assert spec.prefix(2) == SegmentSpec((2, 7), (3, 9), (2, 7), False)
    with pytest.raises(ValueError, match="prefix"):
        spec.prefix(0)
    with pytest.raises(ValueError, match="strictly increasing"):
        SegmentSpec((2, 2), (3, 5))
    with pytest.raises(ValueError, match="same nonzero length"):
        SegmentSpec((2,), (3, 5))
    with pytest.raises(ValueError, match="one length per segment"):
        SegmentSpec((2,), (3,), (2, 2))
    with pytest.raises(ValueError, match="number of prompt"):
        build_bidirectional_layout([1], 9, 4, 4, 12, segments=spec)
    with pytest.raises(ValueError, match="cover"):
        build_bidirectional_layout([1] * 12, 9, 4, 4, 11, segments=spec)


@pytest.mark.parametrize("anchor", [False, True])
def test_append_prompt_preserves_av_positions_and_refiner_splits(anchor: bool) -> None:
    spec = SegmentSpec((2, 7, 9), (3, 9, 12), (2, 7, 3), anchor)
    tags = [1] * 12
    full = build_bidirectional_layout(tags, 9, 4, 4, 12, segments=spec)
    assert full.num_condition_video_rows == 4 * int(anchor)
    assert full.transformer_kwargs()["text_segment_lengths"] == (2, 7, 3)
    text_positions = full.position_ids[full.text_indices, 0]
    np.testing.assert_array_equal(text_positions, [0, 1, -2, -1, 0, 1, 2, 3, 4, 8, 9, 10])
    one = build_bidirectional_layout(tags[:2], 2, 4, 4, 3, segments=spec.prefix(1))
    np.testing.assert_array_equal(
        full.position_ids[full.video_indices[: len(one.video_indices)]],
        one.position_ids[one.video_indices],
    )
    np.testing.assert_array_equal(
        full.position_ids[full.audio_indices.reshape(2, 12)[:, :3].flatten()],
        one.position_ids[one.audio_indices],
    )
    packed = build_packed_bidirectional_layout(
        [(tags, 9, 12, anchor, spec), ([1] * 5, 2, 3, False)], 4, 4
    )
    assert packed.text_segment_lengths == (2, 7, 3, 5)
    np.testing.assert_array_equal(packed.position_ids[: full.sequence_length], full.position_ids)


@pytest.mark.parametrize("anchor", [False, True])
@pytest.mark.parametrize(
    ("mode", "split", "lengths", "frames", "steps"),
    [
        ("parallel_tf", None, (2, 7, 3), 9, 12),
        ("upgraded_df", 0, (2, 7, 3), 9, 12),
        ("upgraded_df", 1, (2, 7, 3), 7, 9),
        ("single_chunk_tf", 0, (2,), 2, 3),
        ("single_chunk_tf", 1, (2, 7), 5, 6),
    ],
)
def test_packed_causal_accounting(
    anchor: bool, mode: str, split: int | None, lengths: tuple[int, ...], frames: int, steps: int
) -> None:
    spec = SegmentSpec((2, 7, 9), (3, 9, 12), (2, 7, 3), anchor)
    size = estimate_causal_tokens(
        12, 3, 4, 4, forcing_mode=mode, sampled_chunk=split, segments=spec
    )
    item = ([1] * sum(lengths), 3, split, spec)
    packed = build_packed_causal_joint_layout(
        [item, item], forcing_mode=mode, height=4, width=4, pad_to_length=2 * size + 13
    )
    assert packed.active_tokens == 2 * size
    assert packed.doc_spans == ((0, size), (size, size * 2))
    assert packed.text_segment_lengths == lengths * 2
    assert packed.noisy_video_frames == (frames, frames)
    assert packed.noisy_audio_steps == (steps, steps)
    for i in range(2):
        assert len(packed.sample_condition_video_indices[i]) == 4 * int(anchor)
        assert len(packed.video_indices[packed.noisy_video_output_slices[i]]) == 4 * frames
        assert len(packed.audio_indices[packed.noisy_audio_output_slices[i]]) == 2 * steps
    for start, stop, spans, _, _ in packed.plan.segments:
        lo, hi = packed.doc_spans[start // size]
        assert stop <= hi
        assert all(lo <= a < b <= hi for a, b in spans)


def test_compact_rollout_keeps_only_sink_and_prior_segment() -> None:
    spec = SegmentSpec((1, 3, 8, 10), (2, 5, 11, 14), (2, 3, 2, 4), False)
    layout = build_causal_joint_layout(
        [1] * 11,
        chunks=4,
        segments=spec,
        current_only=True,
        height=4,
        width=4,
        max_prior_clean_chunks=1,
        video_sink_latents=5,
        compact_clean_history=True,
    )
    assert layout.clean_video_rows == (1 + 5) * 4
    assert layout.clean_audio_rows == 6 * 2
    assert layout.noisy_audio_steps == 3
    np.testing.assert_array_equal(layout.chunks[layout.video_indices], [0] * 4 + [2] * 20 + [3] * 8)
    assert layout.text_segment_lengths == spec.text_lengths


def test_shared_prompt_matches_legacy_causal_layout() -> None:
    spec = SegmentSpec((5, 10), (audio_edge(1), audio_edge(2)))
    shared = build_causal_joint_layout([1, 0, 1], chunks=2, height=4, width=4, segments=spec)
    legacy = build_causal_joint_layout([1, 0, 1], chunks=2, height=4, width=4)
    assert shared.plan == legacy.plan
    assert "text_segment_lengths" not in shared.transformer_kwargs()
    for name, value in shared.transformer_kwargs().items():
        np.testing.assert_array_equal(value, legacy.transformer_kwargs()[name])


@pytest.mark.parametrize("parallel", [True, False])
@torch.no_grad()
def test_future_prompt_and_clean_target_cannot_leak_through_refiner_or_attention(
    parallel: bool,
) -> None:
    torch.manual_seed(94)
    spec = SegmentSpec((2, 5), (3, 8), (3, 4), True)
    layout = build_causal_joint_layout(
        [1, 0, 1, 1, 1, 1, 1],
        chunks=2,
        height=4,
        width=4,
        segments=spec,
        lower_triangular=not parallel,
        num_clean_chunks=None if parallel else 0,
    ).to("cpu")
    model = build_synthetic_minimax_h3_model(
        hidden_size=64,
        num_heads=2,
        head_dim=32,
        ffn_inner_dim=128,
        dtype=torch.float32,
    ).eval()
    video = torch.randn(1, len(layout.video_indices), 96)
    audio = torch.randn(1, len(layout.audio_indices), 32)
    prompt = torch.randn(1, 7, 64)
    times, _, indices = layout.times(0.5, 0.5)

    def predict() -> tuple[torch.Tensor, torch.Tensor]:
        return model(
            video,
            audio,
            prompt,
            times,
            indices,
            attention_mask=layout.plan,
            return_dict=False,
            **layout.transformer_kwargs(),
        )

    before = predict()
    prompt[:, 3:] *= -1
    after = predict()
    for orig, changed, rows in zip(
        before, after, (layout.video_indices, layout.audio_indices), strict=True
    ):
        early = layout.chunks[rows] == 0
        late = (layout.chunks[rows] == 1) & (layout.roles[rows] == NOISY_ROLE)
        assert torch.equal(orig[:, early], changed[:, early])
        assert not torch.equal(orig[:, late], changed[:, late])
    if parallel:
        video[:, layout.condition_video_rows : layout.condition_video_rows + 8] *= -1
        for orig, changed, rows in zip(
            after, predict(), (layout.video_indices, layout.audio_indices), strict=True
        ):
            noisy = layout.roles[rows] == NOISY_ROLE
            early = layout.chunks[rows] == 0
            assert torch.equal(orig[:, noisy & early], changed[:, noisy & early])
            assert not torch.equal(orig[:, noisy & ~early], changed[:, noisy & ~early])
