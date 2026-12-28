"""Test the video patch layout and causal attention windows."""

from __future__ import annotations

import torch

from solar.backends.solar_video.modeling.layout import (
    CLEAN_ROLE,
    NOISY_ROLE,
    build_bidirectional_layout,
    build_causal_joint_layout,
    patchify_video,
    unpatchify_video,
)


def test_patchify_unpatchify_roundtrip() -> None:
    x = torch.randn(2, 24, 7, 6, 8)
    rows = patchify_video(x, patch_size=(1, 2, 2))
    assert tuple(rows.shape) == (2, 7 * 3 * 4, 24 * 4)
    restored = unpatchify_video(rows, 7, 6, 8, patch_size=(1, 2, 2))
    assert torch.equal(x, restored)


def test_w9_vs_w6_causal_visibility_windows() -> None:
    tags = [1, 0, 0, 1, 1]
    w9 = build_causal_joint_layout(
        tags, chunks=9, current_only=False, height=4, width=4, max_prior_clean_chunks=8
    )
    w6 = build_causal_joint_layout(
        tags, chunks=9, current_only=False, height=4, width=4, max_prior_clean_chunks=5
    )

    # Locate the last noisy segment (chunk 8):
    last_w9_spans = w9.plan.segments[-1][2]
    last_w6_spans = w6.plan.segments[-1][2]

    def _visible_clean_chunks(layout, spans) -> set[int]:
        seen: set[int] = set()
        for a, b in spans:
            mask = layout.roles[a:b] == CLEAN_ROLE
            seen.update(int(c) for c in layout.chunks[a:b][mask].tolist())
        return seen

    assert int(w9.roles[w9.plan.segments[-1][0]]) == NOISY_ROLE
    assert _visible_clean_chunks(w9, last_w9_spans) == set(range(0, 8))  # all 8 prior clean chunks!
    assert _visible_clean_chunks(w6, last_w6_spans) == set(
        range(3, 8)
    )  # sliding 5 prior clean chunks!

    bi = build_bidirectional_layout(tags, 47, 4, 4, 263)
    assert bi.sequence_length == 5 + 4 + 2 * 263 + 47 * 4
