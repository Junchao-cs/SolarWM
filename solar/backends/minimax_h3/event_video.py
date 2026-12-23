"""Event visibility over the released video-only Stage1 W6 layout."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise

import numpy as np

from .layout import CLEAN_VIDEO_ROLE, NOISY_VIDEO_ROLE
from .mask import stage1_window_allows
from .segmented_attention import H3SegmentPlan


def event_video_layout(layout, *, length, onset, first_chunk=0):
    """Append semantic rows while preserving every original position and attention edge."""
    import torch

    if length < 0 or (length and (type(onset) is not int or not 0 <= onset < 10)):
        raise ValueError("Event needs nonempty tokens and an onset chunk in [0,10)")
    roles = layout.row_roles.cpu().numpy()
    chunks = layout.target_video_chunk_ids.cpu().numpy()
    boundaries = np.r_[
        0, np.flatnonzero((np.diff(roles) != 0) | (np.diff(chunks) != 0)) + 1, len(roles)
    ]
    runs = list(pairwise(boundaries.tolist()))
    start, stop = layout.sequence_length, layout.sequence_length + length
    segments = []
    for a, b in runs:
        spans = []
        for c, d in runs:
            if stage1_window_allows(roles[a], chunks[a], roles[c], chunks[c], window_chunks=6):
                if spans and spans[-1][1] == c:
                    spans[-1] = (spans[-1][0], d)
                else:
                    spans.append((c, d))
        if (
            length
            and roles[a] in (CLEAN_VIDEO_ROLE, NOISY_VIDEO_ROLE)
            and chunks[a] + first_chunk >= onset
        ):
            spans.append((start, stop))
        segments.append((a, b, tuple(spans), (), None))
    device = layout.position_ids.device
    indices = torch.arange(start, stop, device=device)
    if length:
        text = layout.text_indices.cpu().numpy()
        boundaries = np.r_[0, np.flatnonzero(np.diff(text) != 1) + 1, len(text)]
        spans = tuple((int(text[a]), int(text[b - 1]) + 1) for a, b in pairwise(boundaries))
        segments.append((start, stop, (*spans, (start, stop)), (), None))
        positions = layout.position_ids.new_zeros((length, 3))
        positions[:, 0] = torch.arange(len(text), len(text) + length, device=device)
        layout = replace(
            layout,
            position_ids=torch.cat((layout.position_ids, positions)),
            token_tags=torch.cat((layout.token_tags, layout.token_tags.new_ones(length))),
            row_roles=torch.cat((layout.row_roles, layout.row_roles.new_full((length,), 4))),
            target_video_chunk_ids=torch.cat(
                (
                    layout.target_video_chunk_ids,
                    layout.target_video_chunk_ids.new_full((length,), -1),
                )
            ),
        )
    return layout, H3SegmentPlan(tuple(segments), stop), indices


def event_rollout_camera(batch):
    """Keep the indexed 47 cameras and repeat the final camera for the three tail latents."""
    import torch

    views, intrinsics = batch.camera_viewmats, batch.camera_K
    if views.shape[0] == 47 * 1008:
        views, intrinsics = views[::1008], intrinsics[::1008]
    if views.shape != (47, 4, 4) or intrinsics.shape != (47, 3, 3):
        raise ValueError("Video Event requires 47 indexed latent cameras")
    return replace(
        batch,
        rollout_camera_viewmats=torch.cat((views, views[-1:].expand(3, -1, -1))),
        rollout_camera_K=torch.cat((intrinsics, intrinsics[-1:].expand(3, -1, -1))),
    )
