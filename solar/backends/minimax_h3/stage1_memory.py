"""Joint AV Stage1 with the original per-chunk top-five visual Memory."""

from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np

from .joint_layout import CLEAN, CONDITION, NOISY, build_joint_layout
from .layout import patchify_video
from .segmented_attention import H3SegmentPlan
from .stage1_audio import H3JointStage1Core, JointInputs

MEMORY = 4


def with_memory(layout, *, chunks, rows_per_frame, max_prior_clean_chunks=5):
    """Append only available banks; shared/audio rows never directly read Memory."""
    count = min(chunks, 9) * 5
    start = len(layout.tags)
    bank = np.arange(start, start + count * rows_per_frame)
    anchor = layout.video_indices[:rows_per_frame]
    positions = np.tile(layout.positions[anchor], (count, 1))
    positions[:, 0] = -1
    owners = np.repeat(np.arange(min(chunks, 9)), 5 * rows_per_frame)
    roles = np.r_[layout.roles, np.full(len(bank), MEMORY)]
    ids = np.r_[layout.chunks, owners]
    is_video = np.zeros(len(roles), dtype=bool)
    is_video[np.r_[layout.video_indices, bank]] = True
    # Split clean AV segments into modality runs: Memory reads past video only.
    bounds = np.r_[
        0,
        np.flatnonzero((np.diff(roles) != 0) | (np.diff(ids) != 0) | (np.diff(is_video) != 0)) + 1,
        len(roles),
    ]
    runs = list(pairwise(bounds.tolist()))
    segments = []
    for a, b in runs:
        role, chunk = roles[a], ids[a]
        spans = []
        for c, d in runs:
            key, owner = roles[c], ids[c]
            allowed = (
                key == CONDITION
                or (role == CLEAN and key == CLEAN and owner <= chunk)
                or (role == NOISY and key == CLEAN and 1 <= chunk - owner <= max_prior_clean_chunks)
                or (role == NOISY and key == NOISY and owner == chunk)
                or (role in (CLEAN, NOISY) and is_video[a] and key == MEMORY and owner == chunk)
                or (role == MEMORY and key == MEMORY and owner == chunk)
                or (role == MEMORY and key == CLEAN and is_video[c] and 1 <= chunk - owner < 6)
            )
            if allowed:
                if spans and spans[-1][1] == c:
                    spans[-1] = (spans[-1][0], d)
                else:
                    spans.append((c, d))
        segments.append((a, b, tuple(spans), (), None))
    # Camera table is [anchor, all 45 bank cameras, query cameras].
    video = np.r_[anchor, bank, layout.video_indices[rows_per_frame:]]
    camera_frames = np.r_[
        np.zeros(rows_per_frame, dtype=np.int64),
        np.repeat(np.arange(count) + 1, rows_per_frame),
        layout.camera_frames[rows_per_frame:] + 45,
    ]
    return replace(
        layout,
        positions=np.concatenate((layout.positions, positions)),
        tags=np.r_[layout.tags, np.tile(layout.tags[anchor], count)],
        video_indices=video,
        roles=roles,
        chunks=ids,
        camera_indices=video,
        camera_frames=camera_frames,
        condition_video_rows=(count + 1) * rows_per_frame,
        plan=H3SegmentPlan(tuple(segments), len(roles)),
    )


@dataclass(frozen=True)
class MemoryInputs(JointInputs):
    bank: object = None


class H3MemoryStage1Core(H3JointStage1Core):
    def _inputs(self, batch, generator):
        import torch

        inputs = super()._inputs(batch, generator)
        memory = getattr(batch, "memory", None)
        if memory is None:
            return inputs
        bank = memory.latents[None].to(self.device, torch.float32)
        views = memory.views[None].to(self.device, torch.float32)
        intrinsics = memory.intrinsics[None].to(self.device, torch.float32)
        self._broadcast(bank, views, intrinsics)
        return MemoryInputs(
            **{
                **inputs.__dict__,
                "views": torch.cat((views, views[:, -1:].expand(-1, 3, -1, -1)), 1),
                "intrinsics": torch.cat((intrinsics, intrinsics[:, -1:].expand(-1, 3, -1, -1)), 1),
            },
            bank=bank,
        )

    def layout(self, inputs, chunks, current_only):
        if not isinstance(inputs, MemoryInputs):
            return super().layout(inputs, chunks, current_only)
        key = ("memory", tuple(inputs.tags.cpu().tolist()), chunks, current_only)
        if key not in self._layouts:
            base = build_joint_layout(
                key[1],
                chunks=chunks,
                current_only=current_only,
                height=self.latent_height,
                width=self.latent_width,
                max_prior_clean_chunks=self.max_prior_clean_chunks,
            )
            self._layouts[key] = with_memory(
                base,
                chunks=chunks,
                rows_per_frame=self.latent_height * self.latent_width // 4,
                max_prior_clean_chunks=self.max_prior_clean_chunks,
            ).to(self.device)
            while len(self._layouts) > 16:
                self._layouts.popitem(last=False)
        return self._layouts[key]

    def _forward(self, inputs, **kwargs):
        import torch

        if isinstance(inputs, MemoryInputs):
            count = min(kwargs["chunks"], 9) * 5
            inputs = replace(
                inputs,
                anchor=torch.cat((inputs.anchor, patchify_video(inputs.bank[:, :, :count])), 1),
            )
        return super()._forward(inputs, **kwargs)
