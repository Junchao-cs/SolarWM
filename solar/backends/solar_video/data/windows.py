"""Choose reproducible, whole-segment training windows before online encoding."""

from __future__ import annotations

import random
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from solar.errors import DataContractError

from ..modeling.layout import SegmentSpec, estimate_bidirectional_tokens, estimate_causal_tokens

WINDOW_TENSORS = frozenset({"window_start_frames", "window_first_frames", "window_anchor_latents"})


def image_windows(
    tensors: Mapping[str, Any], start_frames: Sequence[int], target: Any
) -> dict[int, int]:
    """Map noninitial segment indices to cached RGB and independently encoded anchor rows."""
    import torch

    if WINDOW_TENSORS.isdisjoint(tensors):
        return {}
    if not WINDOW_TENSORS.issubset(tensors):
        raise DataContractError("I2VA windows require start frames, RGB frames and anchor latents")
    starts = tensors["window_start_frames"]
    rgb = tensors["window_first_frames"]
    anchors = tensors["window_anchor_latents"]
    if not all(torch.is_tensor(value) for value in (starts, rgb, anchors)):
        raise DataContractError("I2VA window cache fields must be tensors")
    if starts.ndim != 1 or starts.dtype != torch.int64:
        raise DataContractError("window_start_frames must be an int64 vector")
    if (
        rgb.ndim != 4
        or rgb.dtype != torch.uint8
        or rgb.shape[0] != len(starts)
        or 3 not in (rgb.shape[1], rgb.shape[-1])
        or min(rgb.shape[1:]) < 1
    ):
        raise DataContractError("window_first_frames must contain one uint8 RGB image per start")
    expected = (len(starts), target.shape[-4], 1, *target.shape[-2:])
    if anchors.shape != expected or not anchors.is_floating_point():
        raise DataContractError(
            f"window_anchor_latents must be floating point with shape {expected}"
        )
    lookup = {frame: i for i, frame in enumerate(starts.tolist())}
    if len(lookup) != len(starts) or any(f < 0 for f in lookup):
        raise DataContractError("window_start_frames must contain unique nonnegative frame indices")
    return {i: lookup[f] for i, f in enumerate(start_frames, 1) if f in lookup}


@dataclass(frozen=True)
class WindowRequest:
    """Epoch is the visit number of this source row, independent of the packing cursor."""

    seed: int
    source: str
    epoch: int
    budget: int
    stage: str
    forcing_mode: str
    patch_size: tuple[int, int, int]

    def tokens(self, spec: SegmentSpec, text: int, height: int, width: int) -> int:
        """Use the packer's accounting, reserving the last possible target for SCTF."""
        if self.stage == "stage0p5":
            return estimate_bidirectional_tokens(
                text,
                spec.video_ends[-1],
                height,
                width,
                spec.audio_ends[-1],
                patch_size=self.patch_size,
                has_anchor=spec.has_anchor,
            )
        return estimate_causal_tokens(
            text,
            len(spec.video_ends),
            height,
            width,
            forcing_mode=self.forcing_mode,
            segments=spec,
            patch_size=self.patch_size,
        )

    def choose(
        self,
        spec: SegmentSpec,
        height: int,
        width: int,
        *,
        starts: Sequence[int],
        prompt_length: Callable[[int, int], int],
    ) -> tuple[int, int]:
        """Find maximal intervals, visit a full cover first, then cross its boundaries.

        The callback returns the additional text cost of each segment at the given
        window start. Shared prompts and image conditioning are counted only once.
        """
        count = len(spec.video_ends)
        # Audio/video are additive across segments. Compute the media cost once
        # per segment, adding image conditioning only at the chosen start.
        media_sizes = [
            self.tokens(SegmentSpec((v,), (a,), has_anchor=False), 1, height, width) - 1
            for v, a in zip(spec.video_sizes, spec.audio_sizes, strict=True)
        ]
        anchor = (
            self.tokens(replace(spec, text_lengths=()), 1, height, width) - 1 - sum(media_sizes)
        )
        candidates: list[tuple[int, int]] = []
        for start in starts:
            end = start
            text = 0
            media = anchor
            for index in range(start, count):
                # Stop before even tokenizing a caption if media alone cannot fit.
                media += media_sizes[index]
                if media + max(1, text) > self.budget:
                    break
                text += prompt_length(start, index)
                if media + text > self.budget:
                    break
                end += 1
            if start == 0 and end == count:
                return 0, count
            if end == start:
                raise DataContractError(
                    f"segment {start} exceeds the packed sequence budget of {self.budget} "
                    "tokens even as a standalone window"
                )
            # Ignore intervals fully contained in an earlier candidate.
            if not candidates or end > candidates[-1][1]:
                candidates.append((start, end))

        if len(starts) < count:
            warnings.warn(
                "Oversize I2VA samples can only rotate over cached window starts. "
                "With only first_frame and anchor_latents, I2VA keeps the prefix. "
                "Provide window_start_frames, window_first_frames and window_anchor_latents "
                "for all segment boundaries to enable full rotation.",
                UserWarning,
                stacklevel=2,
            )

        # The longest reachable next interval minimizes the number of visits
        # needed for full coverage. Sparse anchor caches can leave gaps.
        cover, overlaps = [], []
        i = 0
        covered = 0
        while i < len(candidates):
            first = i
            while i + 1 < len(candidates) and candidates[i + 1][0] <= covered:
                i += 1
            overlaps.extend(candidates[first:i])
            cover.append(candidates[i])
            covered = candidates[i][1]
            i += 1
        rng = random.Random(f"{self.seed}:{self.source}")
        rng.shuffle(cover)
        rng.shuffle(overlaps)
        return (cover + overlaps)[self.epoch % len(candidates)]
