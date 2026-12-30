"""Camera-free packed token layouts for Stage 0.5 bidirectional and Stage 1/1.5 causal AV."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from itertools import pairwise
from typing import Any

import numpy as np

from .geometry import audio_edge, frame_position_grid, temporal_position_grid
from .segmented_attention import PackedDocumentPlan, SegmentPlan, SegmentRouting

VIDEO_TAG = 0
TEXT_TAG = 1
AUDIO_TAG = 2

CONDITION_ROLE = 0
CLEAN_ROLE = 1
NOISY_ROLE = 2


@dataclass(frozen=True)
class SegmentSpec:
    """Exclusive ends in video latents and per-channel audio steps for one document.

    A shared prompt has no text lengths. Otherwise each segment supplies a separate
    prompt, in temporal order. Text lengths count both text and visual prompt tokens.
    Offsets are measured on the original latent grids. Ends are window-relative.
    """

    video_ends: tuple[int, ...]
    audio_ends: tuple[int, ...]
    text_lengths: tuple[int, ...] = ()
    has_anchor: bool = True
    video_offset: int = 0
    audio_offset: int = 0

    def __post_init__(self) -> None:
        count = len(self.video_ends)
        if not count or len(self.audio_ends) != count:
            raise ValueError("video_ends and audio_ends must have the same nonzero length")
        if self.text_lengths and len(self.text_lengths) != count:
            raise ValueError("text_lengths must contain one length per segment")
        if not isinstance(self.has_anchor, bool):
            raise ValueError("has_anchor must be a boolean")
        for offset in (self.video_offset, self.audio_offset):
            if type(offset) is not int or offset < 0:
                raise ValueError("segment offsets must be nonnegative integers")
        for name in ("video_ends", "audio_ends", "text_lengths"):
            values = getattr(self, name)
            if any(
                not isinstance(x, (int, np.integer)) or isinstance(x, bool) or x < 1 for x in values
            ):
                raise ValueError(f"{name} must contain positive integers")
            if name != "text_lengths" and any(a >= b for a, b in pairwise(values)):
                raise ValueError(f"{name} must be strictly increasing")
            object.__setattr__(self, name, tuple(int(x) for x in values))

    def prefix(self, count: int) -> SegmentSpec:
        """Keep all segments through the selected target, dropping subsequent prompts."""
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or not 1 <= count <= len(self.video_ends)
        ):
            raise ValueError("prefix count must lie within the segment range")
        if count == len(self.video_ends):
            return self
        return self.window(0, count)

    def window(self, start: int, end: int) -> SegmentSpec:
        """Rebase an interval to zero while retaining its offsets into the source tensors."""
        if not 0 <= start < end <= len(self.video_ends):
            raise ValueError("invalid segment window")
        v = self.video_ends[start - 1] if start else 0
        a = self.audio_ends[start - 1] if start else 0
        return SegmentSpec(
            tuple(x - v for x in self.video_ends[start:end]),
            tuple(x - a for x in self.audio_ends[start:end]),
            self.text_lengths[start:end],
            self.has_anchor,
            self.video_offset + v,
            self.audio_offset + a,
        )

    @property
    def video_sizes(self) -> tuple[int, ...]:
        return tuple(b - a for a, b in pairwise((0, *self.video_ends)))

    @property
    def audio_sizes(self) -> tuple[int, ...]:
        return tuple(b - a for a, b in pairwise((0, *self.audio_ends)))


def patchify_video(latents: Any, patch_size: tuple[int, int, int] = (1, 2, 2)) -> Any:
    """Pack ``[B, C, T, H, W]`` video latents into ``[B, N, C * pt * ph * pw]`` token rows."""

    is_torch = type(latents).__module__.startswith("torch")
    values = latents if is_torch else np.asarray(latents)
    if values.ndim != 5:
        raise ValueError(f"video latents must be [B, C, T, H, W], got {values.shape}")
    pt, ph, pw = patch_size
    bsz, channels, frames, height, width = values.shape
    if frames % pt != 0 or height % ph != 0 or width % pw != 0:
        raise ValueError(f"latent shape {values.shape} is not divisible by patch_size={patch_size}")
    reshaped = values.reshape(bsz, channels, frames // pt, pt, height // ph, ph, width // pw, pw)
    if is_torch:
        return (
            reshaped.permute(0, 2, 4, 6, 1, 3, 5, 7)
            .reshape(bsz, -1, channels * pt * ph * pw)
            .contiguous()
        )
    return np.ascontiguousarray(
        reshaped.transpose(0, 2, 4, 6, 1, 3, 5, 7).reshape(bsz, -1, channels * pt * ph * pw)
    )


def unpatchify_video(
    rows: Any,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    *,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    channels: int | None = None,
) -> Any:
    """Invert :func:`patchify_video` back into ``[B, C, T, H, W]`` video latents."""

    is_torch = type(rows).__module__.startswith("torch")
    values = rows if is_torch else np.asarray(rows)
    if values.ndim != 3:
        raise ValueError(f"rows must be [B, N, D], got {values.shape}")
    pt, ph, pw = patch_size
    if num_latent_frames % pt != 0 or latent_height % ph != 0 or latent_width % pw != 0:
        raise ValueError("target grid is not divisible by patch_size")
    patch_vol = pt * ph * pw
    if channels is None:
        if values.shape[-1] % patch_vol != 0:
            raise ValueError("row width is not divisible by patch volume")
        channels = int(values.shape[-1]) // patch_vol
    expected_rows = (num_latent_frames // pt) * (latent_height // ph) * (latent_width // pw)
    if tuple(values.shape[1:]) != (expected_rows, channels * patch_vol):
        raise ValueError(
            f"rows shape {tuple(values.shape)} != expected "
            f"(_, {expected_rows}, {channels * patch_vol})"
        )
    bsz = values.shape[0]
    grid = values.reshape(
        bsz,
        num_latent_frames // pt,
        latent_height // ph,
        latent_width // pw,
        channels,
        pt,
        ph,
        pw,
    )
    if is_torch:
        return (
            grid.permute(0, 4, 1, 5, 2, 6, 3, 7)
            .reshape(bsz, channels, num_latent_frames, latent_height, latent_width)
            .contiguous()
        )
    return np.ascontiguousarray(
        grid.transpose(0, 4, 1, 5, 2, 6, 3, 7).reshape(
            bsz, channels, num_latent_frames, latent_height, latent_width
        )
    )


@dataclass(frozen=True)
class BidirectionalLayout:
    """Packed Stage 0.5 document: ``[text | anchor | audio | target_video]``."""

    position_ids: Any
    token_tags: Any
    video_indices: Any
    audio_indices: Any
    text_indices: Any
    condition_video_indices: Any
    noisy_video_indices: Any
    num_condition_video_rows: int
    num_noisy_video_rows: int
    rows_per_video_frame: int
    latent_height: int
    latent_width: int
    patch_size: tuple[int, int, int]
    text_segment_lengths: tuple[int, ...] = ()

    @property
    def sequence_length(self) -> int:
        return len(self.token_tags)

    @property
    def target_video_output_slice(self) -> slice:
        return slice(
            self.num_condition_video_rows,
            self.num_condition_video_rows + self.num_noisy_video_rows,
        )

    @property
    def noisy_video_output_slice(self) -> slice:
        return self.target_video_output_slice

    def to(self, device: Any) -> BidirectionalLayout:
        import torch

        updates: dict[str, Any] = {}
        for item in fields(self):
            val = getattr(self, item.name)
            if isinstance(val, np.ndarray):
                updates[item.name] = torch.from_numpy(val).to(device)
            elif isinstance(val, torch.Tensor):
                updates[item.name] = val.to(device)
        return replace(self, **updates)

    def transformer_kwargs(self) -> dict[str, Any]:
        return {
            "position_ids": self.position_ids,
            "token_tags": self.token_tags,
            "video_indices": self.video_indices,
            "audio_indices": self.audio_indices,
            "text_indices": self.text_indices,
            **(
                {"text_segment_lengths": self.text_segment_lengths}
                if self.text_segment_lengths
                else {}
            ),
        }


def build_bidirectional_layout(
    text_token_tags: Any,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int = 0,
    *,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    audio_channels: int = 2,
    has_anchor: bool = True,
    segments: SegmentSpec | None = None,
) -> BidirectionalLayout:
    """Construct the native MM-RoPE bidirectional layout without any camera metadata."""

    tags = np.asarray(text_token_tags, dtype=np.int64)
    if tags.ndim != 1:
        raise ValueError(f"text_token_tags must be 1D, got {tags.shape}")
    pt, ph, pw = patch_size
    if pt != 1 or latent_height % ph != 0 or latent_width % pw != 0:
        raise ValueError(
            f"invalid latent grid {(latent_height, latent_width)} for patch {patch_size}"
        )
    if num_latent_frames <= 0 or num_audio_latents < 0:
        raise ValueError("invalid frame or audio step count")
    if num_audio_latents > 0 and audio_channels != 2:
        raise ValueError("MiniMax-H3 audio packing requires 2 stereo channels")

    rows_per_frame = (latent_height // ph) * (latent_width // pw)
    num_text = int(tags.size)
    text_lengths = segments.text_lengths if segments is not None else ()
    if segments is not None:
        if (num_latent_frames, num_audio_latents) != (
            segments.video_ends[-1],
            segments.audio_ends[-1],
        ):
            raise ValueError("segment boundaries must cover the full audio and video")
        if text_lengths and sum(text_lengths) != num_text:
            raise ValueError("text_lengths must match the number of prompt tokens")
        has_anchor = segments.has_anchor
    num_cond_video = rows_per_frame if has_anchor else 0
    num_audio = num_audio_latents * audio_channels
    num_target_video = num_latent_frames * rows_per_frame

    cond_start = num_text
    audio_start = cond_start + num_cond_video
    target_start = audio_start + num_audio
    seq_len = target_start + num_target_video

    position_ids = np.zeros((seq_len, 3), dtype=np.float64)
    frame_grid, width_grid = frame_position_grid(latent_height, latent_width, ph, pw)

    # Later prompts end immediately before their own audio. Appending a prompt
    # must not shift any previous media or text positions.
    origin = float(text_lengths[0] if text_lengths else num_text)
    if segments is not None and text_lengths:
        offset = 0
        for length, start in zip(text_lengths, (0, *segments.audio_ends[:-1]), strict=True):
            position_ids[offset : offset + length, 0] = origin + start + np.arange(-length, 0)
            offset += length
    else:
        position_ids[:num_text, 0] = np.arange(num_text, dtype=np.float64)
    # Noninitial windows can start mid-cycle in the native 1,4,4,4,4
    # video grid. Preserve their original phase relative to the 40 Hz audio.
    if segments is not None and segments.video_offset:
        offset = segments.video_offset
        temporal = temporal_position_grid(num_latent_frames + offset)[offset:]
        temporal += origin - segments.audio_offset
    else:
        temporal = temporal_position_grid(num_latent_frames, origin)

    if has_anchor:
        anchor_slice = slice(cond_start, cond_start + rows_per_frame)
        position_ids[anchor_slice, 0] = origin
        position_ids[anchor_slice, 1:] = frame_grid

    if num_audio > 0:
        audio_slice = slice(audio_start, target_start)
        audio_time = origin + np.arange(num_audio_latents, dtype=np.float64)
        position_ids[audio_slice, 0] = np.tile(audio_time, audio_channels)
        position_ids[audio_slice, 2] = np.concatenate(
            (
                np.full(num_audio_latents, width_grid[0], dtype=np.float64),
                np.full(num_audio_latents, width_grid[-1], dtype=np.float64),
            )
        )

    target_pos = np.empty((num_latent_frames, rows_per_frame, 3), dtype=np.float64)
    target_pos[:, :, 0] = temporal[:, None]
    target_pos[:, :, 1:] = frame_grid[None]
    position_ids[target_start:] = target_pos.reshape(-1, 3)

    text_indices = np.arange(0, num_text, dtype=np.int64)
    cond_video_indices = np.arange(cond_start, audio_start, dtype=np.int64)
    audio_indices = np.arange(audio_start, target_start, dtype=np.int64)
    noisy_video_indices = np.arange(target_start, seq_len, dtype=np.int64)
    video_indices = np.concatenate((cond_video_indices, noisy_video_indices))

    token_tags = np.empty(seq_len, dtype=np.int64)
    token_tags[text_indices] = tags
    token_tags[video_indices] = VIDEO_TAG
    token_tags[audio_indices] = AUDIO_TAG

    return BidirectionalLayout(
        position_ids=position_ids,
        token_tags=token_tags,
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
        condition_video_indices=cond_video_indices,
        noisy_video_indices=noisy_video_indices,
        num_condition_video_rows=num_cond_video,
        num_noisy_video_rows=num_target_video,
        rows_per_video_frame=rows_per_frame,
        latent_height=latent_height,
        latent_width=latent_width,
        patch_size=patch_size,
        text_segment_lengths=text_lengths,
    )


def build_row_timesteps(
    layout: BidirectionalLayout,
    video_timestep: Any,
    audio_timestep: Any,
    *,
    condition_video_timestep: float = 0.999,
    device: Any = None,
) -> tuple[Any, Any]:
    """Return sorted unique AdaLN timesteps and per-row inverse indices."""

    def _to_np(x: Any) -> np.ndarray:
        if type(x).__module__.startswith("torch"):
            return x.detach().cpu().float().numpy()
        return np.asarray(x, dtype=np.float32)

    v_val = float(_to_np(video_timestep).reshape(()))
    a_val = float(_to_np(audio_timestep).reshape(()))

    def _idx_np(x: Any) -> np.ndarray:
        if type(x).__module__.startswith("torch"):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    row_times = np.zeros(layout.sequence_length, dtype=np.float32)
    row_times[_idx_np(layout.text_indices)] = v_val
    row_times[_idx_np(layout.condition_video_indices)] = float(condition_video_timestep)
    row_times[_idx_np(layout.audio_indices)] = a_val
    row_times[_idx_np(layout.noisy_video_indices)] = v_val
    unique_times, inverse = np.unique(row_times, return_inverse=True)

    if device is not None:
        import torch

        return (
            torch.from_numpy(unique_times).to(device=device, dtype=torch.float32),
            torch.from_numpy(inverse).to(device=device, dtype=torch.long),
        )
    return unique_times, inverse


def estimate_bidirectional_tokens(
    num_text_tokens: int,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int = 0,
    *,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    audio_channels: int = 2,
    has_anchor: bool = True,
) -> int:
    """Return the exact Stage 0.5 token length of one joint audio-video sample."""

    pt, ph, pw = patch_size
    if pt != 1 or latent_height % ph != 0 or latent_width % pw != 0:
        raise ValueError(
            f"invalid latent grid {(latent_height, latent_width)} for patch {patch_size}"
        )
    if num_text_tokens < 1 or num_latent_frames < 1 or num_audio_latents < 0:
        raise ValueError("invalid token, frame, or audio step count")
    if num_audio_latents > 0 and audio_channels != 2:
        raise ValueError("MiniMax-H3 audio packing requires 2 stereo channels")
    rows_per_frame = (latent_height // ph) * (latent_width // pw)
    cond_rows = rows_per_frame if has_anchor else 0
    return (
        int(num_text_tokens)
        + cond_rows
        + int(num_audio_latents) * int(audio_channels)
        + int(num_latent_frames) * rows_per_frame
    )


@dataclass(frozen=True)
class PackedBidirectionalLayout:
    """Multi-sample packed Stage 0.5 layout: ``[doc_0 | doc_1 | ... | doc_{K-1} | pad]``."""

    position_ids: Any
    token_tags: Any
    video_indices: Any
    audio_indices: Any
    text_indices: Any
    sample_text_indices: tuple[np.ndarray, ...]
    sample_condition_video_indices: tuple[np.ndarray, ...]
    sample_audio_indices: tuple[np.ndarray, ...]
    sample_noisy_video_indices: tuple[np.ndarray, ...]
    target_video_output_slices: tuple[slice, ...]
    audio_output_slices: tuple[slice, ...]
    text_segment_lengths: tuple[int, ...]
    doc_spans: tuple[tuple[int, int], ...]
    attention_plan: PackedDocumentPlan
    active_tokens: int
    padded_tokens: int
    rows_per_video_frame: int
    latent_height: int
    latent_width: int
    patch_size: tuple[int, int, int]

    @property
    def sequence_length(self) -> int:
        return self.padded_tokens

    @property
    def num_samples(self) -> int:
        return len(self.doc_spans)

    def to(self, device: Any) -> PackedBidirectionalLayout:
        import torch

        updates: dict[str, Any] = {}
        for name in (
            "position_ids",
            "token_tags",
            "video_indices",
            "audio_indices",
            "text_indices",
        ):
            val = getattr(self, name)
            if isinstance(val, np.ndarray):
                updates[name] = torch.from_numpy(val).to(device)
            elif torch.is_tensor(val):
                updates[name] = val.to(device)
        updates["attention_plan"] = self.attention_plan.to(device)
        return replace(self, **updates)

    def transformer_kwargs(self) -> dict[str, Any]:
        return {
            "position_ids": self.position_ids,
            "token_tags": self.token_tags,
            "video_indices": self.video_indices,
            "audio_indices": self.audio_indices,
            "text_indices": self.text_indices,
            "attention_mask": self.attention_plan,
            "text_segment_lengths": self.text_segment_lengths,
        }


def build_packed_bidirectional_layout(
    samples: Sequence[
        tuple[Any, int, int]
        | tuple[Any, int, int, bool]
        | tuple[Any, int, int, bool, SegmentSpec | None]
    ],
    latent_height: int,
    latent_width: int,
    *,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    audio_channels: int = 2,
    has_anchor: bool = True,
    pad_to_length: int | None = None,
) -> PackedBidirectionalLayout:
    """Pack multiple variable-length Stage 0.5 samples with isolated 3D MM-RoPE and attention.

    Each item in ``samples`` is ``(text_token_tags, num_latent_frames, num_audio_latents)``
    optionally followed by ``sample_has_anchor`` and a ``SegmentSpec``.
    """

    if not samples:
        raise ValueError("build_packed_bidirectional_layout requires at least one sample")

    sub_layouts: list[BidirectionalLayout] = []
    for item in samples:
        segments = None
        if len(item) == 5:
            tags, num_latents, num_audio, sample_has_anchor, segments = item
        elif len(item) == 4:
            tags, num_latents, num_audio, sample_has_anchor = item
        elif len(item) == 3:
            tags, num_latents, num_audio = item
            sample_has_anchor = has_anchor
        else:
            raise ValueError(
                f"packed bidirectional sample spec must have 3 to 5 entries, got {len(item)}"
            )
        sub_layouts.append(
            build_bidirectional_layout(
                tags,
                int(num_latents),
                latent_height,
                latent_width,
                int(num_audio),
                patch_size=patch_size,
                audio_channels=audio_channels,
                has_anchor=bool(sample_has_anchor),
                segments=segments,
            )
        )

    doc_spans: list[tuple[int, int]] = []
    text_parts: list[np.ndarray] = []
    cond_parts: list[np.ndarray] = []
    audio_parts: list[np.ndarray] = []
    noisy_parts: list[np.ndarray] = []
    video_parts: list[np.ndarray] = []
    target_v_slices: list[slice] = []
    audio_out_slices: list[slice] = []
    text_seg_lens: list[int] = []

    seq_offset = 0
    video_out_offset = 0
    audio_out_offset = 0
    max_doc_len = 0

    for sub in sub_layouts:
        doc_len = sub.sequence_length
        max_doc_len = max(max_doc_len, doc_len)
        doc_spans.append((seq_offset, seq_offset + doc_len))

        t_idx = seq_offset + np.asarray(sub.text_indices, dtype=np.int64)
        c_idx = seq_offset + np.asarray(sub.condition_video_indices, dtype=np.int64)
        a_idx = seq_offset + np.asarray(sub.audio_indices, dtype=np.int64)
        n_idx = seq_offset + np.asarray(sub.noisy_video_indices, dtype=np.int64)
        v_idx = seq_offset + np.asarray(sub.video_indices, dtype=np.int64)

        text_parts.append(t_idx)
        cond_parts.append(c_idx)
        audio_parts.append(a_idx)
        noisy_parts.append(n_idx)
        video_parts.append(v_idx)
        text_seg_lens.extend(sub.text_segment_lengths or (int(t_idx.size),))

        v_start = video_out_offset + sub.num_condition_video_rows
        target_v_slices.append(slice(v_start, v_start + sub.num_noisy_video_rows))
        video_out_offset += int(v_idx.size)

        a_len = int(a_idx.size)
        audio_out_slices.append(slice(audio_out_offset, audio_out_offset + a_len))
        audio_out_offset += a_len
        seq_offset += doc_len

    active_tokens = seq_offset
    if pad_to_length is None:
        padded_tokens = active_tokens
    else:
        padded_tokens = int(pad_to_length)
        if padded_tokens < active_tokens:
            raise ValueError(
                f"pad_to_length={padded_tokens} is smaller than active_tokens={active_tokens}"
            )

    position_ids = np.zeros((padded_tokens, 3), dtype=np.float64)
    token_tags = np.full(padded_tokens, VIDEO_TAG, dtype=np.int64)
    for (start, stop), sub in zip(doc_spans, sub_layouts, strict=True):
        position_ids[start:stop] = sub.position_ids
        token_tags[start:stop] = sub.token_tags

    cu_seqlens = np.asarray([0, *(stop for _start, stop in doc_spans)], dtype=np.int32)
    plan = PackedDocumentPlan(
        doc_spans=tuple(doc_spans),
        active_tokens=active_tokens,
        sequence_length=padded_tokens,
        max_seqlen=max_doc_len,
        cu_seqlens=cu_seqlens,
    )

    return PackedBidirectionalLayout(
        position_ids=position_ids,
        token_tags=token_tags,
        video_indices=np.concatenate(video_parts),
        audio_indices=(
            np.concatenate(audio_parts)
            if any(p.size > 0 for p in audio_parts)
            else np.empty((0,), dtype=np.int64)
        ),
        text_indices=np.concatenate(text_parts),
        sample_text_indices=tuple(text_parts),
        sample_condition_video_indices=tuple(cond_parts),
        sample_audio_indices=tuple(audio_parts),
        sample_noisy_video_indices=tuple(noisy_parts),
        target_video_output_slices=tuple(target_v_slices),
        audio_output_slices=tuple(audio_out_slices),
        text_segment_lengths=tuple(text_seg_lens),
        doc_spans=tuple(doc_spans),
        attention_plan=plan,
        active_tokens=active_tokens,
        padded_tokens=padded_tokens,
        rows_per_video_frame=sub_layouts[0].rows_per_video_frame,
        latent_height=latent_height,
        latent_width=latent_width,
        patch_size=patch_size,
    )


def build_packed_row_timesteps(
    layout: PackedBidirectionalLayout,
    video_timesteps: Sequence[Any],
    audio_timesteps: Sequence[Any],
    *,
    condition_video_timestep: float = 0.999,
    device: Any = None,
) -> tuple[Any, Any]:
    """Return sorted unique AdaLN timesteps and per-row inverse indices for a packed batch."""

    if len(video_timesteps) != layout.num_samples or len(audio_timesteps) != layout.num_samples:
        raise ValueError(
            f"expected {layout.num_samples} per-sample timesteps, got "
            f"video={len(video_timesteps)}, audio={len(audio_timesteps)}"
        )

    def _scalar(x: Any) -> float:
        if type(x).__module__.startswith("torch"):
            return float(x.detach().cpu().float().reshape(()).item())
        return float(np.asarray(x, dtype=np.float32).reshape(()))

    cond_val = float(condition_video_timestep)
    # Initialize all rows (including trailing padding) to cond_val so padding introduces
    # zero extraneous entries into unique_times.
    row_times = np.full(layout.sequence_length, cond_val, dtype=np.float32)
    for idx in range(layout.num_samples):
        v_val = _scalar(video_timesteps[idx])
        a_val = _scalar(audio_timesteps[idx])
        row_times[layout.sample_text_indices[idx]] = v_val
        row_times[layout.sample_condition_video_indices[idx]] = cond_val
        if layout.sample_audio_indices[idx].size > 0:
            row_times[layout.sample_audio_indices[idx]] = a_val
        row_times[layout.sample_noisy_video_indices[idx]] = v_val

    unique_times, inverse = np.unique(row_times, return_inverse=True)
    if device is not None:
        import torch

        return (
            torch.from_numpy(unique_times).to(device=device, dtype=torch.float32),
            torch.from_numpy(inverse).to(device=device, dtype=torch.long),
        )
    return unique_times, inverse


def build_causal_attention_plan(
    roles: np.ndarray,
    chunks: np.ndarray,
    *,
    max_prior_clean_chunks: int = 8,
    history_routing_top_k: int | None = None,
) -> SegmentPlan:
    """Build blockwise causal visibility plan across CONDITION, CLEAN, and NOISY AV chunks.

    - CONDITION tokens read only shared or non-future conditions. Text never reads
      media, so a noisy query cannot recover its clean target through a prompt.
    - CLEAN chunk ``c`` attends to visible conditions and CLEAN chunks ``0..c``.
    - NOISY chunk ``c`` attends to CONDITION, strictly earlier CLEAN chunks within
      ``max_prior_clean_chunks`` (e.g. 8 for W9 full-window or 5 for W6 sliding window),
      and its own NOISY chunk ``c``.
    """

    if isinstance(max_prior_clean_chunks, bool) or max_prior_clean_chunks < 1:
        raise ValueError("max_prior_clean_chunks must be a positive integer")

    boundaries = np.r_[
        0, np.flatnonzero((np.diff(roles) != 0) | (np.diff(chunks) != 0)) + 1, len(roles)
    ]
    runs = list(pairwise(boundaries.tolist()))
    segments = []
    routed: list[tuple[int, SegmentRouting]] = []
    window_upper = max_prior_clean_chunks + 1

    for seg_idx, (start, stop) in enumerate(runs):
        role, chunk = int(roles[start]), int(chunks[start])
        use_routing = (
            history_routing_top_k is not None
            and role == NOISY_ROLE
            and chunk > history_routing_top_k
        )
        spans: list[tuple[int, int]] = []
        cand_spans: list[tuple[int, int]] = []
        for a, b in runs:
            k_role, k_chunk = int(roles[a]), int(chunks[a])
            if k_role == CONDITION_ROLE and k_chunk > chunk:
                continue
            if use_routing and k_role == CLEAN_ROLE and 0 <= k_chunk < chunk:
                cand_spans.append((a, b))
                continue
            if history_routing_top_k is not None and role == NOISY_ROLE:
                allowed = (
                    k_role == CONDITION_ROLE
                    or (not use_routing and k_role == CLEAN_ROLE and 0 <= k_chunk < chunk)
                    or (k_role == NOISY_ROLE and k_chunk == chunk)
                )
            else:
                allowed = (
                    k_role == CONDITION_ROLE
                    or (role == CLEAN_ROLE and k_role == CLEAN_ROLE and k_chunk <= chunk)
                    or (
                        role == NOISY_ROLE
                        and k_role == CLEAN_ROLE
                        and 1 <= chunk - k_chunk < window_upper
                    )
                    or (role == NOISY_ROLE and k_role == NOISY_ROLE and k_chunk == chunk)
                )
            if allowed:
                if spans and spans[-1][1] == a:
                    spans[-1] = (spans[-1][0], b)
                else:
                    spans.append((a, b))
        segments.append((start, stop, tuple(spans), (), None))
        if use_routing:
            routed.append(
                (
                    seg_idx,
                    SegmentRouting(
                        top_k=int(history_routing_top_k),
                        candidate_spans=tuple(cand_spans),
                    ),
                )
            )
    return SegmentPlan(tuple(segments), len(roles), routed_history=tuple(routed))


def build_block_lower_triangular_plan(
    roles: np.ndarray,
    chunks: np.ndarray,
    *,
    max_prior_chunks: int = 8,
    history_routing_top_k: int | None = None,
) -> SegmentPlan:
    """Build single-stream block lower-triangular visibility across CONDITION and AV chunks.

    Used by Stage 1 / 1.5 ``single_chunk_tf`` and ``upgraded_df``:
    - CONDITION tokens read only shared or non-future conditions.
    - Chunk ``c`` (whether clean prefix or noisy suffix) attends bidirectionally within
      chunk ``c`` and causally to CONDITION plus up to ``max_prior_chunks`` earlier chunks
      ``max(0, c - max_prior_chunks) .. c`` (or top-k routed prior chunks when enabled).
    """

    if isinstance(max_prior_chunks, bool) or max_prior_chunks < 1:
        raise ValueError("max_prior_chunks must be a positive integer")

    boundaries = np.r_[
        0, np.flatnonzero((np.diff(roles) != 0) | (np.diff(chunks) != 0)) + 1, len(roles)
    ]
    runs = list(pairwise(boundaries.tolist()))
    segments = []
    routed: list[tuple[int, SegmentRouting]] = []

    for seg_idx, (start, stop) in enumerate(runs):
        role, chunk = int(roles[start]), int(chunks[start])
        use_routing = (
            history_routing_top_k is not None
            and role in (CLEAN_ROLE, NOISY_ROLE)
            and chunk > history_routing_top_k
        )
        spans: list[tuple[int, int]] = []
        cand_spans: list[tuple[int, int]] = []
        for a, b in runs:
            k_role, k_chunk = int(roles[a]), int(chunks[a])
            if k_role == CONDITION_ROLE and k_chunk > chunk:
                continue
            if use_routing and k_role in (CLEAN_ROLE, NOISY_ROLE) and 0 <= k_chunk < chunk:
                cand_spans.append((a, b))
                continue
            if role == CONDITION_ROLE:
                allowed = k_role == CONDITION_ROLE
            elif use_routing:
                allowed = k_role == CONDITION_ROLE or (
                    k_role in (CLEAN_ROLE, NOISY_ROLE) and k_chunk == chunk
                )
            elif history_routing_top_k is not None:
                allowed = k_role == CONDITION_ROLE or (
                    k_role in (CLEAN_ROLE, NOISY_ROLE) and 0 <= k_chunk <= chunk
                )
            else:
                allowed = k_role == CONDITION_ROLE or (
                    k_role in (CLEAN_ROLE, NOISY_ROLE) and 0 <= chunk - k_chunk <= max_prior_chunks
                )
            if allowed:
                if spans and spans[-1][1] == a:
                    spans[-1] = (spans[-1][0], b)
                else:
                    spans.append((a, b))
        segments.append((start, stop, tuple(spans), (), None))
        if use_routing:
            routed.append(
                (
                    seg_idx,
                    SegmentRouting(
                        top_k=int(history_routing_top_k),
                        candidate_spans=tuple(cand_spans),
                    ),
                )
            )
    return SegmentPlan(tuple(segments), len(roles), routed_history=tuple(routed))


@dataclass(frozen=True)
class CausalJointLayout:
    """Camera-free causal chunkwise AV layout for Stage 1 Teacher Forcing & Stage 1.5 RF."""

    positions: Any
    tags: Any
    video_indices: Any
    audio_indices: Any
    text_indices: Any
    roles: Any
    chunks: Any
    plan: SegmentPlan
    condition_video_rows: int
    clean_video_rows: int
    clean_audio_rows: int
    noisy_audio_steps: int
    text_segment_lengths: tuple[int, ...] = ()

    def to(self, device: Any) -> CausalJointLayout:
        import torch

        return replace(
            self,
            **{
                f.name: torch.as_tensor(getattr(self, f.name), device=device)
                for f in fields(self)
                if isinstance(getattr(self, f.name), np.ndarray)
            },
        )

    def transformer_kwargs(self) -> dict[str, Any]:
        return {
            "position_ids": self.positions,
            "token_tags": self.tags,
            "video_indices": self.video_indices,
            "audio_indices": self.audio_indices,
            "text_indices": self.text_indices,
            **(
                {"text_segment_lengths": self.text_segment_lengths}
                if self.text_segment_lengths
                else {}
            ),
        }

    def times(
        self,
        video_t: Any,
        audio_t: Any,
        *,
        video_r: Any = None,
        audio_r: Any = None,
        condition_video_timestep: float = 0.999,
    ) -> tuple[Any, Any, Any]:
        """Build sorted unique ``(timestep, r_timestep, timestep_indices)`` tensors."""

        import torch

        times = torch.ones(len(self.tags), device=self.tags.device, dtype=torch.float32)
        if self.condition_video_rows > 0:
            condition = self.video_indices[: self.condition_video_rows]
            times[condition] = float(condition_video_timestep)

        noisy_video = self.video_indices[self.condition_video_rows + self.clean_video_rows :]
        noisy_audio = self.audio_indices[self.clean_audio_rows :]

        def _assign(rows: Any, value: Any, *, is_video: bool) -> None:
            vals = torch.as_tensor(value, device=times.device, dtype=torch.float32).reshape(-1)
            if vals.numel() > 1:
                vals = (
                    vals.repeat_interleave(len(rows) // vals.numel())
                    if is_video
                    else vals.repeat(2)
                )
            times[rows] = vals

        _assign(noisy_video, video_t, is_video=True)
        _assign(noisy_audio, audio_t, is_video=False)

        if video_r is None:
            unique_vals, indices = torch.unique(times, sorted=True, return_inverse=True)
            return unique_vals, None, indices

        ends = times.clone()
        _assign(noisy_video, video_r, is_video=True)
        ends[noisy_video] = times[noisy_video]
        # Re-restore ``times`` on noisy_video and assign ``ends`` cleanly:
        _assign(noisy_video, video_t, is_video=True)
        vr = torch.as_tensor(video_r, device=times.device, dtype=torch.float32).reshape(-1)
        ar = torch.as_tensor(audio_r, device=times.device, dtype=torch.float32).reshape(-1)
        ends = times.clone()
        if vr.numel() > 1:
            vr = vr.repeat_interleave(len(noisy_video) // vr.numel())
        if ar.numel() > 1:
            ar = ar.repeat(2)
        ends[noisy_video] = vr
        ends[noisy_audio] = ar
        pairs, indices = torch.unique(
            torch.stack((times, ends), dim=1), dim=0, sorted=True, return_inverse=True
        )
        return pairs[:, 0], pairs[:, 1], indices


def build_causal_joint_layout(
    tags: Any,
    *,
    chunks: int,
    current_only: bool = False,
    num_clean_chunks: int | None = None,
    lower_triangular: bool = False,
    whole_group_causal: bool = False,
    height: int = 48,
    width: int = 84,
    max_prior_clean_chunks: int = 8,
    video_sink_latents: int = 0,
    compact_clean_history: bool = False,
    history_routing_top_k: int | None = None,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    segments: SegmentSpec | None = None,
) -> CausalJointLayout:
    """Build causal chunkwise joint AV layout for parallel TF, single-chunk TF, DF, or rollout."""

    if isinstance(chunks, bool) or not isinstance(chunks, int) or chunks < 1:
        raise ValueError(f"chunks must be a positive integer, got {chunks!r}")
    if (
        isinstance(video_sink_latents, bool)
        or not isinstance(video_sink_latents, int)
        or not (0 <= video_sink_latents <= 5)
    ):
        raise ValueError(f"video_sink_latents must lie in [0, 5], got {video_sink_latents!r}")
    if segments is None:
        segments = SegmentSpec(
            tuple(5 * k for k in range(1, chunks + 1)),
            tuple(audio_edge(k) for k in range(1, chunks + 1)),
        )
    else:
        segments = segments.prefix(chunks)
    video_edges = (0, *segments.video_ends)
    audio_edges = (0, *segments.audio_ends)
    frames, steps = video_edges[-1], audio_edges[-1]
    base = build_bidirectional_layout(
        tags,
        frames,
        height,
        width,
        steps,
        patch_size=patch_size,
        segments=segments,
    )
    rp = base.rows_per_video_frame
    target = base.noisy_video_indices
    native_audio = base.audio_indices.reshape(2, steps)
    vchunks = np.repeat(np.arange(chunks, dtype=np.int64), np.asarray(segments.video_sizes) * rp)
    achunks = np.repeat(np.arange(chunks, dtype=np.int64), segments.audio_sizes)
    rolling_compact = bool(
        compact_clean_history
        and current_only
        and not lower_triangular
        and num_clean_chunks is None
        and chunks > max_prior_clean_chunks + 1
    )

    if lower_triangular or num_clean_chunks is not None:
        clean_c = (chunks - 1) if num_clean_chunks is None else int(num_clean_chunks)
        if isinstance(num_clean_chunks, bool) or not (0 <= clean_c < chunks):
            raise ValueError(
                f"num_clean_chunks must lie in [0, {chunks - 1}], got {num_clean_chunks!r}"
            )
        cframes = video_edges[clean_c]
        csteps = audio_edges[clean_c]
        nframes = frames - cframes
        nsteps = steps - csteps
        clean_v_part = target[: cframes * rp]
        clean_a_part = native_audio[:, :csteps].reshape(-1)
        clean_v_chunks = vchunks[: cframes * rp]
        clean_a_chunks = np.tile(achunks[:csteps], 2)
        noisy_v_part = target[cframes * rp : frames * rp]
        noisy_a_part = native_audio[:, csteps:steps].reshape(-1)
        noisy_v_chunks_slice = slice(cframes * rp, frames * rp)
        noisy_a_chunks_slice = slice(csteps, steps)
    else:
        cframes = video_edges[-2] if current_only else frames
        csteps = audio_edges[-2] if current_only else steps
        nframes = frames - cframes if current_only else frames
        nsteps = steps - csteps if current_only else steps
        noisy_v_part = target[-nframes * rp :]
        noisy_a_part = native_audio[:, -nsteps:].reshape(-1)
        noisy_v_chunks_slice = slice(-nframes * rp, None)
        noisy_a_chunks_slice = slice(-nsteps, None)
        if rolling_compact:
            first = chunks - (max_prior_clean_chunks + 1)
            sink = min(video_sink_latents, video_edges[1])
            keep_start = video_edges[first] * rp
            vkeep = (
                np.r_[0 : sink * rp, keep_start : cframes * rp]
                if sink > 0
                else slice(keep_start, cframes * rp)
            )
            akeep = slice(audio_edges[first], csteps)
            clean_v_part = target[vkeep]
            clean_a_part = native_audio[:, akeep].reshape(-1)
            clean_v_chunks = vchunks[vkeep]
            clean_a_chunks = np.tile(achunks[akeep], 2)
        else:
            clean_v_part = target[: cframes * rp]
            clean_a_part = native_audio[:, :csteps].reshape(-1)
            clean_v_chunks = vchunks[: cframes * rp]
            clean_a_chunks = np.tile(achunks[:csteps], 2)

    parts = [
        base.text_indices,
        base.condition_video_indices,
        clean_v_part,
        clean_a_part,
        noisy_v_part,
        noisy_a_part,
    ]
    boundaries = np.cumsum([0, *map(len, parts)])
    ix = [np.arange(a, b, dtype=np.int64) for a, b in pairwise(boundaries)]
    origin = np.concatenate(parts)
    roles = np.full(len(origin), CONDITION_ROLE, dtype=np.int64)
    ids = np.full(len(origin), -1, dtype=np.int64)

    for rows, role, chunk_ids in (
        (ix[2], CLEAN_ROLE, clean_v_chunks),
        (ix[3], CLEAN_ROLE, clean_a_chunks),
        (ix[4], NOISY_ROLE, vchunks[noisy_v_chunks_slice]),
        (ix[5], NOISY_ROLE, np.tile(achunks[noisy_a_chunks_slice], 2)),
    ):
        if len(rows) > 0:
            roles[rows] = role
            ids[rows] = chunk_ids

    video = np.concatenate((ix[1], ix[2], ix[4]))
    if segments.text_lengths:
        # Keep each document's prompts in their own read-only stream. The anchor
        # belongs with the first prompt, so every query sees a contiguous prefix.
        ids[ix[0]] = np.repeat(np.arange(chunks), segments.text_lengths)
        ids[ix[1]] = 0
        first_len = segments.text_lengths[0]
        ordered = [ix[0][:first_len], ix[1], ix[0][first_len:]]
    else:
        ordered = [ix[0], ix[1]]
    for role in (CLEAN_ROLE, NOISY_ROLE):
        ordered.extend(
            np.flatnonzero((roles == role) & (ids == k))
            for k in range(chunks)
            if np.any((roles == role) & (ids == k))
        )
    if whole_group_causal:
        if not segments.text_lengths or segments.video_offset or segments.audio_offset:
            raise ValueError("Whole-group attention requires independent prompts and a full prefix")
        if not current_only and (not lower_triangular or num_clean_chunks != chunks - 1):
            raise ValueError("Whole-group attention requires a single target without a clean copy")
        if compact_clean_history or history_routing_top_k is not None:
            raise ValueError("Whole-group attention must retain the complete history")
        # A single contiguous joint group per time interval makes each query
        # block read exactly the prefix through its own group. Output indices
        # below restore native H3 modality order, including both audio channels.
        ordered = [np.flatnonzero(ids == k) for k in range(chunks)]
    permutation = np.concatenate(ordered)
    inverse = np.argsort(permutation)
    roles = roles[permutation]
    ids = ids[permutation]
    video = inverse[video]

    eff_plan_prior = chunks if rolling_compact else max_prior_clean_chunks
    if whole_group_causal:
        edges = np.cumsum([0, *map(len, ordered)]).tolist()
        plan = SegmentPlan(tuple((a, b, ((0, b),), (), None) for a, b in pairwise(edges)), len(ids))
    else:
        plan = (
            build_block_lower_triangular_plan(
                roles,
                ids,
                max_prior_chunks=max_prior_clean_chunks,
                history_routing_top_k=history_routing_top_k,
            )
            if lower_triangular
            else build_causal_attention_plan(
                roles,
                ids,
                max_prior_clean_chunks=eff_plan_prior,
                history_routing_top_k=history_routing_top_k,
            )
        )

    return CausalJointLayout(
        positions=base.position_ids[origin][permutation],
        tags=base.token_tags[origin][permutation],
        video_indices=video,
        audio_indices=inverse[np.concatenate((ix[3], ix[5]))],
        text_indices=inverse[ix[0]],
        roles=roles,
        chunks=ids,
        plan=plan,
        condition_video_rows=len(ix[1]),
        clean_video_rows=len(ix[2]),
        clean_audio_rows=len(ix[3]),
        noisy_audio_steps=nsteps,
        text_segment_lengths=segments.text_lengths,
    )


def estimate_causal_tokens(
    num_text_tokens: int,
    total_chunks: int,
    latent_height: int,
    latent_width: int,
    *,
    forcing_mode: str = "upgraded_df",
    sampled_chunk: int | None = None,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    segments: SegmentSpec | None = None,
) -> int:
    """Count the active Stage 1 tokens, including only the selected prompt prefix."""

    pt, ph, pw = patch_size
    if pt != 1 or latent_height % ph != 0 or latent_width % pw != 0:
        raise ValueError(
            f"invalid latent grid {(latent_height, latent_width)} for patch {patch_size}"
        )
    if num_text_tokens < 1 or total_chunks < 1:
        raise ValueError("num_text_tokens and total_chunks must be >= 1")
    rp = (latent_height // ph) * (latent_width // pw)
    mode = str(forcing_mode).strip().lower()
    if mode not in {"upgraded_df", "parallel_tf", "single_chunk_tf"}:
        raise ValueError(f"unsupported forcing_mode {forcing_mode!r}")
    active = int(total_chunks)
    if mode == "single_chunk_tf" and sampled_chunk is not None:
        active = int(sampled_chunk) + 1
        if not (1 <= active <= int(total_chunks)):
            raise ValueError(
                f"sampled_chunk={sampled_chunk} out of range for total_chunks={total_chunks}"
            )
    if segments is None:
        cond = int(num_text_tokens) + rp
        media = 5 * active * rp + 2 * audio_edge(active)
    else:
        prefix = segments.prefix(active)
        text = sum(prefix.text_lengths) if prefix.text_lengths else int(num_text_tokens)
        cond = text + (rp if prefix.has_anchor else 0)
        media = prefix.video_ends[-1] * rp + 2 * prefix.audio_ends[-1]
    return cond + (2 if mode == "parallel_tf" else 1) * media


@dataclass(frozen=True)
class PackedCausalJointLayout:
    """Multi-sample packed Stage 1 causal layout with per-document isolated causal SegmentPlan."""

    positions: Any
    tags: Any
    video_indices: Any
    audio_indices: Any
    text_indices: Any
    sample_condition_video_indices: tuple[Any, ...]
    sample_noisy_video_indices: tuple[Any, ...]
    sample_noisy_audio_indices: tuple[Any, ...]
    noisy_video_output_slices: tuple[slice, ...]
    noisy_audio_output_slices: tuple[slice, ...]
    noisy_video_frames: tuple[int, ...]
    noisy_audio_steps: tuple[int, ...]
    text_segment_lengths: tuple[int, ...]
    doc_spans: tuple[tuple[int, int], ...]
    plan: SegmentPlan
    active_tokens: int
    padded_tokens: int
    latent_height: int
    latent_width: int
    patch_size: tuple[int, int, int]

    @property
    def sequence_length(self) -> int:
        return self.padded_tokens

    @property
    def num_samples(self) -> int:
        return len(self.doc_spans)

    def to(self, device: Any) -> PackedCausalJointLayout:
        import torch

        def _conv(x: Any, dtype: Any = None) -> Any:
            t = torch.as_tensor(x, device=device)
            return t if dtype is None else t.to(dtype=dtype)

        return replace(
            self,
            positions=_conv(self.positions),
            tags=_conv(self.tags, torch.long),
            video_indices=_conv(self.video_indices, torch.long),
            audio_indices=_conv(self.audio_indices, torch.long),
            text_indices=_conv(self.text_indices, torch.long),
            sample_condition_video_indices=tuple(
                _conv(arr, torch.long) for arr in self.sample_condition_video_indices
            ),
            sample_noisy_video_indices=tuple(
                _conv(arr, torch.long) for arr in self.sample_noisy_video_indices
            ),
            sample_noisy_audio_indices=tuple(
                _conv(arr, torch.long) for arr in self.sample_noisy_audio_indices
            ),
        )

    def transformer_kwargs(self) -> dict[str, Any]:
        return {
            "position_ids": self.positions,
            "token_tags": self.tags,
            "video_indices": self.video_indices,
            "audio_indices": self.audio_indices,
            "text_indices": self.text_indices,
            "attention_mask": self.plan,
            "text_segment_lengths": self.text_segment_lengths,
        }

    def times(
        self,
        video_ts: Sequence[Any],
        audio_ts: Sequence[Any],
        *,
        video_rs: Sequence[Any] | None = None,
        audio_rs: Sequence[Any] | None = None,
        condition_video_timestep: float = 0.999,
    ) -> tuple[Any, Any, Any]:
        """Build sorted unique ``(timestep, r_timestep, timestep_indices)`` for packed samples."""

        import torch

        if len(video_ts) != self.num_samples or len(audio_ts) != self.num_samples:
            raise ValueError("video_ts and audio_ts must match num_samples")

        device = self.tags.device
        times = torch.ones(self.padded_tokens, device=device, dtype=torch.float32)

        def _assign(target_buf: Any, rows: Any, value: Any, *, is_video: bool) -> None:
            vals = torch.as_tensor(value, device=device, dtype=torch.float32).reshape(-1)
            if vals.numel() > 1:
                vals = (
                    vals.repeat_interleave(len(rows) // vals.numel())
                    if is_video
                    else vals.repeat(2)
                )
            target_buf[rows] = vals

        for idx in range(self.num_samples):
            cond_rows = self.sample_condition_video_indices[idx]
            if int(cond_rows.numel()) > 0:
                times[cond_rows] = float(condition_video_timestep)
            _assign(times, self.sample_noisy_video_indices[idx], video_ts[idx], is_video=True)
            _assign(times, self.sample_noisy_audio_indices[idx], audio_ts[idx], is_video=False)

        if video_rs is None:
            unique_vals, indices = torch.unique(times, sorted=True, return_inverse=True)
            return unique_vals, None, indices

        assert audio_rs is not None
        if len(video_rs) != self.num_samples or len(audio_rs) != self.num_samples:
            raise ValueError("video_rs and audio_rs must match num_samples")
        ends = times.clone()
        for idx in range(self.num_samples):
            _assign(ends, self.sample_noisy_video_indices[idx], video_rs[idx], is_video=True)
            _assign(ends, self.sample_noisy_audio_indices[idx], audio_rs[idx], is_video=False)
        pairs, indices = torch.unique(
            torch.stack((times, ends), dim=1), dim=0, sorted=True, return_inverse=True
        )
        return pairs[:, 0], pairs[:, 1], indices


def build_packed_causal_joint_layout(
    samples: Sequence[
        tuple[Any, int, int | None] | tuple[Any, int, int | None, SegmentSpec | None]
    ],
    *,
    forcing_mode: str = "upgraded_df",
    whole_group_causal: bool = False,
    height: int = 48,
    width: int = 84,
    max_prior_clean_chunks: int = 8,
    history_routing_top_k: int | None = None,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    pad_to_length: int | None = None,
) -> PackedCausalJointLayout:
    """Pack multiple variable-length Stage 1 causal documents into one sequence.

    Each entry in ``samples`` is ``(tags, total_chunks, split_or_target_chunk)``
    optionally followed by a ``SegmentSpec``. The tags must cover the active prefix.
    - ``parallel_tf``: ``split_or_target_chunk`` is ignored (all ``total_chunks`` duplicated).
    - ``single_chunk_tf``: ``split_or_target_chunk`` is target noisy chunk ``k`` in ``0..C-1``
      (truncates document to ``k + 1`` chunks with ``k`` clean and ``1`` noisy).
    - ``upgraded_df``: ``split_or_target_chunk`` is first noisy chunk ``s`` in ``0..C-1``
      (full ``C`` chunks with ``s`` clean prefix and ``C - s`` noisy suffix).
    """

    if not samples:
        raise ValueError("build_packed_causal_joint_layout requires at least one sample")
    mode = str(forcing_mode).strip().lower()
    if whole_group_causal and mode != "single_chunk_tf":
        raise ValueError("Whole-group attention only supports single_chunk_tf")
    rp = (height // patch_size[1]) * (width // patch_size[2])

    sub_layouts: list[CausalJointLayout] = []
    noisy_v_frames: list[int] = []
    for item in samples:
        if len(item) == 4:
            tags, total_chunks, split_idx, segments = item
        else:
            tags, total_chunks, split_idx = item
            segments = None
        c_tot = int(total_chunks)
        if mode == "parallel_tf":
            sub = build_causal_joint_layout(
                tags,
                chunks=c_tot,
                current_only=False,
                lower_triangular=False,
                height=height,
                width=width,
                max_prior_clean_chunks=max_prior_clean_chunks,
                history_routing_top_k=history_routing_top_k,
                patch_size=patch_size,
                segments=segments,
            )
        elif mode == "single_chunk_tf":
            if split_idx is None:
                raise ValueError("single_chunk_tf requires target chunk index k")
            k = int(split_idx)
            if not 0 <= k < c_tot:
                raise ValueError(f"target chunk {k} out of range for total_chunks={c_tot}")
            sub = build_causal_joint_layout(
                tags,
                chunks=k + 1,
                num_clean_chunks=k,
                lower_triangular=True,
                whole_group_causal=whole_group_causal,
                height=height,
                width=width,
                max_prior_clean_chunks=max_prior_clean_chunks,
                history_routing_top_k=history_routing_top_k,
                patch_size=patch_size,
                segments=segments,
            )
        elif mode == "upgraded_df":
            if split_idx is None:
                raise ValueError("upgraded_df requires first noisy chunk index s")
            s = int(split_idx)
            sub = build_causal_joint_layout(
                tags,
                chunks=c_tot,
                num_clean_chunks=s,
                lower_triangular=True,
                height=height,
                width=width,
                max_prior_clean_chunks=max_prior_clean_chunks,
                history_routing_top_k=history_routing_top_k,
                patch_size=patch_size,
                segments=segments,
            )
        else:
            raise ValueError(f"unsupported forcing_mode {forcing_mode!r}")
        noisy_v_frames.append(
            (len(sub.video_indices) - sub.condition_video_rows - sub.clean_video_rows) // rp
        )
        sub_layouts.append(sub)

    doc_spans: list[tuple[int, int]] = []
    video_parts: list[np.ndarray] = []
    audio_parts: list[np.ndarray] = []
    text_parts: list[np.ndarray] = []
    cond_v_parts: list[np.ndarray] = []
    noisy_v_parts: list[np.ndarray] = []
    noisy_a_parts: list[np.ndarray] = []
    noisy_v_out_slices: list[slice] = []
    noisy_a_out_slices: list[slice] = []
    noisy_a_steps_list: list[int] = []
    text_seg_lens: list[int] = []
    shifted_segments: list[
        tuple[int, int, tuple[tuple[int, int], ...], tuple[int, ...], int | None]
    ] = []
    shifted_routed: list[tuple[int, SegmentRouting]] = []

    seq_offset = 0
    v_out_offset = 0
    a_out_offset = 0

    for sub, nv_frames in zip(sub_layouts, noisy_v_frames, strict=True):
        doc_len = len(sub.tags)
        doc_spans.append((seq_offset, seq_offset + doc_len))

        v_idx = seq_offset + np.asarray(sub.video_indices, dtype=np.int64)
        a_idx = seq_offset + np.asarray(sub.audio_indices, dtype=np.int64)
        t_idx = seq_offset + np.asarray(sub.text_indices, dtype=np.int64)

        video_parts.append(v_idx)
        audio_parts.append(a_idx)
        text_parts.append(t_idx)
        text_seg_lens.extend(sub.text_segment_lengths or (int(t_idx.size),))

        cond_v_parts.append(v_idx[: sub.condition_video_rows])
        nv_start_local = sub.condition_video_rows + sub.clean_video_rows
        noisy_v_parts.append(v_idx[nv_start_local:])
        noisy_a_parts.append(a_idx[sub.clean_audio_rows :])

        nv_rows = nv_frames * rp
        noisy_v_out_slices.append(
            slice(v_out_offset + nv_start_local, v_out_offset + nv_start_local + nv_rows)
        )
        v_out_offset += int(v_idx.size)

        na_rows = 2 * int(sub.noisy_audio_steps)
        noisy_a_out_slices.append(
            slice(
                a_out_offset + sub.clean_audio_rows,
                a_out_offset + sub.clean_audio_rows + na_rows,
            )
        )
        a_out_offset += int(a_idx.size)
        noisy_a_steps_list.append(int(sub.noisy_audio_steps))

        seg_base = len(shifted_segments)
        for q_start, q_stop, spans, cached, commit in sub.plan.segments:
            shifted_spans = tuple((seq_offset + a, seq_offset + b) for a, b in spans)
            shifted_segments.append(
                (seq_offset + q_start, seq_offset + q_stop, shifted_spans, cached, commit)
            )
        for local_seg_idx, routing in sub.plan.routed_history:
            shifted_cand = tuple(
                (seq_offset + a, seq_offset + b) for a, b in routing.candidate_spans
            )
            shifted_routed.append(
                (
                    seg_base + local_seg_idx,
                    SegmentRouting(
                        top_k=routing.top_k,
                        candidate_spans=shifted_cand,
                        candidate_cached=routing.candidate_cached,
                    ),
                )
            )
        seq_offset += doc_len

    active_tokens = seq_offset
    if pad_to_length is None:
        padded_tokens = active_tokens
    else:
        padded_tokens = int(pad_to_length)
        if padded_tokens < active_tokens:
            raise ValueError(
                f"pad_to_length={padded_tokens} is smaller than active_tokens={active_tokens}"
            )

    positions = np.zeros((padded_tokens, 3), dtype=np.float64)
    tags_arr = np.full(padded_tokens, VIDEO_TAG, dtype=np.int64)
    for (start, stop), sub in zip(doc_spans, sub_layouts, strict=True):
        positions[start:stop] = np.asarray(sub.positions, dtype=np.float64)
        tags_arr[start:stop] = np.asarray(sub.tags, dtype=np.int64)

    packed_plan = SegmentPlan(
        segments=tuple(shifted_segments),
        sequence_length=padded_tokens,
        routed_history=tuple(shifted_routed),
    )

    return PackedCausalJointLayout(
        positions=positions,
        tags=tags_arr,
        video_indices=np.concatenate(video_parts),
        audio_indices=np.concatenate(audio_parts),
        text_indices=np.concatenate(text_parts),
        sample_condition_video_indices=tuple(cond_v_parts),
        sample_noisy_video_indices=tuple(noisy_v_parts),
        sample_noisy_audio_indices=tuple(noisy_a_parts),
        noisy_video_output_slices=tuple(noisy_v_out_slices),
        noisy_audio_output_slices=tuple(noisy_a_out_slices),
        noisy_video_frames=tuple(noisy_v_frames),
        noisy_audio_steps=tuple(noisy_a_steps_list),
        text_segment_lengths=tuple(text_seg_lens),
        doc_spans=tuple(doc_spans),
        plan=packed_plan,
        active_tokens=active_tokens,
        padded_tokens=padded_tokens,
        latent_height=height,
        latent_width=width,
        patch_size=patch_size,
    )


__all__ = [
    "AUDIO_TAG",
    "CLEAN_ROLE",
    "CONDITION_ROLE",
    "NOISY_ROLE",
    "TEXT_TAG",
    "VIDEO_TAG",
    "BidirectionalLayout",
    "CausalJointLayout",
    "PackedBidirectionalLayout",
    "PackedCausalJointLayout",
    "SegmentSpec",
    "build_bidirectional_layout",
    "build_block_lower_triangular_plan",
    "build_causal_attention_plan",
    "build_causal_joint_layout",
    "build_packed_bidirectional_layout",
    "build_packed_causal_joint_layout",
    "build_packed_row_timesteps",
    "build_row_timesteps",
    "estimate_bidirectional_tokens",
    "estimate_causal_tokens",
    "patchify_video",
    "unpatchify_video",
]
