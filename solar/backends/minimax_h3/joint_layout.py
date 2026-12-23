"""Causal H3 audio/video packing with native absolute rotary positions.

Five video latents span 17 pixel frames. At 24 fps and 40 audio latents/s,
audio chunks contain 28, 28, 29 steps. Clean AV sees its causal clean prefix;
noisy AV sees its own chunk and five strictly earlier clean chunks.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from itertools import pairwise
from typing import Any

import numpy as np

from .layout import build_stage0p5_layout
from .segmented_attention import H3SegmentPlan, H3SegmentRouting

CONDITION, CLEAN, NOISY = range(3)


def audio_edge(chunk: int) -> int:
    if type(chunk) is not int or chunk < 0:
        raise ValueError("audio chunk index must be nonnegative")
    return chunk * 85 // 3


def audio_chunk_sizes(chunks: int) -> tuple[int, ...]:
    return tuple(audio_edge(k + 1) - audio_edge(k) for k in range(chunks))


@dataclass(frozen=True)
class JointLayout:
    positions: Any
    tags: Any
    video_indices: Any
    audio_indices: Any
    text_indices: Any
    roles: Any
    chunks: Any
    plan: H3SegmentPlan
    condition_video_rows: int
    clean_video_rows: int
    clean_audio_rows: int
    noisy_audio_steps: int
    camera_indices: Any
    camera_frames: Any
    event_indices: Any = None

    def to(self, device: Any) -> JointLayout:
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
        return dict(
            position_ids=self.positions,
            token_tags=self.tags,
            video_indices=self.video_indices,
            audio_indices=self.audio_indices,
            text_indices=self.text_indices,
        )

    def times(
        self, video_t: Any, audio_t: Any, *, video_r: Any = None, audio_r: Any = None
    ) -> tuple[Any, Any, Any]:
        import torch

        times = torch.ones(len(self.tags), device=self.tags.device, dtype=torch.float32)
        condition = self.video_indices[: self.condition_video_rows]
        # Historical Memory stays clean (t=1); only the anchor is augmented.
        times[condition[self.roles[condition] == CONDITION]] = 0.999
        video = self.video_indices[self.condition_video_rows + self.clean_video_rows :]
        audio = self.audio_indices[self.clean_audio_rows :]

        def assign(rows, value, *, is_video):
            values = torch.as_tensor(value, device=times.device).reshape(-1)
            if values.numel() > 1:
                values = (
                    values.repeat_interleave(len(rows) // values.numel())
                    if is_video
                    else values.repeat(2)
                )
            times[rows] = values

        assign(video, video_t, is_video=True)
        assign(audio, audio_t, is_video=False)
        if video_r is None:
            values, indices = torch.unique(times, sorted=True, return_inverse=True)
            return values, None, indices
        ends = times.clone()
        ends[video] = torch.as_tensor(video_r, device=times.device).reshape(())
        ends[audio] = torch.as_tensor(audio_r, device=times.device).reshape(())
        pairs, indices = torch.unique(
            torch.stack((times, ends), 1), dim=0, sorted=True, return_inverse=True
        )
        return pairs[:, 0], pairs[:, 1], indices


def _attention_plan(
    roles: np.ndarray,
    chunks: np.ndarray,
    *,
    max_prior_clean_chunks: int = 5,
    history_routing_top_k: int | None = None,
) -> H3SegmentPlan:
    if (
        isinstance(max_prior_clean_chunks, bool)
        or not isinstance(max_prior_clean_chunks, int)
        or max_prior_clean_chunks < 1
    ):
        raise ValueError("max_prior_clean_chunks must be a positive integer")
    if history_routing_top_k is not None and (
        isinstance(history_routing_top_k, bool)
        or not isinstance(history_routing_top_k, int)
        or history_routing_top_k < 1
    ):
        raise ValueError("history_routing_top_k must be a positive integer when enabled")

    boundaries = np.r_[
        0, np.flatnonzero((np.diff(roles) != 0) | (np.diff(chunks) != 0)) + 1, len(roles)
    ]
    runs = list(pairwise(boundaries.tolist()))
    segments = []
    routed: list[tuple[int, H3SegmentRouting]] = []
    window_upper = max_prior_clean_chunks + 1
    for seg_idx, (start, stop) in enumerate(runs):
        role, chunk = int(roles[start]), int(chunks[start])
        use_routing = (
            history_routing_top_k is not None
            and role == NOISY
            and chunk > history_routing_top_k
        )
        spans: list[tuple[int, int]] = []
        cand_spans: list[tuple[int, int]] = []
        for a, b in runs:
            key, kchunk = int(roles[a]), int(chunks[a])
            if use_routing and key == CLEAN and 0 <= kchunk < chunk:
                cand_spans.append((a, b))
                continue
            if history_routing_top_k is not None and role == NOISY:
                allowed = (
                    key == CONDITION
                    or (not use_routing and key == CLEAN and 0 <= kchunk < chunk)
                    or (key == NOISY and kchunk == chunk)
                )
            else:
                allowed = (
                    key == CONDITION
                    or (role == CLEAN and key == CLEAN and kchunk <= chunk)
                    or (role == NOISY and key == CLEAN and 1 <= chunk - kchunk < window_upper)
                    or (role == NOISY and key == NOISY and kchunk == chunk)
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
                    H3SegmentRouting(
                        top_k=int(history_routing_top_k),
                        candidate_spans=tuple(cand_spans),
                    ),
                )
            )
    return H3SegmentPlan(tuple(segments), len(roles), routed_history=tuple(routed))


def build_joint_layout(
    tags: Any,
    *,
    chunks: int,
    current_only: bool,
    height: int = 48,
    width: int = 84,
    max_prior_clean_chunks: int = 5,
    window_chunks: int | None = None,
    history_routing_top_k: int | None = None,
) -> JointLayout:
    """Use full clean history in training and the identical generated prefix at inference."""
    if type(chunks) is not int or not 1 <= chunks <= 10:
        raise ValueError("joint Stage1 needs one to ten chunks")
    if window_chunks is not None:
        if type(window_chunks) is not int or not 1 <= window_chunks <= 10:
            raise ValueError("joint Stage1 window_chunks must be in [1, 10]")
        max_prior_clean_chunks = window_chunks - 1
    frames, steps = 5 * chunks, audio_edge(chunks)
    base = build_stage0p5_layout(tags, 50, height, width, audio_edge(10))
    rp = base.rows_per_video_frame
    target = base.noisy_video_indices[: frames * rp]
    native_audio = base.audio_indices.reshape(2, audio_edge(10))[:, :steps]
    cframes = frames - 5 if current_only else frames
    csteps = audio_edge(chunks - 1) if current_only else steps
    nframes = 5 if current_only else frames
    nsteps = steps - csteps if current_only else steps
    parts = [
        base.text_indices,
        base.condition_video_indices,
        target[: cframes * rp],
        native_audio[:, :csteps].reshape(-1),
        target[-nframes * rp :],
        native_audio[:, -nsteps:].reshape(-1),
    ]
    boundaries = np.cumsum([0, *map(len, parts)])
    ix = [np.arange(a, b) for a, b in pairwise(boundaries)]
    origin = np.concatenate(parts)
    roles = np.full(len(origin), CONDITION, dtype=np.int64)
    ids = np.full(len(origin), -1, dtype=np.int64)
    vchunks = np.repeat(np.arange(chunks), 5 * rp)
    achunks = np.repeat(np.arange(chunks), audio_chunk_sizes(chunks))
    for rows, role, chunk_ids in (
        (ix[2], CLEAN, vchunks[: cframes * rp]),
        (ix[3], CLEAN, np.tile(achunks[:csteps], 2)),
        (ix[4], NOISY, vchunks[-nframes * rp :]),
        (ix[5], NOISY, np.tile(achunks[-nsteps:], 2)),
    ):
        roles[rows], ids[rows] = role, chunk_ids
    video = np.concatenate((ix[1], ix[2], ix[4]))
    camera_frames = np.concatenate(
        (
            np.zeros(rp, dtype=np.int64),
            np.repeat(np.arange(cframes) + 1, rp),
            np.repeat(np.arange(frames - nframes, frames) + 1, rp),
        )
    )
    # One contiguous AV segment per chunk shares the same attention call;
    # modality indices retain their channel-major input/output order.
    ordered = [np.flatnonzero(roles == CONDITION)]
    for role in (CLEAN, NOISY):
        ordered.extend(np.flatnonzero((roles == role) & (ids == k)) for k in range(chunks))
    permutation = np.concatenate(ordered)
    inverse = np.argsort(permutation)
    roles, ids = roles[permutation], ids[permutation]
    video = inverse[video]
    return JointLayout(
        base.position_ids[origin][permutation],
        base.token_tags[origin][permutation],
        video,
        inverse[np.concatenate((ix[3], ix[5]))],
        inverse[ix[0]],
        roles,
        ids,
        _attention_plan(
            roles,
            ids,
            max_prior_clean_chunks=max_prior_clean_chunks,
            history_routing_top_k=history_routing_top_k,
        ),
        len(ix[1]),
        len(ix[2]),
        len(ix[3]),
        nsteps,
        video,
        camera_frames,
    )


def with_event(layout: JointLayout, *, length: int, chunk: int) -> JointLayout:
    """Keep AV visibility unchanged; E reads C/E and is visible from its onset.

    Adapts SolarWM-Internal 593a42c, joint_layout.py::with_event, to the
    existing audio Stage1 span plan. Onset is metadata, never an embedding.
    """
    if type(length) is not int or length <= 0 or type(chunk) is not int or not 0 <= chunk < 10:
        raise ValueError("Event requires nonempty tokens and an onset chunk in [0,10)")
    if layout.event_indices is not None:
        raise ValueError("Event rows are already attached")
    start, stop = len(layout.tags), len(layout.tags) + length
    segments = []
    for a, b, spans, cached, commit in layout.plan.segments:
        visible = layout.roles[a] in (CLEAN, NOISY) and layout.chunks[a] >= chunk
        segments.append((a, b, (*spans, (start, stop)) if visible else spans, cached, commit))
    text = layout.text_indices
    boundaries = np.r_[0, np.flatnonzero(np.diff(text) != 1) + 1, len(text)]
    spans = tuple((int(text[a]), int(text[b - 1]) + 1) for a, b in pairwise(boundaries))
    segments.append((start, stop, (*spans, (start, stop)), (), None))
    positions = np.zeros((length, 3), dtype=layout.positions.dtype)
    positions[:, 0] = np.arange(len(text), len(text) + length)
    return replace(
        layout,
        positions=np.concatenate((layout.positions, positions)),
        tags=np.concatenate((layout.tags, np.ones(length, dtype=layout.tags.dtype))),
        roles=np.concatenate((layout.roles, np.full(length, 3, dtype=layout.roles.dtype))),
        chunks=np.concatenate((layout.chunks, np.full(length, chunk, dtype=layout.chunks.dtype))),
        plan=H3SegmentPlan(tuple(segments), stop, routed_history=layout.plan.routed_history),
        event_indices=np.arange(start, stop, dtype=np.int64),
    )
