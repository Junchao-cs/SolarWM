"""Plan shared or time-local conditioning on the native video and audio grids."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise
from typing import Any

from solar.errors import DataContractError

from ..modeling.geometry import DEFAULT_GEOMETRY, align_pixel_frames, latent_frames_to_pixel_frames
from ..modeling.layout import SegmentSpec
from .windows import WINDOW_TENSORS, WindowRequest, image_windows

_FPS = DEFAULT_GEOMETRY.semantic_fps
_AUDIO_HZ = DEFAULT_GEOMETRY.audio_latents_per_second


@dataclass(frozen=True)
class _Shot:
    number: str
    start: float
    end: float
    text: str


def _seconds(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise DataContractError(f"{name} must be a finite number of seconds")
    return float(value)


def _caption(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DataContractError(f"{name} must be a nonempty string")
    return value


def _clip_duration(meta: Mapping[str, Any], encoded_frames: int) -> float:
    """Exclude right padding from the clip clock, even if a cut falls just before it."""
    if "clip_frame_count" in meta:
        frames = meta["clip_frame_count"]
        if type(frames) is not int or frames < 1 or align_pixel_frames(frames) != encoded_frames:
            raise DataContractError("clip_frame_count must align to the encoded video length")
        return frames / _FPS
    shots = meta.get("shots")
    cuts = meta.get("shot_cuts_sec")
    if isinstance(shots, (list, tuple)) and shots and isinstance(shots[-1], Mapping):
        end = _seconds(shots[-1].get("end_sec"), "shot end_sec")
    elif isinstance(cuts, (list, tuple)) and cuts:
        end = _seconds(cuts[-1], "final shot cut")
    else:
        return encoded_frames / _FPS
    # Rounded timestamps may differ from the original duration by a fraction of a frame.
    if 0 < end <= encoded_frames / _FPS:
        frames = round(end * _FPS)
        if frames > 0 and align_pixel_frames(frames) == encoded_frames:
            return frames / _FPS
    return encoded_frames / _FPS


def _shots(meta: Mapping[str, Any], duration: float, *, multi: bool) -> list[_Shot]:
    """Read clip-relative cuts. Allow rounding of the last timestamp by one video frame."""
    items = meta.get("shots")
    if items is None and not multi:
        cuts = meta.get("shot_cuts_sec")
        if isinstance(cuts, (list, tuple)):
            items = [{"start_sec": a, "end_sec": b} for a, b in pairwise(cuts)]
    if not isinstance(items, (list, tuple)) or not items:
        raise DataContractError("Original shot cuts are required in shots for this training mode")

    shots: list[_Shot] = []
    ids: set[str] = set()
    previous = 0.0
    for i, item in enumerate(items, 1):
        if not isinstance(item, Mapping):
            raise DataContractError("shots must contain objects with start_sec and end_sec")
        start = _seconds(item.get("start_sec"), "shot start_sec")
        end = _seconds(item.get("end_sec"), "shot end_sec")
        if abs(start - previous) > 1e-6 or end <= start:
            raise DataContractError("shots must be contiguous, strictly increasing and start at 0")
        if i == len(items):
            if abs(end - duration) * _FPS > 1 + 1e-6:
                raise DataContractError("Final shot boundary must match the clip duration")
            end = duration
        if not previous < end <= duration:
            raise DataContractError("Shot boundary outside the encoded clip")
        number = item.get("id", i)
        if type(number) not in (str, int) or not str(number).strip() or str(number) in ids:
            raise DataContractError("Shot IDs must be unique nonempty strings or integers")
        ids.add(str(number))
        text = _caption(item.get("caption"), "shot caption") if multi else ""
        shots.append(_Shot(str(number), previous, end, text))
        previous = end
    return shots


def _partition(
    times: Sequence[float], edges: Sequence[tuple[int, int]], low: float, high: float
) -> list[int]:
    """Prefer intervals in range, then minimize deviations from the midpoint.

    Only transitions with a positive number of both video and audio rows are legal.
    Very short shots may therefore share a segment even when their cut times differ.
    """
    middle = (low + high) / 2
    costs = [(math.inf, math.inf)] * len(times)
    costs[0] = (0.0, 0.0)
    parent = [-1] * len(times)
    for end in range(1, len(times)):
        for start in range(end - 1, -1, -1):
            length = times[end] - times[start]
            penalty = max(low - length, length - high, 0.0) ** 2
            if length > high and penalty > costs[end][0]:
                break
            if edges[end][0] <= edges[start][0] or edges[end][1] <= edges[start][1]:
                continue
            score = (costs[start][0] + penalty, costs[start][1] + (length - middle) ** 2)
            if score < costs[end]:
                costs[end] = score
                parent[end] = start
    selected = []
    index = len(times) - 1
    while index > 0:
        selected.append(index)
        index = parent[index]
    if index != 0:
        raise DataContractError("Cannot partition the shot cuts on both latent grids")
    return selected[::-1]


def _timeline(
    meta: Mapping[str, Any], data_cfg: Mapping[str, Any], num_latents: int, has_anchor: bool
) -> tuple[SegmentSpec, tuple[float, ...], list[_Shot]]:
    frame_count = latent_frames_to_pixel_frames(num_latents)
    duration = _clip_duration(meta, frame_count)
    shot_mode = data_cfg.get("shot_mode", "single")
    cfg = data_cfg.get("chunking", {})
    mode = cfg.get("mode", "fixed")
    if shot_mode not in ("single", "multi") or mode not in ("fixed", "variable"):
        raise DataContractError("Expected shot_mode single/multi and chunking.mode fixed/variable")
    shots = []
    if mode == "variable" or shot_mode == "multi":
        shots = _shots(meta, duration, multi=shot_mode == "multi")

    # Compute every cut from its absolute time. Rounding a duration and repeating
    # it would drift because the video encoder spans 1, 4, 4, 4, 4 frames per cycle.
    spans = DEFAULT_GEOMETRY.rope_frames_per_latent
    grid = list(accumulate((spans[i % len(spans)] for i in range(num_latents)), initial=0))

    def edge(seconds: float) -> tuple[int, int]:
        # A partial final VAE cycle belongs to the last real segment.
        if seconds == duration:
            return num_latents, round(frame_count / _FPS * _AUDIO_HZ)
        frame = seconds * _FPS
        k = min(bisect_left(grid, frame), num_latents)
        if k and frame - grid[k - 1] < grid[k] - frame:
            k -= 1
        return k, round(seconds * _AUDIO_HZ)

    if mode == "fixed":
        step = _seconds(cfg.get("duration_sec", 5.0), "duration_sec")
        if step < 1 / _FPS:
            raise DataContractError("duration_sec must span at least one video frame")
        times = [step * i for i in range(math.ceil(duration / step))] + [duration]
        edges = [edge(t) for t in times]
        selected = []
        previous = 0
        for i in range(1, len(times) - 1):
            # Merge sub-latent tails instead of emitting empty video or audio segments.
            if all(edges[previous][axis] < edges[i][axis] < edges[-1][axis] for axis in (0, 1)):
                selected.append(i)
                previous = i
        selected.append(len(times) - 1)
    else:
        low = _seconds(cfg.get("min_duration_sec", 10.0), "min_duration_sec")
        high = _seconds(cfg.get("max_duration_sec", 15.0), "max_duration_sec")
        if not 0 < low <= high:
            raise DataContractError("Expected 0 < min_duration_sec <= max_duration_sec")
        times = [0.0, *(shot.end for shot in shots)]
        edges = [edge(t) for t in times]
        selected = _partition(times, edges, low, high)

    spec = SegmentSpec(
        video_ends=tuple(edges[i][0] for i in selected),
        audio_ends=tuple(edges[i][1] for i in selected),
        has_anchor=has_anchor,
    )
    return spec, (0.0, *(times[i] for i in selected)), shots


def plan_segments(
    meta: Mapping[str, Any],
    *,
    data_cfg: Mapping[str, Any],
    num_latents: int,
    has_anchor: bool = True,
) -> SegmentSpec:
    """Plan the full clip on CPU before tokenization. Prompt lengths are not yet known."""
    return _timeline(meta, data_cfg, num_latents, has_anchor)[0]


def window_start_frames(
    meta: Mapping[str, Any], *, data_cfg: Mapping[str, Any], num_latents: int
) -> tuple[int, ...]:
    """Return noninitial source frame indices for independent I2VA anchor encoding."""
    _, times, _ = _timeline(meta, data_cfg, num_latents, True)
    return tuple(round(t * _FPS) for t in times[1:-1])


def _prompt(
    meta: Mapping[str, Any], shots: Sequence[_Shot], left: float, right: float, origin: float
) -> str:
    lines = [_caption(meta.get("global_caption"), "global_caption")]
    for shot in shots:
        start, end = max(shot.start, left), min(shot.end, right)
        if start < end:
            lines.append(
                f"<shot_{shot.number}> <{start - origin:.2f}-{end - origin:.2f}> {shot.text}"
            )
    return "\n".join(lines)


def prepare_online_sample(
    tensors: Mapping[str, Any],
    meta: Mapping[str, Any],
    *,
    encoder: Any,
    data_cfg: Mapping[str, Any],
    cond_mode: str,
    num_latents: int,
    window: WindowRequest | None = None,
) -> tuple[dict[str, Any], SegmentSpec]:
    """Encode independent prompts and attach the active conditioning tensors.

    Only the selected prompts reach the online text model. Pass the returned
    spec to parse_sample_tensors to slice media after full-record validation.
    """
    import torch

    if cond_mode not in ("t2va", "i2va"):
        raise DataContractError("cond_mode must be i2va or t2va")
    image = None
    if cond_mode == "i2va":
        image = tensors.get("first_frame")
        if image is None:
            raise DataContractError("Online I2VA requires first_frame as raw uint8 RGB pixels")
    spec, times, shots = _timeline(meta, data_cfg, num_latents, image is not None)
    multi = data_cfg.get("shot_mode", "single") == "multi"
    start, end = 0, len(spec.video_ends)
    anchors: dict[int, int] = {}
    target = tensors.get("target_latents")
    if window is not None and target is not None and spec.has_anchor:
        frames = tuple(round(t * _FPS) for t in times[1:-1])
        anchors = image_windows(tensors, frames, target)

    def prompt(first: int, index: int) -> tuple[str, Any]:
        if multi:
            text = _prompt(meta, shots, times[index], times[index + 1], times[first])
        else:
            text = _caption(meta.get("caption"), "caption")
        frame = image if index == first else None
        if frame is not None and first:
            frame = tensors["window_first_frames"][anchors[first]]
        return text, frame

    # Alternate encoders without a token counter may need to encode a
    # candidate to measure it. Reuse those results within this source read.
    measured: dict[tuple[int, int], tuple[Any, Any]] = {}

    def prompt_length(first: int, index: int) -> int:
        if not multi and index > first:
            return 0
        text, frame = prompt(first, index)
        if hasattr(encoder, "count_tokens"):
            return encoder.count_tokens(text, image=frame)
        measured[first, index] = encoder.encode(text, image=frame)
        return int(measured[first, index][0].shape[0])

    if window is not None and target is not None:
        start, end = window.choose(
            spec,
            *target.shape[-2:],
            starts=(0, *anchors) if spec.has_anchor else range(end),
            prompt_length=prompt_length,
        )
        spec = spec.window(start, end)
    states, tags = [], []
    for i in range(start, end if multi else start + 1):
        if (start, i) in measured:
            hidden, types = measured[start, i]
        else:
            text, frame = prompt(start, i)
            hidden, types = encoder.encode(text, image=frame)
        if hidden.ndim != 2 or not hidden.shape[0] or types.shape != (hidden.shape[0],):
            raise DataContractError("Expected matching [tokens, features] and [tokens] prompt data")
        states.append(hidden)
        tags.append(types)
    if multi:
        spec = replace(spec, text_lengths=tuple(int(x.shape[0]) for x in states))
    if window is not None and target is not None:
        cost = window.tokens(spec, sum(x.shape[0] for x in states), *target.shape[-2:])
        if cost > window.budget:
            raise DataContractError(
                f"encoded window requires {cost} tokens, exceeding the planned budget "
                f"of {window.budget}. Check the text encoder token count."
            )
    # Discard stale cached conditioning, including the inactive modality. Raw pixels
    # are no longer needed after encoding and should not enter the packing buffer.
    cached = {"first_frame", "prompt_embeds", "text_token_tags", "t2va_embeds", "t2va_tags"}
    cached.update(WINDOW_TENSORS)
    if not spec.has_anchor:
        cached.add("anchor_latents")
    result = {key: value for key, value in tensors.items() if key not in cached}
    if spec.has_anchor:
        if start:
            result["anchor_latents"] = tensors["window_anchor_latents"][anchors[start]].clone()
        result["prompt_embeds"] = torch.cat(states)
        result["text_token_tags"] = torch.cat(tags)
    else:
        result["t2va_embeds"] = torch.cat(states)
        result["t2va_tags"] = torch.cat(tags)
    return result, spec
