"""Shot-aligned MAGI-2 packing on the shared SolarVideo window sampler."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

import torch
from torch.nn import functional as F

from ..data.segments import _partition
from ..data.windows import WindowRequest
from ..modeling.flow import shift_sigma
from ..modeling.layout import SegmentSpec

VIDEO_FPS = 25
AUDIO_FPS = 44100 / 1024


@dataclass(frozen=True)
class Magi2WindowRequest(WindowRequest):
    """One row per spatial latent cell and per audio step, with no H3 spatial patch."""

    def tokens(self, spec: SegmentSpec, text: int, height: int, width: int) -> int:
        return text + spec.video_ends[-1] * height * width + spec.audio_ends[-1]


def plan_clip_chunks(video_shape, audio_steps, metadata, policy):
    """Snap to the native first-plane grid. Variable intervals always use original cuts."""
    _, frames, _h, _w = video_shape
    duration = max((1 + 4 * (frames - 1)) / VIDEO_FPS, audio_steps / AUDIO_FPS)
    if abs((1 + 4 * (frames - 1)) / VIDEO_FPS - audio_steps / AUDIO_FPS) > 0.2:
        raise ValueError("MAGI-2 audio and video clocks disagree")
    shots = metadata["shot_tokens"]
    prompt = int(metadata["prompt_tokens"])
    if any(len(row) != 3 or not 0 <= row[2] <= prompt or row[0] >= row[1] for row in shots):
        raise ValueError("expected [start_seconds, end_seconds, first_token] per shot")
    if any(a[0] > b[0] or a[2] > b[2] for a, b in pairwise(shots)):
        raise ValueError("shot times and token offsets must be monotone")

    def edge(t):
        if t <= 0:
            return 0, 0
        if t >= duration:
            return frames, audio_steps
        v = min(frames, 1 + round((t * VIDEO_FPS - 1) / 4))
        return v, min(audio_steps, round(t * AUDIO_FPS))

    if policy["mode"] == "variable":
        if not shots:
            raise ValueError("variable windows require shot cuts")
        times = [0.0, *sorted({r[0] for r in shots if 0 < r[0] < duration}), duration]
        edges = [edge(t) for t in times]
        selected = _partition(times, edges, policy["min_duration_sec"], policy["max_duration_sec"])
    else:
        step = policy["duration_sec"]
        times = [i * step for i in range(math.ceil(duration / step))] + [duration]
        edges = [edge(t) for t in times]
        selected = []
        previous = 0
        for i in range(1, len(times) - 1):
            if all(edges[previous][axis] < edges[i][axis] < edges[-1][axis] for axis in (0, 1)):
                selected.append(i)
                previous = i
        selected.append(len(times) - 1)
    # The causal encoder's prefix includes scene context. Stop before the next unseen shot.
    lengths = tuple(next((int(r[2]) for r in shots if r[0] >= times[i]), prompt) for i in selected)
    if not lengths or min(lengths) < 1:
        raise ValueError("missing text for a selected chunk")
    return SegmentSpec(
        video_ends=tuple(edges[i][0] for i in selected),
        audio_ends=tuple(edges[i][1] for i in selected),
        text_lengths=lengths,
        has_anchor=False,
    ), duration


def select_window(data, meta, epoch, config, empty_length=0):
    video, audio, text = data["video"], data["audio"], data["text"]
    if (
        video.shape[0] != 48
        or audio.shape[1] != 64
        or text.shape[1] != 5120
        or not 0 < meta["prompt_tokens"] <= len(text)
    ):
        raise ValueError("expected native MAGI-2 latent channels and text length")
    spec, duration = plan_clip_chunks(video.shape, len(audio), meta, config["data"]["chunking"])
    sp = config["distributed"]["sequence_parallel_size"]
    req = Magi2WindowRequest(
        config["data"]["seed"],
        meta["source_sha256"],
        epoch,
        config["train"]["sequence_packing"]["max_tokens_per_rank"] * sp,
        "stage1",
        "upgraded_df",
        (1, 1, 1),
    )

    def text_cost(first, index):
        current = max(empty_length, spec.text_lengths[index])
        return (
            current if index == first else current - max(empty_length, spec.text_lengths[index - 1])
        )

    start, stop = req.choose(
        spec,
        *video.shape[-2:],
        starts=range(len(spec.video_ends)),
        prompt_length=text_cost,
    )
    return spec, duration, start, stop


def _coords(t, h, w, device, axis):
    time = t[:, None].expand(-1, h * w).reshape(-1)
    index = torch.arange(len(time), device=device)
    result = torch.ones((len(time), 10), device=device)
    result[:, 0] = axis
    result[:, 1] = time * 5.0
    result[:, 2] = (index // w) % h
    result[:, 3] = index % w
    result[:, 4:7] = result[:, 7:] = result.new_tensor([len(t), h, w])
    return result


@dataclass
class Batch:
    x: torch.Tensor
    mod: torch.Tensor
    time: torch.Tensor
    coords: torch.Tensor
    text: torch.Tensor
    target: torch.Tensor
    sigma: torch.Tensor
    ends: list[int]
    history: int
    start: int
    text_sizes: list[int]


def prepare(data, meta, epoch, config, seed, empty=None, *, empty_length=0):
    """Use the same absolute media positions, noise and target split on all sequence ranks."""
    video, audio, text = data["video"], data["audio"], data["text"]
    _, frames, h, w = video.shape
    if empty is not None:
        if empty.ndim != 2 or empty.shape[1] != text.shape[1] or not len(empty):
            raise ValueError("invalid empty condition")
        empty_length = len(empty)
    spec, duration, start, stop = select_window(data, meta, epoch, config, empty_length)
    device = video.device
    train = config["train"]
    gen = torch.Generator(device=device).manual_seed(seed)
    history = int(torch.randint(0, stop - start, (), generator=gen, device=device))
    vt = torch.arange(frames, device=device, dtype=torch.float32)
    vt[1:] = (vt[1:] - 0.5) * (duration - 1 / VIDEO_FPS) / max(1, frames - 1) + 1 / VIDEO_FPS
    at = (torch.arange(len(audio), device=device) + 0.5) * duration / len(audio)
    parts, coords, mods, prompts, sigmas, ends = [], [], [], [], [], []
    total = 0
    cursor = 0
    for i in range(start, stop):
        v0, a0 = (spec.video_ends[i - 1], spec.audio_ends[i - 1]) if i else (0, 0)
        v1, a1 = spec.video_ends[i], spec.audio_ends[i]
        # A caption prefix is a cumulative limit in the original prompt.
        # Causal attention already sees earlier text. Append each row once.
        prompt = text[cursor : spec.text_lengths[i]] if empty is None else empty[cursor:]
        u = (
            torch.rand((), generator=gen, device=device).clamp_min(torch.finfo(torch.float32).eps)
            if i - start >= history
            else torch.zeros((), device=device)
        )
        v = F.pad(video[:, v0:v1].flatten(1).T.float(), (0, 16))
        a = audio[a0:a1].float()
        p = len(prompt)
        parts.extend((v, a, v.new_zeros((p, 64))))
        prompts.append(prompt)
        n = len(v) + len(a) + p
        mods.append(
            torch.repeat_interleave(
                torch.arange(3, device=device),
                torch.tensor([len(v), len(a), p], device=device),
                output_size=n,
            )
        )
        sigmas.extend(
            (
                shift_sigma(u, train["video_timestep_shift"]).expand(len(v)),
                shift_sigma(u, train["audio_timestep_shift"]).expand(len(a)),
                v.new_zeros(p),
            )
        )
        text_coords = _coords(torch.zeros(p, device=device), 1, 1, device, 2)
        text_coords[:, 0] += cursor + torch.arange(p, device=device)
        cursor += p
        coords.extend(
            (_coords(vt[v0:v1], h, w, device, 0), _coords(at[a0:a1], 1, 1, device, 1), text_coords)
        )
        total += n
        ends.append(total)
    pad = (-total) % config["distributed"]["sequence_parallel_size"]
    clean = F.pad(torch.cat(parts), (0, 0, 0, pad))
    mod = F.pad(torch.cat(mods), (0, pad))
    sigma = F.pad(torch.cat(sigmas), (0, pad))
    # Draw noise only for media, so different prompt lengths leave the two branches aligned.
    noise = torch.zeros_like(clean)
    media = mod[:total] != 2
    noise[:total][media] = torch.randn((int(media.sum()), 64), device=device, generator=gen)
    noise[mod == 0, 48:] = 0
    x = clean.lerp(noise, sigma[:, None])
    freq = torch.exp(-math.log(10000) * torch.arange(32, device=device) / 32)
    angle = sigma[:, None] * 1000.0 * freq
    time = torch.cat((angle.cos(), angle.sin()), dim=1)
    positions = torch.cat(coords)
    positions = torch.cat((positions, positions[:1].expand(pad, -1)))
    # Native sampling integrates from sigma=1 to 0, hence the velocity points towards noise.
    return Batch(
        x,
        mod,
        time,
        positions,
        torch.cat(prompts),
        noise - clean,
        sigma,
        ends,
        history,
        start,
        [len(p) for p in prompts],
    )
