"""Online resumable sequence packing and token-budget profiling for Stage 0.5 and Stage 1/1.5 AV."""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from solar.backends.solar_video.modeling.geometry import (
    audio_latents_for_video,
    latent_frames_to_pixel_frames,
)
from solar.backends.solar_video.modeling.layout import (
    estimate_bidirectional_tokens,
    estimate_causal_tokens,
)
from solar.errors import DataContractError

from .contracts import PreencodedSample, sample_audio_steps, sample_latent_frames
from .index import IndexRow

SUPPORTED_PACKING_STRATEGIES = frozenset({"best_fit", "first_fit"})
SUPPORTED_OVERSIZE_POLICIES = frozenset({"error", "allow_single", "skip", "crop_chunks"})
DEFAULT_PACKING_BUFFER_SIZE = 128
DEFAULT_MAX_SAMPLES_PER_PACK = 32


@dataclass(frozen=True)
class SequencePackingConfig:
    """Configuration parameters for online variable-length sequence packing."""

    enabled: bool = False
    max_tokens_per_rank: int = 50176
    strategy: str = "best_fit"
    pad_to_max_tokens: bool = False
    packing_buffer_size: int = DEFAULT_PACKING_BUFFER_SIZE
    max_samples_per_pack: int = DEFAULT_MAX_SAMPLES_PER_PACK
    oversize_policy: str = "error"
    loss_reduction: str = "sample_mean"


@dataclass(frozen=True)
class PackedSampleBatch:
    """One variable-length packed Stage 0.5 / Stage 1 / Stage 1.5 micro-batch."""

    samples: tuple[PreencodedSample, ...]
    sample_tokens: tuple[int, ...]
    active_tokens: int
    token_budget: int
    pad_to_tokens: int | None = None
    sampled_chunks: tuple[int | None, ...] = ()

    @property
    def num_samples(self) -> int:
        return len(self.samples)

    @property
    def padded_tokens(self) -> int:
        return self.active_tokens if self.pad_to_tokens is None else int(self.pad_to_tokens)

    @property
    def budget_tokens(self) -> int:
        return int(self.token_budget)

    @property
    def budget_fill_ratio(self) -> float:
        denom = max(int(self.token_budget), 1)
        return float(self.active_tokens) / float(denom)

    @property
    def has_audio(self) -> bool:
        return any(s.has_audio for s in self.samples)

    @property
    def audio_sample_count(self) -> int:
        return sum(1 for s in self.samples if s.has_audio)

    @property
    def t2va_sample_count(self) -> int:
        return sum(1 for s in self.samples if not s.has_anchor)

    @property
    def target_video_tokens(self) -> int:
        total = 0
        for s in self.samples:
            if s.target_latents is not None:
                _, t, h, w = s.target_latents.shape
                total += int(t) * (int(h) // 2) * (int(w) // 2)
        return total

    @property
    def utilization(self) -> float:
        denom = max(self.padded_tokens, 1)
        return float(self.active_tokens) / float(denom)


def compute_sample_bidirectional_tokens(
    sample: PreencodedSample,
    *,
    latent_height: int,
    latent_width: int,
    default_latents: int = 47,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> int:
    """Compute the exact Stage 0.5 sequence token count of ``sample``."""

    num_text = int(sample.text_token_tags.numel())
    t_lat = sample_latent_frames(sample, default=default_latents)
    a_steps = sample_audio_steps(sample, default_latents=t_lat)
    return estimate_bidirectional_tokens(
        num_text,
        t_lat,
        latent_height,
        latent_width,
        a_steps,
        patch_size=patch_size,
        audio_channels=2,
        has_anchor=sample.has_anchor,
    )


def compute_sample_causal_tokens(
    sample: PreencodedSample,
    *,
    latent_height: int,
    latent_width: int,
    forcing_mode: str = "upgraded_df",
    sampled_chunk: int | None = None,
    default_latents: int = 47,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> int:
    """Compute the exact Stage 1 causal sequence token count of ``sample``."""

    num_text = int(sample.text_token_tags.numel())
    t_lat = sample_latent_frames(sample, default=default_latents)
    total_chunks = len(sample.segments.video_ends) if sample.segments else t_lat // 5
    if total_chunks < 1:
        raise DataContractError(
            f"Stage 1 sample {sample.sample_id!r} has {t_lat} video latents (< 5, 0 chunks)"
        )
    return estimate_causal_tokens(
        num_text,
        total_chunks,
        latent_height,
        latent_width,
        forcing_mode=forcing_mode,
        sampled_chunk=sampled_chunk,
        segments=sample.causal_segments(total_chunks),
        patch_size=patch_size,
    )


class PackedPreencodedStream:
    """Deterministic lookahead bin-packing stream over variable-length preencoded AV clips.

    Supports Best-Fit (default, minimizing tail fragmentation with earliest-index tie-breaking
    so buffered clips never starve) and First-Fit selection across Stage 0.5 bidirectional
    packing and Stage 1 / Stage 1.5 causal packing (``upgraded_df``, ``single_chunk_tf``,
    and ``parallel_tf``).
    """

    def __init__(
        self,
        base_stream: Any,
        *,
        token_budget: int,
        latent_height: int,
        latent_width: int,
        stage: str = "stage0p5",
        forcing_mode: str = "upgraded_df",
        seed: int = 42,
        dp_rank: int = 0,
        default_latents: int = 47,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        pad_to_max_tokens: bool = False,
        packing_buffer_size: int = DEFAULT_PACKING_BUFFER_SIZE,
        max_samples_per_pack: int = DEFAULT_MAX_SAMPLES_PER_PACK,
        oversize_policy: str = "error",
        strategy: str = "best_fit",
        resolution_budgets: tuple[int, ...] = (),
    ) -> None:
        if token_budget < 16:
            raise ValueError(f"token_budget must be >= 16, got {token_budget}")
        if packing_buffer_size < 1 or max_samples_per_pack < 1:
            raise ValueError("packing_buffer_size and max_samples_per_pack must be >= 1")
        if oversize_policy not in SUPPORTED_OVERSIZE_POLICIES:
            raise ValueError(f"invalid oversize_policy {oversize_policy!r}")
        norm_strategy = str(strategy).strip().lower()
        if norm_strategy not in SUPPORTED_PACKING_STRATEGIES:
            raise ValueError(
                f"invalid packing strategy {strategy!r}; expected one of "
                f"{sorted(SUPPORTED_PACKING_STRATEGIES)}"
            )
        if stage not in {"stage0p5", "stage1", "stage1p5"}:
            raise ValueError(
                f"PackedPreencodedStream supports stage0p5, stage1, and stage1p5, got {stage!r}"
            )

        if any(budget < 16 for budget in resolution_budgets):
            raise ValueError("resolution budgets must be >= 16")
        self.resolution_budgets = resolution_budgets
        self.base_stream = base_stream
        self.token_budget = int(token_budget)
        self.latent_height = int(latent_height)
        self.latent_width = int(latent_width)
        self.stage = stage
        self.forcing_mode = str(forcing_mode).strip().lower()
        self.default_latents = int(default_latents)
        self.patch_size = patch_size
        self.pad_to_max_tokens = bool(pad_to_max_tokens)
        self.packing_buffer_size = int(packing_buffer_size)
        self.max_samples_per_pack = int(max_samples_per_pack)
        self.oversize_policy = oversize_policy
        self.strategy = norm_strategy
        self.skipped_oversize = 0
        self.cropped_oversize = 0
        self._dp_rank = int(dp_rank)
        self._seed_base = int(seed) + 104729 * int(dp_rank)
        self._draw_counter = 0
        self._buffer: deque[tuple[dict[str, Any], PreencodedSample, int, int | None]] = deque()

    def _next_sampled_chunk(self, total_chunks: int) -> int | None:
        if self.stage not in {"stage1", "stage1p5"} or self.forcing_mode != "single_chunk_tf":
            return None
        rng = random.Random(self._seed_base + 7919 * self._draw_counter)
        self._draw_counter += 1
        return rng.randrange(total_chunks)

    def _budget(self, locator: Mapping[str, Any]) -> int:
        if self.resolution_budgets:
            return self.resolution_budgets[locator["resolution"]]
        return self.token_budget

    def _score_sample(self, sample: PreencodedSample, *, sampled_chunk: int | None) -> int:
        height, width = self.latent_height, self.latent_width
        if self.resolution_budgets:
            if sample.target_latents is None:
                raise DataContractError("Training across resolutions requires target_latents")
            height, width = sample.target_latents.shape[-2:]
        if self.stage == "stage0p5":
            return compute_sample_bidirectional_tokens(
                sample,
                latent_height=height,
                latent_width=width,
                default_latents=self.default_latents,
                patch_size=self.patch_size,
            )
        return compute_sample_causal_tokens(
            sample,
            latent_height=height,
            latent_width=width,
            forcing_mode=self.forcing_mode,
            sampled_chunk=sampled_chunk,
            default_latents=self.default_latents,
            patch_size=self.patch_size,
        )

    def _crop_sample_to_chunks(self, sample: PreencodedSample, chunks: int) -> PreencodedSample:
        if sample.segments is not None:
            spec = sample.segments.prefix(chunks)
            new_v_lat, new_a_steps = spec.video_ends[-1], spec.audio_ends[-1]
            keep = sum(spec.text_lengths) if spec.text_lengths else sample.text_token_tags.numel()
            prompt = sample.prompt_embeds[:keep]
            tags = sample.text_token_tags[:keep]
            sample = replace(
                sample,
                segments=spec,
                prompt_embeds=prompt,
                text_token_tags=tags,
                i2va_embeds=prompt if sample.has_anchor else None,
                i2va_tags=tags if sample.has_anchor else None,
                t2va_embeds=None if sample.has_anchor else prompt,
                t2va_tags=None if sample.has_anchor else tags,
            )
        else:
            new_v_lat = 5 * int(chunks) + 2
            new_a_steps = audio_latents_for_video(latent_frames_to_pixel_frames(new_v_lat))
        new_target = (
            sample.target_latents[:, :new_v_lat].contiguous()
            if sample.target_latents is not None
            else None
        )
        new_audio = (
            sample.audio_latents[..., :new_a_steps].contiguous()
            if sample.audio_latents is not None
            else None
        )
        new_valid = (
            sample.audio_valid_fraction[:new_a_steps].contiguous()
            if sample.audio_valid_fraction is not None
            else None
        )
        return replace(
            sample,
            target_latents=new_target,
            audio_latents=new_audio,
            audio_valid_fraction=new_valid,
        )

    def _maybe_crop_sample(
        self,
        sample: PreencodedSample,
        *,
        tokens: int,
        budget: int,
        sampled_chunk: int | None,
    ) -> tuple[PreencodedSample, int, int | None, int | None]:
        if (
            self.oversize_policy != "crop_chunks"
            or tokens <= budget
            or sample.target_latents is None
        ):
            return sample, tokens, sampled_chunk, None

        if sample.segments is not None:
            upper = len(sample.segments.video_ends) if sampled_chunk is None else sampled_chunk + 1
            for k in range(upper - 1, 0, -1):
                candidate = self._crop_sample_to_chunks(sample, k)
                chosen = None if sampled_chunk is None else k - 1
                cost = self._score_sample(candidate, sampled_chunk=chosen)
                if cost <= budget:
                    return candidate, cost, chosen, k
            return sample, tokens, sampled_chunk, None
        t_lat = int(sample.target_latents.shape[1])
        num_text = int(sample.text_token_tags.numel())
        if self.stage == "stage0p5":
            cur_chunks = max((t_lat - 2) // 5, 0)
            for k in range(cur_chunks - 1, -1, -1):
                cand_lat = 5 * k + 2
                cand_aud = audio_latents_for_video(latent_frames_to_pixel_frames(cand_lat))
                cand_tok = estimate_bidirectional_tokens(
                    num_text,
                    cand_lat,
                    self.latent_height,
                    self.latent_width,
                    cand_aud,
                    patch_size=self.patch_size,
                    audio_channels=2,
                    has_anchor=sample.has_anchor,
                )
                if cand_tok <= budget:
                    return (
                        self._crop_sample_to_chunks(sample, k),
                        cand_tok,
                        sampled_chunk,
                        k,
                    )
            return sample, tokens, sampled_chunk, None

        cur_chunks = t_lat // 5
        upper = (
            (int(sampled_chunk) + 1)
            if (self.forcing_mode == "single_chunk_tf" and sampled_chunk is not None)
            else cur_chunks
        )
        for k in range(min(cur_chunks, upper) - 1, 0, -1):
            cand_chk = (k - 1) if self.forcing_mode == "single_chunk_tf" else sampled_chunk
            cand_tok = estimate_causal_tokens(
                num_text,
                k,
                self.latent_height,
                self.latent_width,
                forcing_mode=self.forcing_mode,
                sampled_chunk=cand_chk,
                segments=sample.causal_segments(k),
                patch_size=self.patch_size,
            )
            if cand_tok <= budget:
                return (
                    self._crop_sample_to_chunks(sample, k),
                    cand_tok,
                    cand_chk,
                    k,
                )
        return sample, tokens, sampled_chunk, None

    def _refill(self) -> None:
        while len(self._buffer) < self.packing_buffer_size:
            locator, sample = self.base_stream.next_with_locator()
            t_lat = sample_latent_frames(sample, default=self.default_latents)
            total_chunks = (
                len(sample.segments.video_ends) if sample.segments else max(t_lat // 5, 1)
            )
            sampled_chunk = self._next_sampled_chunk(total_chunks)
            tokens = self._score_sample(sample, sampled_chunk=sampled_chunk)
            sample, tokens, sampled_chunk, cropped_k = self._maybe_crop_sample(
                sample, tokens=tokens, sampled_chunk=sampled_chunk, budget=self._budget(locator)
            )
            if cropped_k is not None:
                self.cropped_oversize += 1
            loc_copy = dict(locator)
            loc_copy["cond_mode"] = sample.cond_mode
            if sampled_chunk is not None:
                loc_copy["sampled_chunk"] = int(sampled_chunk)
            if cropped_k is not None:
                loc_copy["cropped_chunks"] = int(cropped_k)
            self._buffer.append((loc_copy, sample, tokens, sampled_chunk))

    def next(self) -> PackedSampleBatch:
        while True:
            self._refill()
            head_loc, head_sample, head_tokens, head_chunk = self._buffer.popleft()

            budget = self._budget(head_loc)
            resolution = head_loc.get("resolution")
            if head_tokens > budget:
                if self.oversize_policy in {"error", "crop_chunks"}:
                    raise DataContractError(
                        f"sample {head_sample.sample_id!r} requires {head_tokens} tokens, "
                        f"which exceeds packed sequence budget {budget}. "
                        "Increase train.sequence_packing.max_tokens_per_rank or set "
                        "oversize_policy='allow_single'/'skip'/'crop_chunks'."
                    )
                if self.oversize_policy == "skip":
                    self.skipped_oversize += 1
                    continue
                return PackedSampleBatch(
                    samples=(head_sample,),
                    sample_tokens=(head_tokens,),
                    active_tokens=head_tokens,
                    token_budget=budget,
                    pad_to_tokens=None,
                    sampled_chunks=(head_chunk,),
                )

            chosen_samples = [head_sample]
            chosen_tokens = [head_tokens]
            chosen_chunks = [head_chunk]
            used = head_tokens

            if len(chosen_samples) < self.max_samples_per_pack and used < budget:
                if self.strategy == "best_fit":
                    candidates = list(self._buffer)
                    while (
                        candidates
                        and len(chosen_samples) < self.max_samples_per_pack
                        and used < budget
                    ):
                        remaining_budget = budget - used
                        best_idx = -1
                        best_tokens = -1
                        for idx, cand in enumerate(candidates):
                            if cand[0].get("resolution") != resolution:
                                continue
                            c_tokens = cand[2]
                            if c_tokens <= remaining_budget and c_tokens > best_tokens:
                                best_idx = idx
                                best_tokens = c_tokens
                                if best_tokens == remaining_budget:
                                    break
                        if best_idx < 0:
                            break
                        _c_loc, c_sample, c_tokens, c_chunk = candidates.pop(best_idx)
                        chosen_samples.append(c_sample)
                        chosen_tokens.append(c_tokens)
                        chosen_chunks.append(c_chunk)
                        used += c_tokens
                    self._buffer = deque(candidates)
                else:
                    remaining: deque[tuple[dict[str, Any], PreencodedSample, int, int | None]] = (
                        deque()
                    )
                    while self._buffer:
                        cand = self._buffer.popleft()
                        _c_loc, c_sample, c_tokens, c_chunk = cand
                        if (
                            len(chosen_samples) < self.max_samples_per_pack
                            and _c_loc.get("resolution") == resolution
                            and used + c_tokens <= budget
                        ):
                            chosen_samples.append(c_sample)
                            chosen_tokens.append(c_tokens)
                            chosen_chunks.append(c_chunk)
                            used += c_tokens
                        else:
                            remaining.append(cand)
                    self._buffer = remaining

            return PackedSampleBatch(
                samples=tuple(chosen_samples),
                sample_tokens=tuple(chosen_tokens),
                active_tokens=used,
                token_budget=budget,
                pad_to_tokens=budget if self.pad_to_max_tokens else None,
                sampled_chunks=tuple(chosen_chunks),
            )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema": "solar_video.packed-stream.v1",
            "dp_rank": self._dp_rank,
            "base": self.base_stream.state_dict(),
            "buffer": [dict(loc) for loc, _sample, _tok, _chk in self._buffer],
            "skipped_oversize": self.skipped_oversize,
            "cropped_oversize": self.cropped_oversize,
            "draw_counter": self._draw_counter,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("schema") != "solar_video.packed-stream.v1":
            raise DataContractError(f"unsupported packed stream schema: {state.get('schema')!r}")
        base_state = state["base"]
        self.base_stream.load_state_dict(base_state)
        self.skipped_oversize = int(state.get("skipped_oversize", 0))
        self.cropped_oversize = int(state.get("cropped_oversize", 0))
        self._draw_counter = int(state.get("draw_counter", 0))
        self._buffer.clear()

        saved_dp = state.get(
            "dp_rank",
            base_state.get("dp_rank") if isinstance(base_state, Mapping) else None,
        )
        saved_dp_world = (
            base_state.get("dp_world_size") if isinstance(base_state, Mapping) else None
        )
        cur_dp_world = getattr(
            getattr(getattr(self.base_stream, "sampler", None), "identity", None),
            "dp_world_size",
            None,
        )
        same_dp = (saved_dp is None or int(saved_dp) == self._dp_rank) and (
            saved_dp_world is None
            or cur_dp_world is None
            or int(saved_dp_world) == int(cur_dp_world)
        )
        if not same_dp:
            return

        for loc in state.get("buffer", []):
            loc_dict = dict(loc)
            sample = self.base_stream.read_from_locator(loc_dict)
            loc_dict["cond_mode"] = sample.cond_mode
            s_chk = (
                int(loc_dict["sampled_chunk"])
                if loc_dict.get("sampled_chunk") is not None
                else None
            )
            if loc_dict.get("cropped_chunks") is not None:
                sample = self._crop_sample_to_chunks(sample, int(loc_dict["cropped_chunks"]))
            tok = self._score_sample(sample, sampled_chunk=s_chk)
            sample, tok, s_chk, cropped_k = self._maybe_crop_sample(
                sample, tokens=tok, sampled_chunk=s_chk, budget=self._budget(loc_dict)
            )
            if cropped_k is not None:
                loc_dict["cropped_chunks"] = int(cropped_k)
            self._buffer.append((loc_dict, sample, tok, s_chk))

    def consume_wait_time(self) -> float:
        fn = getattr(self.base_stream, "consume_wait_time", None)
        return float(fn()) if callable(fn) else 0.0

    def prefetch_stats(self) -> dict[str, Any]:
        fn = getattr(self.base_stream, "prefetch_stats", None)
        return dict(fn()) if callable(fn) else {}

    def close(self) -> None:
        self._buffer.clear()
        self.base_stream.close()

    def __iter__(self) -> Iterator[PackedSampleBatch]:
        while True:
            yield self.next()


def simulate_index_packing(
    rows: Sequence[IndexRow],
    *,
    max_tokens_per_rank: int,
    sp_size: int = 1,
    stage: str = "stage0p5",
    forcing_mode: str = "upgraded_df",
    latent_height: int = 48,
    latent_width: int = 84,
    default_encoded_latents: int = 47,
    default_prompt_tokens: int = 1024,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    packing_buffer_size: int = DEFAULT_PACKING_BUFFER_SIZE,
    max_samples_per_pack: int = DEFAULT_MAX_SAMPLES_PER_PACK,
    strategy: str = "best_fit",
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate per-sample token distribution and packing utilization from index metadata."""

    if max_tokens_per_rank < 16 or sp_size < 1:
        raise ValueError("max_tokens_per_rank >= 16 and sp_size >= 1 required")
    if packing_buffer_size < 1 or max_samples_per_pack < 1:
        raise ValueError("packing_buffer_size >= 1 and max_samples_per_pack >= 1 required")
    if stage not in {"stage0p5", "stage1", "stage1p5"}:
        raise ValueError(f"stage must be 'stage0p5', 'stage1', or 'stage1p5', got {stage!r}")
    norm_strategy = str(strategy).strip().lower()
    if norm_strategy not in SUPPORTED_PACKING_STRATEGIES:
        raise ValueError(
            f"strategy must be one of {sorted(SUPPORTED_PACKING_STRATEGIES)}, got {strategy!r}"
        )
    budget = int(max_tokens_per_rank) * int(sp_size)
    rng = random.Random(seed)
    lengths: list[int] = []
    for row in rows:
        t_lat = (
            int(row.encoded_latents)
            if row.encoded_latents is not None
            else int(default_encoded_latents)
        )
        p_tok = (
            int(row.prompt_tokens) if row.prompt_tokens is not None else int(default_prompt_tokens)
        )
        if stage == "stage0p5":
            a_steps = (
                int(row.audio_steps)
                if row.audio_steps is not None
                else audio_latents_for_video(latent_frames_to_pixel_frames(t_lat))
            )
            lengths.append(
                estimate_bidirectional_tokens(
                    p_tok,
                    t_lat,
                    latent_height,
                    latent_width,
                    a_steps,
                    patch_size=patch_size,
                )
            )
        else:
            c_tot = max(t_lat // 5, 1)
            s_chk = rng.randrange(c_tot) if forcing_mode == "single_chunk_tf" else None
            lengths.append(
                estimate_causal_tokens(
                    p_tok,
                    c_tot,
                    latent_height,
                    latent_width,
                    forcing_mode=forcing_mode,
                    sampled_chunk=s_chk,
                    patch_size=patch_size,
                )
            )

    sorted_lens = sorted(lengths)
    n = len(sorted_lens)
    oversize = sum(1 for x in lengths if x > budget)
    fitting_iter = iter(x for x in lengths if x <= budget)

    packs: list[tuple[int, int]] = []
    buf: deque[int] = deque()

    def _refill_sim() -> None:
        while len(buf) < packing_buffer_size:
            nxt = next(fitting_iter, None)
            if nxt is None:
                break
            buf.append(nxt)

    while True:
        _refill_sim()
        if not buf:
            break
        used = buf.popleft()
        count = 1
        if count < max_samples_per_pack and used < budget and buf:
            if norm_strategy == "best_fit":
                candidates = list(buf)
                while candidates and count < max_samples_per_pack and used < budget:
                    rem = budget - used
                    best_idx = -1
                    best_tok = -1
                    for idx, cand in enumerate(candidates):
                        if cand <= rem and cand > best_tok:
                            best_idx = idx
                            best_tok = cand
                            if best_tok == rem:
                                break
                    if best_idx < 0:
                        break
                    used += candidates.pop(best_idx)
                    count += 1
                buf = deque(candidates)
            else:
                leftover: deque[int] = deque()
                while buf:
                    cand = buf.popleft()
                    if count < max_samples_per_pack and used + cand <= budget:
                        used += cand
                        count += 1
                    else:
                        leftover.append(cand)
                buf = leftover
        packs.append((count, used))

    mean_util = sum(used / budget for _cnt, used in packs) / len(packs) if packs else 0.0
    mean_samples = sum(cnt for cnt, _used in packs) / len(packs) if packs else 0.0

    def _pct(p: float) -> int:
        if n == 0:
            return 0
        idx = min(max(round((n - 1) * p), 0), n - 1)
        return sorted_lens[idx]

    return {
        "stage": stage,
        "forcing_mode": forcing_mode if stage in {"stage1", "stage1p5"} else "bidirectional",
        "strategy": norm_strategy,
        "packing_buffer_size": int(packing_buffer_size),
        "max_samples_per_pack": int(max_samples_per_pack),
        "max_tokens_per_rank": int(max_tokens_per_rank),
        "sp_size": int(sp_size),
        "sequence_token_budget": budget,
        "total_samples": n,
        "oversize_samples": oversize,
        "sample_tokens_min": sorted_lens[0] if n else 0,
        "sample_tokens_p50": _pct(0.50),
        "sample_tokens_p95": _pct(0.95),
        "sample_tokens_max": sorted_lens[-1] if n else 0,
        "estimated_packs": len(packs),
        "mean_samples_per_pack": round(mean_samples, 3),
        "mean_token_utilization": round(mean_util, 4),
        "mean_budget_fill_ratio": round(mean_util, 4),
    }


__all__ = [
    "DEFAULT_MAX_SAMPLES_PER_PACK",
    "DEFAULT_PACKING_BUFFER_SIZE",
    "SUPPORTED_PACKING_STRATEGIES",
    "PackedPreencodedStream",
    "PackedSampleBatch",
    "SequencePackingConfig",
    "compute_sample_bidirectional_tokens",
    "compute_sample_causal_tokens",
    "simulate_index_packing",
]
