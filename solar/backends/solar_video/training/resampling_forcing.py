"""Stage 1.5 Resampling Forcing: online self-resampling with dynamic KV-cache sub-documents.

Corrupts clean history chunks ``0 .. num_history_chunks - 1`` along MiniMax-H3's coupled
``(video_timestep_shift, audio_timestep_shift)`` trajectory and autoregressively denoises
them online under ``torch.no_grad()`` before running the differentiable causal forward pass.

Supports all three causal training modes (``upgraded_df``, ``single_chunk_tf``, ``parallel_tf``)
and horizontally step-packed multi-video KV-cache resampling for variable-length Sequence Packing.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from solar.backends.solar_video.modeling.flow import shift_sigma
from solar.backends.solar_video.modeling.geometry import audio_edge
from solar.backends.solar_video.modeling.layout import (
    build_bidirectional_layout,
    patchify_video,
    unpatchify_video,
)
from solar.backends.solar_video.modeling.segmented_attention import (
    ChunkKVCache,
    SegmentPlan,
    SegmentRouting,
)
from solar.errors import ConfigurationError

_SAMPLE_CACHE_STRIDE = 65536

_ALLOWED_RF_KEYS = frozenset(
    {
        "enabled",
        "logit_mean",
        "logit_std",
        "timestep_shift",
        "num_steps",
        "timestep_mode",
        "resampling_prob",
        "min_sigma",
        "max_sigma",
        "kv_cache",
        "history_routing",
    }
)


@dataclass(frozen=True)
class ResamplingForcingConfig:
    """Validated Stage 1.5 Resampling Forcing configuration."""

    enabled: bool
    logit_mean: float = 0.0
    logit_std: float = 1.0
    timestep_shift: float = 0.6
    num_steps: int = 1
    timestep_mode: str = "per_video"
    resampling_prob: float = 1.0
    min_sigma: float = 0.02
    max_sigma: float = 0.98
    kv_cache: bool = True
    history_routing_enabled: bool = False
    history_routing_top_k: int = 5

    @property
    def active_routing_top_k(self) -> int | None:
        return self.history_routing_top_k if self.history_routing_enabled else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "logit_mean": self.logit_mean,
            "logit_std": self.logit_std,
            "timestep_shift": self.timestep_shift,
            "num_steps": self.num_steps,
            "timestep_mode": self.timestep_mode,
            "resampling_prob": self.resampling_prob,
            "min_sigma": self.min_sigma,
            "max_sigma": self.max_sigma,
            "kv_cache": self.kv_cache,
            "history_routing": {
                "enabled": self.history_routing_enabled,
                "top_k": self.history_routing_top_k,
            },
        }


def parse_resampling_forcing_config(
    raw: Mapping[str, Any] | ResamplingForcingConfig | None,
    *,
    require_enabled: bool = False,
) -> ResamplingForcingConfig | None:
    if raw is None:
        if require_enabled:
            raise ConfigurationError("train.resampling_forcing is required for stage1p5")
        return None
    if isinstance(raw, ResamplingForcingConfig):
        if require_enabled and not raw.enabled:
            raise ConfigurationError("train.resampling_forcing.enabled must be true for stage1p5")
        return raw
    if not isinstance(raw, Mapping):
        raise ConfigurationError("train.resampling_forcing must be a mapping")
    unknown = set(raw) - _ALLOWED_RF_KEYS
    if unknown:
        raise ConfigurationError(f"unknown train.resampling_forcing keys: {sorted(unknown)}")

    enabled = raw.get("enabled")
    if not isinstance(enabled, bool):
        raise ConfigurationError("train.resampling_forcing.enabled must be a boolean")
    if require_enabled and not enabled:
        raise ConfigurationError("train.resampling_forcing.enabled must be true for stage1p5")

    logit_mean = float(raw.get("logit_mean", 0.0))
    logit_std = float(raw.get("logit_std", 1.0))
    timestep_shift = float(raw.get("timestep_shift", 0.6))
    num_steps = int(raw.get("num_steps", 1))
    mode = str(raw.get("timestep_mode", "per_video")).strip().lower()
    prob = float(raw.get("resampling_prob", 1.0))
    min_s = float(raw.get("min_sigma", 0.02))
    max_s = float(raw.get("max_sigma", 0.98))
    kv_cache = bool(raw.get("kv_cache", True))

    if logit_std <= 0 or timestep_shift <= 0 or not (1 <= num_steps <= 30):
        raise ConfigurationError(
            "invalid resampling_forcing logit_std / timestep_shift / num_steps"
        )
    if mode not in {"per_video", "per_chunk"}:
        raise ConfigurationError(
            "resampling_forcing.timestep_mode must be 'per_video' or 'per_chunk'"
        )
    if not (0.0 <= prob <= 1.0) or not (0.0 < min_s < max_s < 1.0):
        raise ConfigurationError("invalid resampling_forcing resampling_prob or sigma bounds")

    routing_raw = raw.get("history_routing") or {}
    if not isinstance(routing_raw, Mapping):
        raise ConfigurationError("resampling_forcing.history_routing must be a mapping")
    routing_enabled = bool(routing_raw.get("enabled", False))
    routing_top_k = int(routing_raw.get("top_k", 5))
    if routing_top_k < 1:
        raise ConfigurationError("resampling_forcing.history_routing.top_k must be >= 1")

    return ResamplingForcingConfig(
        enabled=enabled,
        logit_mean=logit_mean,
        logit_std=logit_std,
        timestep_shift=timestep_shift,
        num_steps=num_steps,
        timestep_mode=mode,
        resampling_prob=prob,
        min_sigma=min_s,
        max_sigma=max_s,
        kv_cache=kv_cache,
        history_routing_enabled=routing_enabled,
        history_routing_top_k=routing_top_k,
    )


def sample_resampling_trajectory(
    num_history_chunks: int,
    *,
    cfg: ResamplingForcingConfig,
    video_shift: float,
    audio_shift: float,
    device: Any,
    generator: Any = None,
) -> tuple[Any, Any]:
    """Sample coupled ``[num_history_chunks, num_steps + 1]`` descending video & audio sigmas."""

    import torch

    draws = 1 if cfg.timestep_mode == "per_video" else num_history_chunks
    normal = torch.randn((draws,), device=device, dtype=torch.float32, generator=generator)
    u = torch.sigmoid(cfg.logit_mean + cfg.logit_std * normal)
    u_shifted = shift_sigma(u, cfg.timestep_shift).clamp(cfg.min_sigma, cfg.max_sigma)
    if draws == 1:
        u_shifted = u_shifted.expand(num_history_chunks)

    grid = torch.linspace(1.0, 0.0, cfg.num_steps + 1, device=device, dtype=torch.float32)
    base_grid = u_shifted.unsqueeze(1) * grid.unsqueeze(0)
    v_sigmas = torch.cat(
        (shift_sigma(base_grid[:, :-1], video_shift), torch.zeros_like(base_grid[:, -1:])), dim=1
    )
    a_sigmas = torch.cat(
        (shift_sigma(base_grid[:, :-1], audio_shift), torch.zeros_like(base_grid[:, -1:])), dim=1
    )
    return v_sigmas, a_sigmas


@dataclass(frozen=True)
class SampleResamplingDraw:
    """Deterministic per-sample RNG draw for Stage 1.5 Resampling Forcing."""

    prob_accepted: bool
    num_history_chunks: int
    video_sigmas: Any = None
    audio_sigmas: Any = None
    v_eps: Any = None
    a_eps: Any = None

    @property
    def active(self) -> bool:
        return self.prob_accepted and self.num_history_chunks >= 1


def draw_resampling_noise(
    core: Any,
    *,
    cfg: ResamplingForcingConfig,
    num_history_chunks: int,
    video_channels: int,
    generator: Any = None,
) -> SampleResamplingDraw:
    """Draw deterministic per-sample resampling random variables prior to ``no_grad`` rollout."""

    import torch

    from solar.backends.solar_video.distributed.sp import (
        broadcast_sp_tensor,
        is_sequence_parallel_enabled,
    )

    hist_chunks = max(int(num_history_chunks), 0)
    if not cfg.enabled:
        return SampleResamplingDraw(prob_accepted=False, num_history_chunks=hist_chunks)

    draw = torch.rand((), device=core.device, dtype=torch.float32, generator=generator)
    if is_sequence_parallel_enabled():
        broadcast_sp_tensor(draw)
    accepted = float(draw.item()) < cfg.resampling_prob
    if not accepted or hist_chunks < 1:
        return SampleResamplingDraw(prob_accepted=accepted, num_history_chunks=hist_chunks)

    video_sigmas, audio_sigmas = sample_resampling_trajectory(
        hist_chunks,
        cfg=cfg,
        video_shift=core.video_timestep_shift,
        audio_shift=core.audio_timestep_shift,
        device=core.device,
        generator=generator,
    )
    hist_v_frames = 5 * hist_chunks
    hist_a_steps = audio_edge(hist_chunks)
    v_eps = core._noise(
        (1, int(video_channels), hist_v_frames, core.latent_height, core.latent_width), generator
    )
    a_eps = core._noise((1, 2, hist_a_steps, 32), generator)
    if is_sequence_parallel_enabled():
        broadcast_sp_tensor(video_sigmas)
        broadcast_sp_tensor(audio_sigmas)

    return SampleResamplingDraw(
        prob_accepted=True,
        num_history_chunks=hist_chunks,
        video_sigmas=video_sigmas,
        audio_sigmas=audio_sigmas,
        v_eps=v_eps,
        a_eps=a_eps,
    )


@dataclass(frozen=True)
class SubDocumentSpec:
    """Compact sub-document layout for ``denoise(noisy_0)`` or ``commit(clean_{k-1}) + denoise``."""

    positions: Any
    tags: Any
    video_indices: Any
    audio_indices: Any
    text_indices: Any
    condition_video_rows: int
    clean_video_rows: int
    clean_audio_rows: int
    noisy_audio_steps: int
    segments: tuple[
        tuple[int, int, tuple[tuple[int, int], ...], tuple[int, ...], int | None],
        ...,
    ]
    routed_history: tuple[tuple[int, SegmentRouting], ...] = ()

    def plan_with_cache(self, cache: ChunkKVCache) -> SegmentPlan:
        return SegmentPlan(
            segments=self.segments,
            sequence_length=len(self.tags),
            cache=cache,
            routed_history=self.routed_history,
        )

    def to(self, device: Any) -> SubDocumentSpec:
        import torch

        return SubDocumentSpec(
            positions=torch.as_tensor(self.positions, device=device),
            tags=torch.as_tensor(self.tags, device=device, dtype=torch.long),
            video_indices=torch.as_tensor(self.video_indices, device=device, dtype=torch.long),
            audio_indices=torch.as_tensor(self.audio_indices, device=device, dtype=torch.long),
            text_indices=torch.as_tensor(self.text_indices, device=device, dtype=torch.long),
            condition_video_rows=self.condition_video_rows,
            clean_video_rows=self.clean_video_rows,
            clean_audio_rows=self.clean_audio_rows,
            noisy_audio_steps=self.noisy_audio_steps,
            segments=self.segments,
            routed_history=self.routed_history,
        )


class ResamplingDocBank:
    """Cached sub-documents across history chunks ``0 .. num_history_chunks - 1``."""

    def __init__(
        self,
        tags_tuple: tuple[int, ...],
        *,
        num_history_chunks: int,
        height: int,
        width: int,
        max_prior_clean_chunks: int,
        routing_top_k: int | None,
        patch_size: tuple[int, int, int],
        device: Any,
    ) -> None:
        self.device = device
        max_chunks = max(1, int(num_history_chunks))
        base = build_bidirectional_layout(
            np.asarray(tags_tuple, dtype=np.int64),
            5 * max_chunks,
            height,
            width,
            audio_edge(max_chunks),
            patch_size=patch_size,
        )
        rp = base.rows_per_video_frame
        cond_origin = np.concatenate((base.text_indices, base.condition_video_indices))
        n_text = len(base.text_indices)
        n_cond_v = base.num_condition_video_rows
        cond_len = len(cond_origin)
        native_audio = base.audio_indices.reshape(2, audio_edge(max_chunks))

        def _chunk_origin(k: int) -> tuple[np.ndarray, np.ndarray]:
            v_o = base.noisy_video_indices[5 * k * rp : 5 * (k + 1) * rp]
            a_o = native_audio[:, audio_edge(k) : audio_edge(k + 1)].reshape(-1)
            return v_o, a_o

        c0_v, c0_a = _chunk_origin(0)
        c0_origin = np.concatenate((cond_origin, c0_v, c0_a))
        c0_total = cond_len + len(c0_v) + len(c0_a)
        self._chunk0_segments = (
            (0, cond_len, ((0, cond_len),), (), None),
            (cond_len, c0_total, ((0, c0_total),), (), None),
        )
        self.chunk0_doc = SubDocumentSpec(
            positions=base.position_ids[c0_origin],
            tags=base.token_tags[c0_origin],
            video_indices=np.concatenate(
                (
                    np.arange(n_text, cond_len, dtype=np.int64),
                    np.arange(cond_len, cond_len + len(c0_v), dtype=np.int64),
                )
            ),
            audio_indices=np.arange(cond_len + len(c0_v), c0_total, dtype=np.int64),
            text_indices=np.arange(0, n_text, dtype=np.int64),
            condition_video_rows=n_cond_v,
            clean_video_rows=0,
            clean_audio_rows=0,
            noisy_audio_steps=audio_edge(1) - audio_edge(0),
            segments=self._chunk0_segments,
            routed_history=(),
        ).to(device)

        self.fused_docs: dict[int, SubDocumentSpec] = {}
        self.refine_docs: dict[int, SubDocumentSpec] = {}

        for k in range(1, max_chunks):
            prev_v, prev_a = _chunk_origin(k - 1)
            cur_v, cur_a = _chunk_origin(k)
            prev_len = len(prev_v) + len(prev_a)
            cur_len = len(cur_v) + len(cur_a)
            a_steps = audio_edge(k + 1) - audio_edge(k)

            # Fused doc: [CONDITION | CLEAN_{k-1} | NOISY_k]
            f_origin = np.concatenate((cond_origin, prev_v, prev_a, cur_v, cur_a))
            f_prev_start = cond_len
            f_cur_start = cond_len + prev_len
            f_total = f_cur_start + cur_len

            prior_clean_cached = tuple(range(0, k - 1))
            noisy_first = max(0, k - max_prior_clean_chunks)
            if routing_top_k is not None and k > routing_top_k:
                noisy_cached: tuple[int, ...] = ()
                routed = (
                    (
                        2,
                        SegmentRouting(
                            top_k=routing_top_k,
                            candidate_spans=((f_prev_start, f_cur_start),),
                            candidate_cached=tuple(range(0, k - 1)),
                        ),
                    ),
                )
                noisy_spans = ((0, cond_len), (f_cur_start, f_total))
            else:
                noisy_cached = tuple(c for c in range(noisy_first, k - 1))
                routed = ()
                include_prev = (k - (k - 1)) <= max_prior_clean_chunks
                noisy_spans = (
                    ((0, f_total),) if include_prev else ((0, cond_len), (f_cur_start, f_total))
                )

            f_segments = (
                (0, cond_len, ((0, cond_len),), (), None),
                (
                    f_prev_start,
                    f_cur_start,
                    ((0, f_cur_start),),
                    prior_clean_cached,
                    k - 1,
                ),
                (f_cur_start, f_total, noisy_spans, noisy_cached, None),
            )
            f_video_idx = np.concatenate(
                (
                    np.arange(n_text, cond_len, dtype=np.int64),
                    np.arange(f_prev_start, f_prev_start + len(prev_v), dtype=np.int64),
                    np.arange(f_cur_start, f_cur_start + len(cur_v), dtype=np.int64),
                )
            )
            f_audio_idx = np.concatenate(
                (
                    np.arange(f_prev_start + len(prev_v), f_cur_start, dtype=np.int64),
                    np.arange(f_cur_start + len(cur_v), f_total, dtype=np.int64),
                )
            )
            self.fused_docs[k] = SubDocumentSpec(
                positions=base.position_ids[f_origin],
                tags=base.token_tags[f_origin],
                video_indices=f_video_idx,
                audio_indices=f_audio_idx,
                text_indices=np.arange(0, n_text, dtype=np.int64),
                condition_video_rows=n_cond_v,
                clean_video_rows=len(prev_v),
                clean_audio_rows=len(prev_a),
                noisy_audio_steps=a_steps,
                segments=f_segments,
                routed_history=routed,
            ).to(device)

            # Refine doc (num_steps > 1, step >= 1): [CONDITION | NOISY_k], reading 0..k-1 cached
            r_origin = np.concatenate((cond_origin, cur_v, cur_a))
            r_total = cond_len + cur_len
            if routing_top_k is not None and k > routing_top_k:
                r_cached: tuple[int, ...] = ()
                r_routed = (
                    (
                        1,
                        SegmentRouting(
                            top_k=routing_top_k,
                            candidate_spans=(),
                            candidate_cached=tuple(range(0, k)),
                        ),
                    ),
                )
            else:
                r_cached = tuple(range(noisy_first, k))
                r_routed = ()
            r_segments = (
                (0, cond_len, ((0, cond_len),), (), None),
                (cond_len, r_total, ((0, r_total),), r_cached, None),
            )
            self.refine_docs[k] = SubDocumentSpec(
                positions=base.position_ids[r_origin],
                tags=base.token_tags[r_origin],
                video_indices=np.concatenate(
                    (
                        np.arange(n_text, cond_len, dtype=np.int64),
                        np.arange(cond_len, cond_len + len(cur_v), dtype=np.int64),
                    )
                ),
                audio_indices=np.arange(cond_len + len(cur_v), r_total, dtype=np.int64),
                text_indices=np.arange(0, n_text, dtype=np.int64),
                condition_video_rows=n_cond_v,
                clean_video_rows=0,
                clean_audio_rows=0,
                noisy_audio_steps=a_steps,
                segments=r_segments,
                routed_history=r_routed,
            ).to(device)

    def chunk0_plan(self, cache: ChunkKVCache) -> SegmentPlan:
        seq_len = self._chunk0_segments[-1][1]
        return SegmentPlan(self._chunk0_segments, seq_len, cache=cache)


def _get_or_create_doc_bank(
    core: Any,
    inputs: Any,
    *,
    num_history_chunks: int,
    cfg: ResamplingForcingConfig,
    doc_bank_cache: OrderedDict[Any, ResamplingDocBank],
) -> ResamplingDocBank:
    max_chunks = max(10, int(num_history_chunks))
    eff_prior = (
        int(core.effective_training_prior_chunks(max_chunks))
        if hasattr(core, "effective_training_prior_chunks")
        else int(core.max_prior_clean_chunks)
    )
    tags_key = tuple(int(t) for t in inputs.tags.detach().cpu().tolist())
    bank_key = (
        tags_key,
        max_chunks,
        eff_prior,
        cfg.active_routing_top_k,
    )
    if bank_key not in doc_bank_cache:
        doc_bank_cache[bank_key] = ResamplingDocBank(
            tags_key,
            num_history_chunks=max_chunks,
            height=core.latent_height,
            width=core.latent_width,
            max_prior_clean_chunks=eff_prior,
            routing_top_k=cfg.active_routing_top_k,
            patch_size=core.patch_size,
            device=core.device,
        )
        while len(doc_bank_cache) > 16:
            doc_bank_cache.popitem(last=False)
    doc_bank_cache.move_to_end(bank_key)
    return doc_bank_cache[bank_key]


def _run_packed_subdocs(
    core: Any,
    step_items: Sequence[
        tuple[int, Any, SubDocumentSpec, tuple[Any, Any] | None, tuple[Any, Any], float, float]
    ],
    cache: ChunkKVCache,
) -> list[tuple[Any, Any]]:
    """Run one horizontally packed sub-document forward pass across active samples at ``(k, s)``."""

    import torch

    from solar.backends.solar_video.distributed.sp import is_sequence_parallel_enabled

    all_v: list[Any] = []
    all_a: list[Any] = []
    all_prompts: list[Any] = []
    text_seg_lens: list[int] = []
    all_positions: list[Any] = []
    all_tags: list[Any] = []
    all_video_idx: list[Any] = []
    all_audio_idx: list[Any] = []
    all_text_idx: list[Any] = []
    all_times: list[Any] = []
    all_segments: list[
        tuple[int, int, tuple[tuple[int, int], ...], tuple[int, ...], int | None]
    ] = []
    all_routed: list[tuple[int, SegmentRouting]] = []
    v_noisy_slices: list[slice] = []
    a_noisy_slices: list[slice] = []
    noisy_v_frames: list[int] = []
    noisy_a_steps: list[int] = []

    seq_offset = 0
    v_out_offset = 0
    a_out_offset = 0
    kna = float(core.keyframe_noise_augmentation)

    for sample_idx, inputs, doc, prev_clean, noisy, video_t, audio_t in step_items:
        cache_base = int(sample_idx) * _SAMPLE_CACHE_STRIDE
        v_parts = [inputs.anchor]
        a_parts = []
        if prev_clean is not None:
            v_parts.append(patchify_video(prev_clean[0], patch_size=core.patch_size))
            a_parts.append(prev_clean[1].flatten(1, 2))
        v_parts.append(patchify_video(noisy[0], patch_size=core.patch_size))
        a_parts.append(noisy[1].flatten(1, 2))

        all_v.append(torch.cat(v_parts, dim=1))
        all_a.append(torch.cat(a_parts, dim=1))
        all_prompts.append(inputs.prompt)
        text_seg_lens.append(int(inputs.prompt.shape[1]))

        doc_len = int(doc.tags.numel())
        times_item = torch.ones(doc_len, device=core.device, dtype=torch.float32)
        if doc.condition_video_rows > 0:
            times_item[doc.video_indices[: doc.condition_video_rows]] = kna
        times_item[doc.video_indices[doc.condition_video_rows + doc.clean_video_rows :]] = float(
            video_t
        )
        times_item[doc.audio_indices[doc.clean_audio_rows :]] = float(audio_t)
        all_times.append(times_item)

        all_positions.append(doc.positions)
        all_tags.append(doc.tags)
        all_video_idx.append(doc.video_indices + seq_offset)
        all_audio_idx.append(doc.audio_indices + seq_offset)
        all_text_idx.append(doc.text_indices + seq_offset)

        seg_base = len(all_segments)
        for s_start, s_stop, s_spans, s_cached, s_commit in doc.segments:
            shifted_spans = tuple((seq_offset + a, seq_offset + b) for a, b in s_spans)
            shifted_cached = tuple(cache_base + c for c in s_cached)
            shifted_commit = (cache_base + s_commit) if s_commit is not None else None
            all_segments.append(
                (
                    seq_offset + s_start,
                    seq_offset + s_stop,
                    shifted_spans,
                    shifted_cached,
                    shifted_commit,
                )
            )
        for local_seg_idx, routing in doc.routed_history:
            shifted_cand_spans = tuple(
                (seq_offset + a, seq_offset + b) for a, b in routing.candidate_spans
            )
            shifted_cand_cached = tuple(cache_base + c for c in routing.candidate_cached)
            all_routed.append(
                (
                    seg_base + local_seg_idx,
                    SegmentRouting(
                        top_k=routing.top_k,
                        candidate_spans=shifted_cand_spans,
                        candidate_cached=shifted_cand_cached,
                    ),
                )
            )

        n_v = int(doc.video_indices.numel())
        n_a = int(doc.audio_indices.numel())
        v_noisy_start = v_out_offset + doc.condition_video_rows + doc.clean_video_rows
        v_noisy_slices.append(slice(v_noisy_start, v_out_offset + n_v))
        a_noisy_slices.append(slice(a_out_offset + doc.clean_audio_rows, a_out_offset + n_a))
        noisy_v_frames.append(int(noisy[0].shape[2]))
        noisy_a_steps.append(doc.noisy_audio_steps)
        v_out_offset += n_v
        a_out_offset += n_a
        seq_offset += doc_len

    times_cat = all_times[0] if len(all_times) == 1 else torch.cat(all_times, dim=0)
    unique_t, t_indices = torch.unique(times_cat, sorted=True, return_inverse=True)
    plan = SegmentPlan(
        segments=tuple(all_segments),
        sequence_length=seq_offset,
        cache=cache,
        routed_history=tuple(all_routed),
    )

    vp, ap = core.model(
        hidden_states=all_v[0] if len(all_v) == 1 else torch.cat(all_v, dim=1),
        audio_hidden_states=all_a[0] if len(all_a) == 1 else torch.cat(all_a, dim=1),
        encoder_hidden_states=(
            all_prompts[0] if len(all_prompts) == 1 else torch.cat(all_prompts, dim=1)
        ),
        timestep=unique_t,
        timestep_indices=t_indices,
        position_ids=all_positions[0] if len(all_positions) == 1 else torch.cat(all_positions, 0),
        token_tags=all_tags[0] if len(all_tags) == 1 else torch.cat(all_tags, 0),
        video_indices=all_video_idx[0] if len(all_video_idx) == 1 else torch.cat(all_video_idx, 0),
        audio_indices=all_audio_idx[0] if len(all_audio_idx) == 1 else torch.cat(all_audio_idx, 0),
        text_indices=all_text_idx[0] if len(all_text_idx) == 1 else torch.cat(all_text_idx, 0),
        text_segment_lengths=tuple(text_seg_lens),
        attention_mask=plan,
        packed_sequence_parallel=is_sequence_parallel_enabled(),
        return_dict=False,
    )

    outputs: list[tuple[Any, Any]] = []
    for vs, vf, a_sl, ast in zip(
        v_noisy_slices, noisy_v_frames, a_noisy_slices, noisy_a_steps, strict=True
    ):
        outputs.append(
            (
                unpatchify_video(
                    vp[:, vs],
                    vf,
                    core.latent_height,
                    core.latent_width,
                    patch_size=core.patch_size,
                ),
                ap[:, a_sl].reshape(1, 2, ast, 32),
            )
        )
    return outputs


def resample_packed_joint_histories(
    core: Any,
    sample_items: Sequence[tuple[Any, tuple[Any, Any] | None, SampleResamplingDraw]],
    *,
    cfg: ResamplingForcingConfig,
    doc_bank_cache: OrderedDict[Any, ResamplingDocBank],
) -> tuple[list[tuple[Any, Any] | None], dict[str, float]]:
    """Simulate autoregressive history errors across a packed batch of variable-length clips.

    When ``cfg.kv_cache=True``, active samples at history step ``(k, step)`` are fused into one
    horizontally packed DiT forward pass with isolated per-sample KV-cache namespaces and
    per-sample ``token_refiner`` splits.
    """

    import torch

    if not cfg.enabled or not sample_items:
        return [clean for _inp, clean, _draw in sample_items], {"resampling_active": 0.0}

    n_total = len(sample_items)
    out_clean: list[tuple[Any, Any] | None] = [clean for _inp, clean, _draw in sample_items]
    import torch.distributed as dist

    local_max_hist = max(
        (d.num_history_chunks for _inp, cg, d in sample_items if cg is not None and d.active),
        default=0,
    )
    global_max_hist = local_max_hist
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        hist_t = torch.tensor([local_max_hist], device=core.device, dtype=torch.int64)
        dist.all_reduce(hist_t, op=dist.ReduceOp.MAX)
        global_max_hist = int(hist_t.item())

    v_resampled: list[list[Any]] = [[] for _ in range(n_total)]
    a_resampled: list[list[Any]] = [[] for _ in range(n_total)]

    if global_max_hist >= 1:
        use_kv = bool(cfg.kv_cache)
        if use_kv:
            doc_banks: list[ResamplingDocBank | None] = [
                _get_or_create_doc_bank(
                    core,
                    inp,
                    num_history_chunks=d.num_history_chunks,
                    cfg=cfg,
                    doc_bank_cache=doc_bank_cache,
                )
                if (cg is not None and d.active)
                else None
                for inp, cg, d in sample_items
            ]
            dummy_bank: ResamplingDocBank | None = None
            dummy_noisy: tuple[Any, Any] | None = None
            cache = ChunkKVCache()
            try:
                with torch.no_grad():
                    for k in range(global_max_hist):
                        active = [
                            i
                            for i, (_inp, cg, d) in enumerate(sample_items)
                            if cg is not None and d.active and k < d.num_history_chunks
                        ]
                        if not active:
                            if dummy_bank is None:
                                dummy_bank = _get_or_create_doc_bank(
                                    core,
                                    sample_items[0][0],
                                    num_history_chunks=1,
                                    cfg=cfg,
                                    doc_bank_cache=doc_bank_cache,
                                )
                                dummy_noisy = (
                                    torch.zeros(
                                        (
                                            1,
                                            int(sample_items[0][0].anchor.shape[-1])
                                            // (core.patch_size[1] * core.patch_size[2]),
                                            5,
                                            core.latent_height,
                                            core.latent_width,
                                        ),
                                        device=core.device,
                                        dtype=torch.float32,
                                    ),
                                    torch.zeros(
                                        (1, 2, audio_edge(1) - audio_edge(0), 32),
                                        device=core.device,
                                        dtype=torch.float32,
                                    ),
                                )
                            assert dummy_noisy is not None
                            for _step in range(cfg.num_steps):
                                _run_packed_subdocs(
                                    core,
                                    [
                                        (
                                            0,
                                            sample_items[0][0],
                                            dummy_bank.chunk0_doc,
                                            None,
                                            dummy_noisy,
                                            0.5,
                                            0.5,
                                        )
                                    ],
                                    ChunkKVCache(),
                                )
                            continue
                        v0, v1 = 5 * k, 5 * (k + 1)
                        a0, a1 = audio_edge(k), audio_edge(k + 1)
                        cur_vs: dict[int, Any] = {}
                        cur_as: dict[int, Any] = {}
                        for i in active:
                            _inp, cg, d = sample_items[i]
                            assert cg is not None
                            sv0 = float(d.video_sigmas[k, 0].item())
                            sa0 = float(d.audio_sigmas[k, 0].item())
                            cur_vs[i] = (1.0 - sv0) * cg[0][:, :, v0:v1] + sv0 * d.v_eps[
                                :, :, v0:v1
                            ]
                            cur_as[i] = (1.0 - sa0) * cg[1][:, :, a0:a1] + sa0 * d.a_eps[
                                :, :, a0:a1
                            ]

                        for step in range(cfg.num_steps):
                            step_specs: list[
                                tuple[
                                    int,
                                    Any,
                                    SubDocumentSpec,
                                    tuple[Any, Any] | None,
                                    tuple[Any, Any],
                                    float,
                                    float,
                                ]
                            ] = []
                            for i in active:
                                inp, _cg, d = sample_items[i]
                                bank = doc_banks[i]
                                assert bank is not None
                                sv = float(d.video_sigmas[k, step].item())
                                sa = float(d.audio_sigmas[k, step].item())
                                if k == 0:
                                    doc = bank.chunk0_doc
                                    prev_clean = None
                                elif step == 0:
                                    doc = bank.fused_docs[k]
                                    prev_clean = (v_resampled[i][k - 1], a_resampled[i][k - 1])
                                else:
                                    doc = bank.refine_docs[k]
                                    prev_clean = None
                                step_specs.append(
                                    (
                                        i,
                                        inp,
                                        doc,
                                        prev_clean,
                                        (cur_vs[i], cur_as[i]),
                                        1.0 - sv,
                                        1.0 - sa,
                                    )
                                )

                            preds = _run_packed_subdocs(core, step_specs, cache)
                            for i, (vel_v, vel_a) in zip(active, preds, strict=True):
                                d = sample_items[i][2]
                                sv = float(d.video_sigmas[k, step].item())
                                sa = float(d.audio_sigmas[k, step].item())
                                sv_next = float(d.video_sigmas[k, step + 1].item())
                                sa_next = float(d.audio_sigmas[k, step + 1].item())
                                cur_vs[i] = cur_vs[i] + (sv - sv_next) * vel_v.float()
                                cur_as[i] = cur_as[i] + (sa - sa_next) * vel_a.float()

                        for i in active:
                            if not (
                                bool(torch.isfinite(cur_vs[i]).all())
                                and bool(torch.isfinite(cur_as[i]).all())
                            ):
                                raise FloatingPointError(
                                    f"Stage 1.5 self-resampling produced non-finite latents "
                                    f"at sample {i}, chunk {k}"
                                )
                            v_resampled[i].append(cur_vs[i].detach())
                            a_resampled[i].append(cur_as[i].detach())
                            if k + 1 >= sample_items[i][2].num_history_chunks:
                                cache.evict_prefix_range(
                                    i * _SAMPLE_CACHE_STRIDE,
                                    (i + 1) * _SAMPLE_CACHE_STRIDE,
                                )
            finally:
                cache.clear()
        else:
            with torch.no_grad():
                for i, (inp, cg, d) in enumerate(sample_items):
                    if cg is None or not d.active:
                        continue
                    for k in range(d.num_history_chunks):
                        v0, v1 = 5 * k, 5 * (k + 1)
                        a0, a1 = audio_edge(k), audio_edge(k + 1)
                        sv0 = float(d.video_sigmas[k, 0].item())
                        sa0 = float(d.audio_sigmas[k, 0].item())
                        cur_v = (1.0 - sv0) * cg[0][:, :, v0:v1] + sv0 * d.v_eps[:, :, v0:v1]
                        cur_a = (1.0 - sa0) * cg[1][:, :, a0:a1] + sa0 * d.a_eps[:, :, a0:a1]
                        for step in range(cfg.num_steps):
                            sv = float(d.video_sigmas[k, step].item())
                            sa = float(d.audio_sigmas[k, step].item())
                            sv_next = float(d.video_sigmas[k, step + 1].item())
                            sa_next = float(d.audio_sigmas[k, step + 1].item())
                            prev_clean = (
                                (
                                    torch.cat(v_resampled[i], dim=2),
                                    torch.cat(a_resampled[i], dim=2),
                                )
                                if k > 0
                                else None
                            )
                            vel_v, vel_a = core._forward(
                                inp,
                                chunks=k + 1,
                                current_only=True,
                                clean=prev_clean,
                                noisy=(cur_v, cur_a),
                                times=(1.0 - sv, 1.0 - sa),
                            )
                            cur_v = cur_v + (sv - sv_next) * vel_v.float()
                            cur_a = cur_a + (sa - sa_next) * vel_a.float()
                        if not (
                            bool(torch.isfinite(cur_v).all()) and bool(torch.isfinite(cur_a).all())
                        ):
                            raise FloatingPointError(
                                f"Stage 1.5 self-resampling produced non-finite latents "
                                f"at sample {i}, chunk {k}"
                            )
                        v_resampled[i].append(cur_v.detach())
                        a_resampled[i].append(cur_a.detach())
                if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                    local_calls = sum(
                        d.num_history_chunks * cfg.num_steps
                        for _inp, cg, d in sample_items
                        if cg is not None and d.active
                    )
                    calls_t = torch.tensor([local_calls], device=core.device, dtype=torch.int64)
                    dist.all_reduce(calls_t, op=dist.ReduceOp.MAX)
                    extra_calls = int(calls_t.item()) - local_calls
                    if extra_calls > 0:
                        v_ch = int(sample_items[0][0].anchor.shape[-1]) // (
                            core.patch_size[1] * core.patch_size[2]
                        )
                        dv = torch.zeros(
                            (1, v_ch, 5, core.latent_height, core.latent_width),
                            device=core.device,
                            dtype=torch.float32,
                        )
                        da = torch.zeros(
                            (1, 2, audio_edge(1) - audio_edge(0), 32),
                            device=core.device,
                            dtype=torch.float32,
                        )
                        for _ in range(extra_calls):
                            core._forward(
                                sample_items[0][0],
                                chunks=1,
                                current_only=True,
                                clean=None,
                                noisy=(dv, da),
                                times=(0.5, 0.5),
                            )

    v_sig_vals: list[float] = []
    a_sig_vals: list[float] = []
    rms_vals: list[float] = []
    for i, (_inp, cg, d) in enumerate(sample_items):
        if cg is None or not d.active:
            continue
        hist_v = 5 * d.num_history_chunks
        hist_a = audio_edge(d.num_history_chunks)
        v_parts = list(v_resampled[i])
        a_parts = list(a_resampled[i])
        if hist_v < int(cg[0].shape[2]):
            v_parts.append(cg[0][:, :, hist_v:].detach())
            a_parts.append(cg[1][:, :, hist_a:].detach())
        v_hat = torch.cat(v_parts, dim=2).detach()
        a_hat = torch.cat(a_parts, dim=2).detach()
        out_clean[i] = (v_hat, a_hat)
        rms_err = float(
            (v_hat[:, :, :hist_v] - cg[0][:, :, :hist_v]).float().square().mean().sqrt().item()
        )
        v_sig_vals.append(float(d.video_sigmas[:, 0].mean().item()))
        a_sig_vals.append(float(d.audio_sigmas[:, 0].mean().item()))
        rms_vals.append(rms_err)

    active_prob_mean = sum(1.0 for _inp, _cg, d in sample_items if d.prob_accepted) / float(n_total)
    resampled_chunks_mean = sum(
        float(d.num_history_chunks) for _inp, cg, d in sample_items if cg is not None and d.active
    ) / float(n_total)
    stats: dict[str, float] = {
        "resampling_active": active_prob_mean,
        "resampled_chunks": resampled_chunks_mean,
    }
    if rms_vals:
        n_act = float(len(rms_vals))
        stats["resampling_video_sigma"] = sum(v_sig_vals) / n_act
        stats["resampling_audio_sigma"] = sum(a_sig_vals) / n_act
        stats["resampling_video_rms_err"] = sum(rms_vals) / n_act
    return out_clean, stats


def resample_joint_history(
    core: Any,
    inputs: Any,
    clean: tuple[Any, Any],
    *,
    cfg: ResamplingForcingConfig,
    doc_bank_cache: OrderedDict[Any, ResamplingDocBank],
    generator: Any = None,
    total_chunks: int = 9,
    num_history_chunks: int | None = None,
    pre_drawn: SampleResamplingDraw | None = None,
) -> tuple[tuple[Any, Any], dict[str, float]]:
    """Simulate autoregressive history errors on ``0..num_history_chunks-1`` under ``no_grad``."""

    hist_chunks = (total_chunks - 1) if num_history_chunks is None else int(num_history_chunks)
    if not cfg.enabled:
        return clean, {"resampling_active": 0.0}
    draw = (
        pre_drawn
        if pre_drawn is not None
        else draw_resampling_noise(
            core,
            cfg=cfg,
            num_history_chunks=hist_chunks,
            video_channels=int(clean[0].shape[1]),
            generator=generator,
        )
    )
    cleaned_list, stats = resample_packed_joint_histories(
        core,
        [(inputs, clean, draw)],
        cfg=cfg,
        doc_bank_cache=doc_bank_cache,
    )
    out = cleaned_list[0]
    assert out is not None
    return out, stats


__all__ = [
    "ResamplingDocBank",
    "ResamplingForcingConfig",
    "SampleResamplingDraw",
    "draw_resampling_noise",
    "parse_resampling_forcing_config",
    "resample_joint_history",
    "resample_packed_joint_histories",
    "sample_resampling_trajectory",
]
