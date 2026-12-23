"""Autoregressive self-resampling with dynamic KV-cache updates for MiniMax-H3 Stage1.5.

Implements Resampling Forcing (arXiv:2512.15702) adapted to MiniMax-H3's dual-stream
audio/video Flow Matching, native MM-RoPE, token-selective camera PRoPE, and Ulysses SP2:

* Simulates inference-time intra-chunk discretization errors and inter-chunk error
  accumulation by corrupting clean history chunks to a shifted LogitNormal noise level
  and autoregressively denoising them online under ``torch.no_grad()``.
* Couples video and audio simulation noise levels along H3's ``(video_shift, audio_shift)``
  trajectory so dual-stream timesteps stay strictly in-distribution.
* Fuses ``commit(clean_{k-1}) + denoise(noisy_k)`` into one sub-document forward pass per
  history chunk using :class:`H3ChunkKVCache`, cutting FSDP all-gather sweeps in half and
  releasing the temporary KV cache before the differentiable training pass.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from solar.errors import ConfigurationError

from .camera import H3_CAMERA_TRANSLATION_TRANSFORM
from .joint_layout import audio_edge, build_joint_layout
from .layout import build_stage0p5_layout, patchify_video, unpatchify_video
from .segmented_attention import H3ChunkKVCache, H3SegmentPlan, H3SegmentRouting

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
_ALLOWED_ROUTING_KEYS = frozenset({"enabled", "top_k"})


@dataclass(frozen=True)
class ResamplingForcingConfig:
    """Validated Stage1.5 Resampling Forcing configuration."""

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

    def as_checkpoint_dict(self) -> dict[str, Any]:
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


def _require_bool(
    mapping: Mapping[str, Any], key: str, path: str, *, default: bool | None = None
) -> bool:
    if key not in mapping:
        if default is not None:
            return default
        raise ConfigurationError(f"{path}.{key} is required")
    val = mapping[key]
    if type(val) is not bool:
        raise ConfigurationError(f"{path}.{key} must be a boolean")
    return val


def _require_float(
    mapping: Mapping[str, Any], key: str, path: str, *, default: float | None = None
) -> float:
    if key not in mapping or mapping[key] is None:
        if default is not None:
            return default
        raise ConfigurationError(f"{path}.{key} is required")
    val = mapping[key]
    if type(val) is bool or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ConfigurationError(f"{path}.{key} must be a finite number")
    return float(val)


def _require_positive_int(
    mapping: Mapping[str, Any], key: str, path: str, *, default: int | None = None
) -> int:
    if key not in mapping or mapping[key] is None:
        if default is not None:
            return default
        raise ConfigurationError(f"{path}.{key} is required")
    val = mapping[key]
    if type(val) is bool or not isinstance(val, int) or val < 1:
        raise ConfigurationError(f"{path}.{key} must be a positive integer")
    return val


def parse_resampling_forcing_config(
    raw: Mapping[str, Any] | ResamplingForcingConfig | None,
    *,
    require_enabled: bool = False,
) -> ResamplingForcingConfig | None:
    """Validate ``train.resampling_forcing`` without importing torch."""

    if raw is None:
        if require_enabled:
            raise ConfigurationError("train.resampling_forcing is required for Stage1.5")
        return None
    if isinstance(raw, ResamplingForcingConfig):
        if require_enabled and not raw.enabled:
            raise ConfigurationError("train.resampling_forcing.enabled must be true for Stage1.5")
        return raw
    if not isinstance(raw, Mapping):
        raise ConfigurationError("train.resampling_forcing must be a mapping")
    unknown = set(raw) - _ALLOWED_RF_KEYS
    if unknown:
        raise ConfigurationError(f"unknown train.resampling_forcing keys: {sorted(unknown)}")
    enabled = _require_bool(raw, "enabled", "train.resampling_forcing")
    if require_enabled and not enabled:
        raise ConfigurationError("train.resampling_forcing.enabled must be true for Stage1.5")

    logit_mean = _require_float(raw, "logit_mean", "train.resampling_forcing", default=0.0)
    logit_std = _require_float(raw, "logit_std", "train.resampling_forcing", default=1.0)
    if logit_std <= 0.0:
        raise ConfigurationError("train.resampling_forcing.logit_std must be > 0")
    timestep_shift = _require_float(raw, "timestep_shift", "train.resampling_forcing", default=0.6)
    if timestep_shift <= 0.0:
        raise ConfigurationError("train.resampling_forcing.timestep_shift must be > 0")
    num_steps = _require_positive_int(raw, "num_steps", "train.resampling_forcing", default=1)
    if num_steps > 30:
        raise ConfigurationError("train.resampling_forcing.num_steps must be <= 30")
    mode_raw = raw.get("timestep_mode", "per_video")
    if not isinstance(mode_raw, str) or mode_raw.strip().lower() not in {"per_video", "per_chunk"}:
        raise ConfigurationError(
            "train.resampling_forcing.timestep_mode must be 'per_video' or 'per_chunk'"
        )
    timestep_mode = mode_raw.strip().lower()
    resampling_prob = _require_float(
        raw, "resampling_prob", "train.resampling_forcing", default=1.0
    )
    if not (0.0 < resampling_prob <= 1.0):
        raise ConfigurationError("train.resampling_forcing.resampling_prob must lie in (0, 1]")
    min_sigma = _require_float(raw, "min_sigma", "train.resampling_forcing", default=0.02)
    max_sigma = _require_float(raw, "max_sigma", "train.resampling_forcing", default=0.98)
    if not (0.0 < min_sigma < max_sigma < 1.0):
        raise ConfigurationError(
            "train.resampling_forcing.min_sigma/max_sigma must satisfy 0 < min < max < 1"
        )
    kv_cache = _require_bool(raw, "kv_cache", "train.resampling_forcing", default=True)

    routing_enabled = False
    routing_top_k = 5
    routing_raw = raw.get("history_routing")
    if routing_raw is not None:
        if not isinstance(routing_raw, Mapping):
            raise ConfigurationError("train.resampling_forcing.history_routing must be a mapping")
        unknown_routing = set(routing_raw) - _ALLOWED_ROUTING_KEYS
        if unknown_routing:
            raise ConfigurationError(
                f"unknown train.resampling_forcing.history_routing keys: {sorted(unknown_routing)}"
            )
        routing_enabled = _require_bool(
            routing_raw, "enabled", "train.resampling_forcing.history_routing", default=False
        )
        routing_top_k = _require_positive_int(
            routing_raw, "top_k", "train.resampling_forcing.history_routing", default=5
        )
        if routing_top_k > 8:
            raise ConfigurationError(
                "train.resampling_forcing.history_routing.top_k must lie in [1, 8]"
            )

    return ResamplingForcingConfig(
        enabled=enabled,
        logit_mean=logit_mean,
        logit_std=logit_std,
        timestep_shift=timestep_shift,
        num_steps=num_steps,
        timestep_mode=timestep_mode,
        resampling_prob=resampling_prob,
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        kv_cache=kv_cache,
        history_routing_enabled=routing_enabled,
        history_routing_top_k=routing_top_k,
    )


def _shift_tensor_sigma(u: Any, shift: float) -> Any:
    if shift == 1.0:
        return u
    return (shift * u) / (1.0 + (shift - 1.0) * u)


def sample_resampling_trajectory(
    cfg: ResamplingForcingConfig,
    *,
    num_history_chunks: int,
    video_timestep_shift: float,
    audio_timestep_shift: float,
    coupled_av: bool = True,
    generator: Any = None,
    device: Any = "cpu",
    broadcast_fn: Callable[..., None] | None = None,
) -> tuple[Any, Any]:
    """Sample coupled ``(video_sigmas, audio_sigmas)`` of shape ``[num_history_chunks, M+1]``."""
    import torch

    if num_history_chunks < 1:
        raise ValueError("num_history_chunks must be >= 1")
    draw_count = 1 if cfg.timestep_mode == "per_video" else num_history_chunks
    normal = torch.randn((draw_count,), generator=generator, device=device, dtype=torch.float32)
    if broadcast_fn is not None:
        broadcast_fn(normal)
    u0 = torch.sigmoid(cfg.logit_mean + cfg.logit_std * normal)
    sigma_v = _shift_tensor_sigma(u0, cfg.timestep_shift).clamp(cfg.min_sigma, cfg.max_sigma)
    if draw_count == 1 and num_history_chunks > 1:
        sigma_v = sigma_v.expand(num_history_chunks).contiguous()

    grid_frac = torch.linspace(1.0, 0.0, cfg.num_steps + 1, device=device, dtype=torch.float32)
    # Invert video_timestep_shift so step 0 equals sigma_v and every step lies on the
    # exact coupled (video_timestep_shift, audio_timestep_shift) inference trajectory.
    u_traj = _shift_tensor_sigma(sigma_v, 1.0 / float(video_timestep_shift))
    u_steps = u_traj.unsqueeze(-1) * grid_frac.unsqueeze(0)
    video_sigmas = _shift_tensor_sigma(u_steps, float(video_timestep_shift))
    video_sigmas[:, 0] = sigma_v
    video_sigmas[:, -1] = 0.0
    if coupled_av:
        audio_sigmas = _shift_tensor_sigma(u_steps, float(audio_timestep_shift))
        audio_sigmas[:, -1] = 0.0
    else:
        audio_sigmas = sigma_v.unsqueeze(-1) * grid_frac.unsqueeze(0)
        audio_sigmas[:, -1] = 0.0
    return video_sigmas, audio_sigmas


@dataclass(frozen=True)
class _FusedChunkSubDoc:
    """Static layout metadata for one KV-cached resampling forward pass."""

    position_ids: Any
    token_tags: Any
    video_indices: Any
    audio_indices: Any
    text_indices: Any
    camera_indices: Any
    camera_frames: Any
    sequence_length: int
    prev_video_rows: int
    prev_audio_rows: int
    cur_audio_steps: int
    noisy_video_slice: slice
    noisy_audio_slice: slice
    segments_template: tuple[Any, ...]
    routed_template: tuple[tuple[int, H3SegmentRouting], ...]

    def bind_cache(self, cache: H3ChunkKVCache) -> H3SegmentPlan:
        return H3SegmentPlan(
            segments=self.segments_template,
            sequence_length=self.sequence_length,
            cache=cache,
            routed_history=self.routed_template,
        )

    def build_times(self, video_t: float, audio_t: float) -> tuple[Any, Any]:
        import torch

        times = torch.ones(self.sequence_length, device=self.token_tags.device, dtype=torch.float32)
        times[self.noisy_video_slice] = float(video_t)
        times[self.noisy_audio_slice] = float(audio_t)
        values, indices = torch.unique(times, sorted=True, return_inverse=True)
        return values, indices


class H3ResamplingDocBank:
    """Prebuilt device-resident sub-documents for 8-chunk KV-cached self-resampling."""

    def __init__(
        self,
        tags_tuple: tuple[int, ...],
        *,
        num_history_chunks: int = 8,
        height: int = 48,
        width: int = 84,
        max_prior_clean_chunks: int = 5,
        history_routing_top_k: int | None = None,
        device: Any = "cpu",
    ) -> None:
        import torch

        self.num_history_chunks = int(num_history_chunks)
        self.height = int(height)
        self.width = int(width)
        self.chunk0_layout = build_joint_layout(
            tags_tuple,
            chunks=1,
            current_only=True,
            height=height,
            width=width,
            max_prior_clean_chunks=max_prior_clean_chunks,
            history_routing_top_k=history_routing_top_k,
        ).to(device)
        s0, s1 = self.chunk0_layout.plan.segments
        self._chunk0_segments = (
            (s0[0], s0[1], s0[2], (), ("condition", 0)),
            (s1[0], s1[1], s1[2], (), None),
        )

        base = build_stage0p5_layout(tags_tuple, 50, height, width, audio_edge(10))
        rp = int(base.rows_per_video_frame)
        native_audio = base.audio_indices.reshape(2, audio_edge(10))

        def _history_selection(
            k: int, seg_idx: int
        ) -> tuple[tuple[tuple[str, int], ...], tuple[tuple[int, H3SegmentRouting], ...]]:
            if history_routing_top_k is not None and k > history_routing_top_k:
                return (
                    (("condition", 0),),
                    (
                        (
                            seg_idx,
                            H3SegmentRouting(
                                top_k=int(history_routing_top_k),
                                candidate_cached=tuple(("clean", j) for j in range(k)),
                            ),
                        ),
                    ),
                )
            start_j = 0 if history_routing_top_k is not None else max(0, k - max_prior_clean_chunks)
            return (
                (("condition", 0), *(("clean", j) for j in range(start_j, k))),
                (),
            )

        fused_docs: dict[int, _FusedChunkSubDoc] = {}
        refine_docs: dict[int, _FusedChunkSubDoc] = {}

        for k in range(self.num_history_chunks):
            a_cur0, a_cur1 = audio_edge(k), audio_edge(k + 1)
            a_cur = a_cur1 - a_cur0
            cur_v_orig = base.noisy_video_indices[5 * k * rp : 5 * (k + 1) * rp]
            cur_a_orig = native_audio[:, a_cur0:a_cur1].reshape(-1)
            L_cur = 5 * rp + 2 * a_cur

            # Refinement doc: [1 dummy text | NOISY chunk k] (used when num_steps > 1, step >= 1)
            ref_origin = np.concatenate((base.text_indices[:1], cur_v_orig, cur_a_orig))
            ref_total = 1 + L_cur
            ref_cached, ref_routed = _history_selection(k, seg_idx=1)
            ref_v_idx = np.arange(1, 1 + 5 * rp, dtype=np.int64)
            ref_a_idx = np.arange(1 + 5 * rp, ref_total, dtype=np.int64)
            ref_cam_frames = np.repeat(np.arange(5 * k, 5 * (k + 1), dtype=np.int64) + 1, rp)
            refine_docs[k] = _FusedChunkSubDoc(
                position_ids=torch.as_tensor(base.position_ids[ref_origin], device=device),
                token_tags=torch.as_tensor(base.token_tags[ref_origin], device=device),
                video_indices=torch.as_tensor(ref_v_idx, device=device),
                audio_indices=torch.as_tensor(ref_a_idx, device=device),
                text_indices=torch.zeros(1, dtype=torch.long, device=device),
                camera_indices=torch.as_tensor(ref_v_idx, device=device),
                camera_frames=torch.as_tensor(ref_cam_frames, device=device),
                sequence_length=ref_total,
                prev_video_rows=0,
                prev_audio_rows=0,
                cur_audio_steps=a_cur,
                noisy_video_slice=slice(1, 1 + 5 * rp),
                noisy_audio_slice=slice(1 + 5 * rp, ref_total),
                segments_template=(
                    (0, 1, ((0, 1),), (), None),
                    (1, ref_total, ((1, ref_total),), ref_cached, None),
                ),
                routed_template=ref_routed,
            )

            if k == 0:
                continue

            # Fused step-0 doc for k >= 1: [1 dummy text | CLEAN chunk (k-1) | NOISY chunk k]
            a_prev0, a_prev1 = audio_edge(k - 1), audio_edge(k)
            a_prev = a_prev1 - a_prev0
            prev_v_orig = base.noisy_video_indices[5 * (k - 1) * rp : 5 * k * rp]
            prev_a_orig = native_audio[:, a_prev0:a_prev1].reshape(-1)
            L_prev = 5 * rp + 2 * a_prev
            total = 1 + L_prev + L_cur

            origin = np.concatenate(
                (base.text_indices[:1], prev_v_orig, prev_a_orig, cur_v_orig, cur_a_orig)
            )
            v_idx = np.concatenate(
                (
                    np.arange(1, 1 + 5 * rp, dtype=np.int64),
                    np.arange(1 + L_prev, 1 + L_prev + 5 * rp, dtype=np.int64),
                )
            )
            a_idx = np.concatenate(
                (
                    np.arange(1 + 5 * rp, 1 + L_prev, dtype=np.int64),
                    np.arange(1 + L_prev + 5 * rp, total, dtype=np.int64),
                )
            )
            cam_frames = np.concatenate(
                (
                    np.repeat(np.arange(5 * (k - 1), 5 * k, dtype=np.int64) + 1, rp),
                    np.repeat(np.arange(5 * k, 5 * (k + 1), dtype=np.int64) + 1, rp),
                )
            )
            clean_cached = (("condition", 0), *(("clean", j) for j in range(k - 1)))
            noisy_cached, noisy_routed = _history_selection(k, seg_idx=2)
            fused_docs[k] = _FusedChunkSubDoc(
                position_ids=torch.as_tensor(base.position_ids[origin], device=device),
                token_tags=torch.as_tensor(base.token_tags[origin], device=device),
                video_indices=torch.as_tensor(v_idx, device=device),
                audio_indices=torch.as_tensor(a_idx, device=device),
                text_indices=torch.zeros(1, dtype=torch.long, device=device),
                camera_indices=torch.as_tensor(v_idx, device=device),
                camera_frames=torch.as_tensor(cam_frames, device=device),
                sequence_length=total,
                prev_video_rows=5 * rp,
                prev_audio_rows=2 * a_prev,
                cur_audio_steps=a_cur,
                noisy_video_slice=slice(1 + L_prev, 1 + L_prev + 5 * rp),
                noisy_audio_slice=slice(1 + L_prev + 5 * rp, total),
                segments_template=(
                    (0, 1, ((0, 1),), (), None),
                    (1, 1 + L_prev, ((1, 1 + L_prev),), clean_cached, ("clean", k - 1)),
                    (1 + L_prev, total, ((1 + L_prev, total),), noisy_cached, None),
                ),
                routed_template=noisy_routed,
            )

        self.fused_docs = fused_docs
        self.refine_docs = refine_docs

    def chunk0_plan(self, cache: H3ChunkKVCache) -> H3SegmentPlan:
        return H3SegmentPlan(
            segments=self._chunk0_segments,
            sequence_length=self.chunk0_layout.plan.sequence_length,
            cache=cache,
        )


def _run_subdoc(
    core: Any,
    inputs: Any,
    doc: _FusedChunkSubDoc,
    cache: H3ChunkKVCache,
    *,
    prev_clean: tuple[Any, Any] | None,
    noisy: tuple[Any, Any],
    video_t: float,
    audio_t: float,
) -> tuple[Any, Any]:
    import torch

    from .distributed import is_sequence_parallel_enabled

    if prev_clean is None:
        v_in = patchify_video(noisy[0])
        a_in = noisy[1].flatten(1, 2)
    else:
        v_in = torch.cat((patchify_video(prev_clean[0]), patchify_video(noisy[0])), dim=1)
        a_in = torch.cat((prev_clean[1].flatten(1, 2), noisy[1].flatten(1, 2)), dim=1)

    t_vals, t_idx = doc.build_times(video_t, audio_t)
    prope_extra: dict[str, Any] = {}
    if core.camera_translation_transform != H3_CAMERA_TRANSLATION_TRANSFORM:
        prope_extra["prope_kwargs"] = {
            "camera_translation_transform": core.camera_translation_transform
        }

    vp, ap = core.model(
        hidden_states=v_in,
        audio_hidden_states=a_in,
        encoder_hidden_states=inputs.prompt[:, :1],
        timestep=t_vals,
        timestep_indices=t_idx,
        attention_mask=doc.bind_cache(cache),
        packed_sequence_parallel=is_sequence_parallel_enabled(),
        fused_prope=True,
        prope_token_indices=doc.camera_indices,
        prope_frame_ids=doc.camera_frames,
        cam_viewmats=inputs.views,
        cam_K=inputs.intrinsics,
        return_dict=False,
        position_ids=doc.position_ids,
        token_tags=doc.token_tags,
        video_indices=doc.video_indices,
        audio_indices=doc.audio_indices,
        text_indices=doc.text_indices,
        **prope_extra,
    )
    vp_cur = vp[:, doc.prev_video_rows :]
    ap_cur = ap[:, doc.prev_audio_rows :]
    return (
        unpatchify_video(vp_cur, 5, core.latent_height, core.latent_width),
        ap_cur.reshape(1, 2, doc.cur_audio_steps, 32),
    )


def _should_resample_step(
    cfg: ResamplingForcingConfig, *, generator: Any, device: Any, broadcast_fn: Callable[..., None]
) -> bool:
    import torch
    import torch.distributed as dist

    if cfg.resampling_prob >= 1.0:
        return True
    flag = (
        torch.rand((), generator=generator, device=device, dtype=torch.float32)
        < cfg.resampling_prob
    ).to(torch.int64)
    # Synchronize across the entire distributed world so FULL_SHARD FSDP ranks
    # never diverge in forward collective count.
    if dist.is_available() and dist.is_initialized():
        dist.broadcast(flag, src=0)
    else:
        broadcast_fn(flag)
    return bool(flag.item())


def resample_joint_history(
    core: Any,
    inputs: Any,
    clean: tuple[Any, Any],
    *,
    cfg: ResamplingForcingConfig,
    doc_bank_cache: OrderedDict[Any, H3ResamplingDocBank],
    generator: Any = None,
    total_chunks: int = 9,
    num_history_chunks: int | None = None,
) -> tuple[tuple[Any, Any], dict[str, float]]:
    """Autoregressively resample history chunks ``0..num_history_chunks-1`` under ``no_grad``."""
    import torch

    if num_history_chunks is None:
        # CLEAN chunk (total_chunks - 1) has zero causal edges to any NOISY chunk 0..total_chunks-1;
        # resampling only chunks 0..total_chunks-2 saves one DiT pass with identical math.
        num_history_chunks = total_chunks - 1
    if not 1 <= num_history_chunks <= total_chunks:
        raise ValueError("num_history_chunks must lie in [1, total_chunks]")

    if not _should_resample_step(
        cfg, generator=generator, device=core.device, broadcast_fn=core._broadcast
    ):
        return (
            (clean[0].detach(), clean[1].detach()),
            {
                "resampling_active": 0.0,
                "resampling_video_sigma": 0.0,
                "resampling_audio_sigma": 0.0,
                "resampling_video_rms_err": 0.0,
            },
        )

    video_gt, audio_gt = clean
    video_sigmas, audio_sigmas = sample_resampling_trajectory(
        cfg,
        num_history_chunks=num_history_chunks,
        video_timestep_shift=core.video_timestep_shift,
        audio_timestep_shift=core.audio_timestep_shift,
        coupled_av=True,
        generator=generator,
        device=core.device,
        broadcast_fn=core._broadcast,
    )

    hist_v_frames = 5 * num_history_chunks
    hist_a_steps = audio_edge(num_history_chunks)
    v_eps = core._noise((1, 24, hist_v_frames, core.latent_height, core.latent_width), generator)
    a_eps = core._noise((1, 2, hist_a_steps, 32), generator)

    use_kv_cache = bool(cfg.kv_cache) and inputs.event_hidden is None
    cache = H3ChunkKVCache(window=total_chunks + 1) if use_kv_cache else None
    doc_bank: H3ResamplingDocBank | None = None
    if use_kv_cache:
        tags_key = tuple(inputs.tags.detach().cpu().tolist())
        bank_key = (
            tags_key,
            num_history_chunks,
            core.latent_height,
            core.latent_width,
            core.max_prior_clean_chunks,
            cfg.active_routing_top_k,
        )
        if bank_key not in doc_bank_cache:
            doc_bank_cache[bank_key] = H3ResamplingDocBank(
                tags_key,
                num_history_chunks=num_history_chunks,
                height=core.latent_height,
                width=core.latent_width,
                max_prior_clean_chunks=core.max_prior_clean_chunks,
                history_routing_top_k=cfg.active_routing_top_k,
                device=core.device,
            )
            while len(doc_bank_cache) > 8:
                doc_bank_cache.popitem(last=False)
        doc_bank_cache.move_to_end(bank_key)
        doc_bank = doc_bank_cache[bank_key]

    v_resampled: list[Any] = []
    a_resampled: list[Any] = []
    try:
        with torch.no_grad():
            for k in range(num_history_chunks):
                v0, v1 = 5 * k, 5 * (k + 1)
                a0, a1 = audio_edge(k), audio_edge(k + 1)
                sv0 = float(video_sigmas[k, 0].item())
                sa0 = float(audio_sigmas[k, 0].item())

                cur_v = (1.0 - sv0) * video_gt[:, :, v0:v1] + sv0 * v_eps[:, :, v0:v1]
                cur_a = (1.0 - sa0) * audio_gt[:, :, a0:a1] + sa0 * a_eps[:, :, a0:a1]

                for step in range(cfg.num_steps):
                    sv = float(video_sigmas[k, step].item())
                    sa = float(audio_sigmas[k, step].item())
                    sv_next = float(video_sigmas[k, step + 1].item())
                    sa_next = float(audio_sigmas[k, step + 1].item())

                    if not use_kv_cache:
                        prev_clean = (
                            (torch.cat(v_resampled, dim=2), torch.cat(a_resampled, dim=2))
                            if k > 0
                            else None
                        )
                        vel_v, vel_a = core._forward(
                            inputs,
                            chunks=k + 1,
                            current_only=True,
                            clean=prev_clean,
                            noisy=(cur_v, cur_a),
                            times=(1.0 - sv, 1.0 - sa),
                        )
                    elif k == 0 and step == 0:
                        assert doc_bank is not None and cache is not None
                        vel_v, vel_a = core._forward(
                            inputs,
                            chunks=1,
                            current_only=True,
                            clean=None,
                            noisy=(cur_v, cur_a),
                            times=(1.0 - sv, 1.0 - sa),
                            attention_mask=doc_bank.chunk0_plan(cache),
                        )
                    elif step == 0:
                        assert doc_bank is not None and cache is not None
                        vel_v, vel_a = _run_subdoc(
                            core,
                            inputs,
                            doc_bank.fused_docs[k],
                            cache,
                            prev_clean=(v_resampled[k - 1], a_resampled[k - 1]),
                            noisy=(cur_v, cur_a),
                            video_t=1.0 - sv,
                            audio_t=1.0 - sa,
                        )
                    else:
                        assert doc_bank is not None and cache is not None
                        vel_v, vel_a = _run_subdoc(
                            core,
                            inputs,
                            doc_bank.refine_docs[k],
                            cache,
                            prev_clean=None,
                            noisy=(cur_v, cur_a),
                            video_t=1.0 - sv,
                            audio_t=1.0 - sa,
                        )

                    cur_v = cur_v + (sv - sv_next) * vel_v.float()
                    cur_a = cur_a + (sa - sa_next) * vel_a.float()

                if not (bool(torch.isfinite(cur_v).all()) and bool(torch.isfinite(cur_a).all())):
                    raise FloatingPointError(
                        f"Stage1.5 self-resampling produced non-finite latents at chunk {k}"
                    )
                v_resampled.append(cur_v.detach())
                a_resampled.append(cur_a.detach())
    finally:
        if cache is not None:
            cache.layers.clear()

    if num_history_chunks < total_chunks:
        v_resampled.append(video_gt[:, :, 5 * num_history_chunks :].detach())
        a_resampled.append(audio_gt[:, :, audio_edge(num_history_chunks) :].detach())

    v_hat = torch.cat(v_resampled, dim=2).detach()
    a_hat = torch.cat(a_resampled, dim=2).detach()
    rms_err = float(
        (v_hat[:, :, :hist_v_frames] - video_gt[:, :, :hist_v_frames])
        .float()
        .square()
        .mean()
        .sqrt()
        .item()
    )
    stats = {
        "resampling_active": 1.0,
        "resampling_video_sigma": float(video_sigmas[:, 0].mean().item()),
        "resampling_audio_sigma": float(audio_sigmas[:, 0].mean().item()),
        "resampling_video_rms_err": rms_err,
    }
    return (v_hat, a_hat), stats


__all__ = [
    "H3ResamplingDocBank",
    "ResamplingForcingConfig",
    "parse_resampling_forcing_config",
    "resample_joint_history",
    "sample_resampling_trajectory",
]
