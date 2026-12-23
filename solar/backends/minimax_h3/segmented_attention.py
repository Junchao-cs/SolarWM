"""Segmented H3 attention and bounded per-layer key/value caches.

Adapted from SolarRenderer, Copyright 2026 SolarRenderer authors, Apache-2.0.
Moved into the shared H3 backend without changing the attention or cache algorithms.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np

_PREFIX_REUSE = os.environ.get("SOLARWM_H3_STAGE1_PREFIX_REUSE", "0") == "1"
REUSE_COUNTERS = {"captured_layers": 0, "suffix_layers": 0}


def joint_prefix_reuse_enabled() -> bool:
    return bool(_PREFIX_REUSE)


@dataclass
class H3ChunkKVCache:
    """Per layer, the keys and values (head-local, after rotary) of committed rows, under
    ``(kind, chunk)``: a chunk's
    structure (``"structure"``) and its clean frames (``"clean"``). Each kind keeps its last
    ``window`` chunks."""

    layers: dict[int, dict[tuple[str, int], tuple[Any, Any]]] = field(default_factory=dict)
    window: int = 6

    def get(self, layer: int, name: tuple[str, int]) -> tuple[Any, Any]:
        try:
            return self.layers[layer][name]
        except KeyError as exc:
            raise RuntimeError(f"{name} was never committed at layer {layer}") from exc

    def put(self, layer: int, name: tuple[str, int], key: Any, value: Any) -> None:
        import torch

        if torch.is_grad_enabled():
            raise RuntimeError("a key/value commit runs without a graph")
        entries = self.layers.setdefault(layer, {})
        entries[name] = (key.detach().clone(), value.detach().clone())
        kind, chunk = name
        for old in [n for n in entries if n[0] == kind and n[1] <= chunk - self.window]:
            entries.pop(old)


@dataclass(frozen=True)
class H3SegmentRouting:
    """Parameter-free top-k history chunk routing for a query segment."""

    top_k: int
    candidate_spans: tuple[tuple[int, int], ...] = ()
    candidate_cached: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise ValueError("H3SegmentRouting.top_k must be a positive integer")
        if not self.candidate_spans and not self.candidate_cached:
            raise ValueError("H3SegmentRouting requires at least one candidate history chunk")


@dataclass(frozen=True)
class H3SegmentPlan:
    """Query segments in document order; each attends to the union of its key spans and cached
    chunks, optionally fused with top-k routed history chunks."""

    segments: tuple[
        tuple[
            int,
            int,
            tuple[tuple[int, int], ...],
            tuple[tuple[str, int], ...],
            tuple[str, int] | None,
        ],
        ...,
    ]
    sequence_length: int
    cache: H3ChunkKVCache | None = None
    routed_history: tuple[tuple[int, H3SegmentRouting], ...] = ()

    def __post_init__(self) -> None:
        end = 0
        for start, stop, spans, cached, commit in self.segments:
            if start != end or stop <= start:
                raise ValueError("segments must tile the document in order")
            if not spans and (not cached):
                raise ValueError(f"segment [{start}, {stop}) sees nothing")
            if (cached or commit is not None) and self.cache is None:
                raise ValueError("cached or committed chunks need a cache")
            end = stop
        if end != self.sequence_length:
            raise ValueError("segments must cover the whole document")
        seen_indices: set[int] = set()
        for seg_idx, routing in self.routed_history:
            if (
                isinstance(seg_idx, bool)
                or not isinstance(seg_idx, int)
                or not 0 <= seg_idx < len(self.segments)
            ):
                raise ValueError("routed_history segment index out of range")
            if seg_idx in seen_indices:
                raise ValueError("routed_history contains duplicate segment indices")
            seen_indices.add(seg_idx)
            if not isinstance(routing, H3SegmentRouting):
                raise ValueError("routed_history entries must be H3SegmentRouting")
            for sa, sb in routing.candidate_spans:
                if not 0 <= sa < sb <= self.sequence_length:
                    raise ValueError("routed_history candidate span lies outside sequence")
            if routing.candidate_cached and self.cache is None:
                raise ValueError("routed_history candidate_cached requires a cache")


def _split_span(
    start: int, stop: int, noisy_start: int, noisy_stop: int
) -> list[tuple[bool, int, int]]:
    points = [start]
    for cut in (noisy_start, noisy_stop):
        if start < cut < stop:
            points.append(cut)
    points.append(stop)
    parts: list[tuple[bool, int, int]] = []
    for a, b in pairwise(points):
        is_cached = b <= noisy_start or a >= noisy_stop
        parts.append((is_cached, a, b))
    return parts


class H3JointSuffix:
    """Static noisy-row suffix description for detached Joint/Event/Memory Stage1 AnyFlow."""

    __slots__ = (
        "audio_indices",
        "camera_frames",
        "camera_indices",
        "noisy_segments",
        "noisy_start",
        "noisy_stop",
        "position_ids",
        "required_cached_spans",
        "suffix_rows",
        "text_first",
        "text_indices",
        "token_tags",
        "video_indices",
    )

    def __init__(self, layout: Any) -> None:
        import torch

        roles = layout.roles.detach().to("cpu", torch.long).numpy()
        noisy_idx = np.flatnonzero(roles == 2)
        if len(noisy_idx) == 0 or int(noisy_idx[-1] - noisy_idx[0] + 1) != len(noisy_idx):
            raise ValueError("joint Stage1 prefix reuse requires one contiguous noisy block")
        noisy_start = int(noisy_idx[0])
        noisy_stop = int(noisy_idx[-1]) + 1
        self.noisy_start = noisy_start
        self.noisy_stop = noisy_stop
        self.suffix_rows = 1 + (noisy_stop - noisy_start)

        cached_set: set[tuple[int, int]] = set()
        noisy_segments = []
        if layout.plan.routed_history:
            raise ValueError("joint Stage1 prefix reuse does not support routed_history")
        for seg_start, seg_stop, spans, cached, commit in layout.plan.segments:
            if cached or commit is not None:
                raise ValueError("joint Stage1 prefix reuse requires an uncached segment plan")
            if seg_stop <= noisy_start or seg_start >= noisy_stop:
                for span_a, span_b in spans:
                    if not (span_b <= noisy_start or span_a >= noisy_stop):
                        raise ValueError("non-noisy segment cannot attend to noisy rows")
                continue
            if not (noisy_start <= seg_start < seg_stop <= noisy_stop):
                raise ValueError("query segment crosses the noisy boundary")
            tagged: list[tuple[bool, int, int]] = []
            for span_a, span_b in spans:
                for is_cached, sa, sb in _split_span(span_a, span_b, noisy_start, noisy_stop):
                    tagged.append((is_cached, sa, sb))
                    if is_cached:
                        cached_set.add((sa, sb))
            noisy_segments.append(
                (1 + seg_start - noisy_start, 1 + seg_stop - noisy_start, tuple(tagged))
            )
        self.required_cached_spans = tuple(sorted(cached_set))
        self.noisy_segments = tuple(noisy_segments)

        device = layout.tags.device
        text_first = layout.text_indices[:1]
        self.text_first = text_first
        self.position_ids = torch.cat(
            (layout.positions[text_first], layout.positions[noisy_start:noisy_stop]), dim=0
        )
        self.token_tags = torch.cat(
            (layout.tags[text_first], layout.tags[noisy_start:noisy_stop]), dim=0
        )
        self.text_indices = torch.zeros(1, dtype=layout.text_indices.dtype, device=device)
        self.video_indices = (
            layout.video_indices[layout.condition_video_rows + layout.clean_video_rows :]
            - noisy_start
            + 1
        )
        self.audio_indices = layout.audio_indices[layout.clean_audio_rows :] - noisy_start + 1
        cam_idx = layout.camera_indices
        cam_mask = (cam_idx >= noisy_start) & (cam_idx < noisy_stop)
        self.camera_indices = cam_idx[cam_mask] - noisy_start + 1
        self.camera_frames = layout.camera_frames[cam_mask]


class H3JointPrefixCache:
    """Per-step store of post-PRoPE non-noisy key/value spans per layer."""

    __slots__ = ("layers",)

    def __init__(self) -> None:
        self.layers: dict[int, dict[tuple[int, int], tuple[Any, Any]]] = {}


@dataclass(frozen=True)
class H3JointSegmentRun(H3SegmentPlan):
    """Segment plan wrapper for ``capture`` or ``suffix`` detached AnyFlow evaluations."""

    full_plan: H3SegmentPlan | None = None
    suffix: H3JointSuffix | None = None
    prefix_cache: H3JointPrefixCache | None = None
    mode: str = "capture"

    @classmethod
    def create(
        cls,
        full_plan: H3SegmentPlan,
        suffix: H3JointSuffix,
        prefix_cache: H3JointPrefixCache,
        mode: str,
    ) -> H3JointSegmentRun:
        if mode == "capture":
            return cls(
                segments=full_plan.segments,
                sequence_length=full_plan.sequence_length,
                cache=None,
                full_plan=full_plan,
                suffix=suffix,
                prefix_cache=prefix_cache,
                mode="capture",
            )
        if mode == "suffix":
            dummy_segments = (
                (0, 1, ((0, 1),), (), None),
                *((s, e, ((s, e),), (), None) for s, e, _ in suffix.noisy_segments),
            )
            return cls(
                segments=dummy_segments,
                sequence_length=suffix.suffix_rows,
                cache=None,
                full_plan=full_plan,
                suffix=suffix,
                prefix_cache=prefix_cache,
                mode="suffix",
            )
        raise ValueError(f"unknown joint segment run mode {mode!r}")


def _use_cudnn_w6(query: Any) -> bool:
    import torch

    if query.device.type != "cuda" or query.dtype != torch.bfloat16:
        return False
    from . import fast_attention as _fa
    from . import w6_attention as _w6

    return _w6.segments_enabled() and _fa.cudnn_enabled()


def _run_joint_prefix_attention(
    query: Any, key: Any, value: Any, run: H3JointSegmentRun, layer: int
) -> Any:
    import torch

    if torch.is_grad_enabled():
        raise RuntimeError("joint Stage1 prefix reuse runs only in detached evaluations")
    assert run.full_plan is not None and run.suffix is not None and run.prefix_cache is not None
    if run.mode == "capture":
        out = segment_attention(query, key, value, run.full_plan, layer)
        run.prefix_cache.layers[layer] = {
            (a, b): (key[:, a:b].detach().clone(), value[:, a:b].detach().clone())
            for a, b in run.suffix.required_cached_spans
        }
        REUSE_COUNTERS["captured_layers"] += 1
        return out

    if int(query.shape[1]) != run.suffix.suffix_rows:
        raise ValueError("joint Stage1 suffix evaluation does not match suffix rows")
    cached_map = run.prefix_cache.layers[layer]
    noisy_start = run.suffix.noisy_start
    use_cudnn = _use_cudnn_w6(query)
    scale = query.shape[-1] ** -0.5

    if query.device.type == "cuda" and not use_cudnn:
        from .fast_attention import attention as _attention

        def fallback_attend(q, k, v):
            return _attention(q.contiguous(), k.contiguous(), v.contiguous())
    elif not use_cudnn:

        def fallback_attend(q, k, v):
            return torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            ).transpose(1, 2)

    out = torch.empty_like(query)
    out[:, 0:1].copy_(value[:, 0:1])
    for start, stop, tagged_spans in run.suffix.noisy_segments:
        keys, values = [], []
        for is_cached, sa, sb in tagged_spans:
            if is_cached:
                ck, cv = cached_map[(sa, sb)]
                keys.append(ck)
                values.append(cv)
            else:
                lo = 1 + sa - noisy_start
                hi = 1 + sb - noisy_start
                keys.append(key[:, lo:hi])
                values.append(value[:, lo:hi])
        k_seg = keys[0] if len(keys) == 1 else torch.cat(keys, dim=1)
        v_seg = values[0] if len(values) == 1 else torch.cat(values, dim=1)
        if use_cudnn:
            result = torch.ops.aten._scaled_dot_product_cudnn_attention(
                query[:, start:stop].transpose(1, 2),
                k_seg.transpose(1, 2),
                v_seg.transpose(1, 2),
                None,
                True,
                0.0,
                False,
                False,
                scale=scale,
            )
            out[:, start:stop].copy_(result[0].transpose(1, 2))
        else:
            out[:, start:stop].copy_(fallback_attend(query[:, start:stop], k_seg, v_seg))
    REUSE_COUNTERS["suffix_layers"] += 1
    return out


def _flash_varlen_backend() -> Any:
    """Return ``(fai, fwd_params, bwd_params, dense_fwd_params, dense_bwd_params)`` if available."""
    import inspect

    try:
        from flash_attn import flash_attn_interface as fai
    except (ImportError, ModuleNotFoundError):
        return None
    if not all(
        hasattr(fai, name)
        for name in (
            "_flash_attn_forward",
            "_flash_attn_backward",
            "_flash_attn_varlen_forward",
            "_flash_attn_varlen_backward",
        )
    ):
        return None
    return (
        fai,
        frozenset(inspect.signature(fai._flash_attn_varlen_forward).parameters),
        frozenset(inspect.signature(fai._flash_attn_varlen_backward).parameters),
        frozenset(inspect.signature(fai._flash_attn_forward).parameters),
        frozenset(inspect.signature(fai._flash_attn_backward).parameters),
    )


def _call_filtered(fn: Any, allowed: frozenset[str], kwargs: dict[str, Any]) -> Any:
    return fn(**{k: v for k, v in kwargs.items() if k in allowed})


def _dense_branch_fwd(q: Any, k: Any, v: Any, *, use_flash: bool) -> tuple[Any, Any]:
    """Return ``(out [B,Q,H,D], lse [B,H,Q] FP32)`` for fixed-length Branch A."""
    import torch

    scale = q.shape[-1] ** -0.5
    if use_flash:
        backend = _flash_varlen_backend()
        assert backend is not None
        fai, _, _, dense_fwd_params, _ = backend
        res = _call_filtered(
            fai._flash_attn_forward,
            dense_fwd_params,
            {
                "q": q,
                "k": k,
                "v": v,
                "dropout_p": 0.0,
                "softmax_scale": scale,
                "causal": False,
                "window_size": (-1, -1),
                "window_size_left": -1,
                "window_size_right": -1,
                "softcap": 0.0,
                "alibi_slopes": None,
                "return_softmax": False,
            },
        )
        # FlashAttention-2 returns (out, softmax_lse, ...) or 8-tuple with softmax_lse at [5].
        if isinstance(res, tuple) and len(res) >= 6 and res[5].ndim == 3:
            return res[0], res[5].float()
        return res[0], res[1].float()

    # Exact FP32 reference kernel (supports CPU / FP32 / FP64 / BF16 without flash_attn).
    qf = q.transpose(1, 2).float()  # [B, H, Q, D]
    kf = k.transpose(1, 2).float()  # [B, H, K, D]
    vf = v.transpose(1, 2).float()  # [B, H, K, D]
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale  # [B, H, Q, K]
    lse = torch.logsumexp(scores, dim=-1)  # [B, H, Q]
    probs = torch.exp(scores - lse.unsqueeze(-1))
    out = torch.matmul(probs, vf).transpose(1, 2).to(q.dtype)
    return out, lse


def _dense_branch_bwd(
    dout: Any,
    q: Any,
    k: Any,
    v: Any,
    out_global: Any,
    lse_global_bhq: Any,
    *,
    use_flash: bool,
) -> tuple[Any, Any, Any]:
    """Exact global-LSE backward for Branch A using ``(dout, out_global, lse_global)``."""
    import torch

    scale = q.shape[-1] ** -0.5
    if use_flash:
        backend = _flash_varlen_backend()
        assert backend is not None
        fai, _, _, _, dense_bwd_params = backend
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        _call_filtered(
            fai._flash_attn_backward,
            dense_bwd_params,
            {
                "dout": dout.contiguous(),
                "q": q,
                "k": k,
                "v": v,
                "out": out_global.contiguous(),
                "softmax_lse": lse_global_bhq.contiguous(),
                "dq": dq,
                "dk": dk,
                "dv": dv,
                "dropout_p": 0.0,
                "softmax_scale": scale,
                "causal": False,
                "window_size": (-1, -1),
                "window_size_left": -1,
                "window_size_right": -1,
                "softcap": 0.0,
                "alibi_slopes": None,
                "deterministic": torch.are_deterministic_algorithms_enabled(),
                "rng_state": None,
            },
        )
        return dq, dk, dv

    qf = q.transpose(1, 2).float()  # [B, H, Q, D]
    kf = k.transpose(1, 2).float()  # [B, H, K, D]
    vf = v.transpose(1, 2).float()
    gf = dout.transpose(1, 2).float()  # [B, H, Q, D]
    of = out_global.transpose(1, 2).float()  # [B, H, Q, D]
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    probs_global = torch.exp(scores - lse_global_bhq.unsqueeze(-1))  # w_0 * p_0 in FP32
    dv = torch.matmul(probs_global.transpose(-1, -2), gf).transpose(1, 2).to(v.dtype)
    delta = (gf * of).sum(dim=-1, keepdim=True)  # [B, H, Q, 1]
    ds = probs_global * (torch.matmul(gf, vf.transpose(-1, -2)) - delta) * scale
    dq = torch.matmul(ds, kf).transpose(1, 2).float()
    dk = torch.matmul(ds.transpose(-1, -2), qf).transpose(1, 2).to(k.dtype)
    return dq, dk, dv


def _varlen_routed_fwd(
    q_routed: Any,
    k_packed: Any,
    v_packed: Any,
    cu_q: Any,
    cu_k: Any,
    max_q: int,
    max_k: int,
    *,
    use_flash: bool,
) -> tuple[Any, Any]:
    """Return ``(out_routed [N_r,1,D], lse_routed [N_r] FP32)`` across non-empty buckets."""
    import torch

    scale = q_routed.shape[-1] ** -0.5
    if use_flash:
        backend = _flash_varlen_backend()
        assert backend is not None
        fai, fwd_params, _, _, _ = backend
        res = _call_filtered(
            fai._flash_attn_varlen_forward,
            fwd_params,
            {
                "q": q_routed,
                "k": k_packed,
                "v": v_packed,
                "cu_seqlens_q": cu_q,
                "cu_seqlens_k": cu_k,
                "max_seqlen_q": int(max_q),
                "max_seqlen_k": int(max_k),
                "dropout_p": 0.0,
                "softmax_scale": scale,
                "causal": False,
                "window_size": (-1, -1),
                "window_size_left": -1,
                "window_size_right": -1,
                "softcap": 0.0,
                "alibi_slopes": None,
                "return_softmax": False,
                "block_table": None,
            },
        )
        if isinstance(res, tuple) and len(res) >= 6 and res[5].ndim >= 2:
            lse = res[5].float().reshape(-1)[: q_routed.shape[0]]
            return res[0], lse
        lse = res[1].float().reshape(-1)[: q_routed.shape[0]]
        return res[0], lse

    out = torch.empty_like(q_routed)
    lse = torch.empty((q_routed.shape[0],), device=q_routed.device, dtype=torch.float32)
    q_bounds = cu_q.tolist()
    k_bounds = cu_k.tolist()
    for g in range(len(q_bounds) - 1):
        qa, qb = q_bounds[g], q_bounds[g + 1]
        ka, kb = k_bounds[g], k_bounds[g + 1]
        qg = q_routed[qa:qb, 0].float()  # [Qg, D]
        kg = k_packed[ka:kb, 0].float()  # [Kg, D]
        vg = v_packed[ka:kb, 0].float()
        scores = torch.matmul(qg, kg.transpose(0, 1)) * scale
        lg = torch.logsumexp(scores, dim=-1)
        pg = torch.exp(scores - lg.unsqueeze(-1))
        out[qa:qb, 0] = torch.matmul(pg, vg).to(q_routed.dtype)
        lse[qa:qb] = lg
    return out, lse


def _varlen_routed_bwd(
    dout_routed: Any,
    q_routed: Any,
    k_packed: Any,
    v_packed: Any,
    out_global_routed: Any,
    lse_global_routed: Any,
    cu_q: Any,
    cu_k: Any,
    max_q: int,
    max_k: int,
    *,
    use_flash: bool,
) -> tuple[Any, Any, Any]:
    """Exact global-LSE backward across non-empty routed buckets."""
    import torch

    scale = q_routed.shape[-1] ** -0.5
    if use_flash:
        backend = _flash_varlen_backend()
        assert backend is not None
        fai, _, bwd_params, _, _ = backend
        dq = torch.empty_like(q_routed)
        dk = torch.empty_like(k_packed)
        dv = torch.empty_like(v_packed)
        _call_filtered(
            fai._flash_attn_varlen_backward,
            bwd_params,
            {
                "dout": dout_routed.contiguous(),
                "q": q_routed,
                "k": k_packed,
                "v": v_packed,
                "out": out_global_routed.contiguous(),
                "softmax_lse": lse_global_routed.reshape(1, -1).contiguous(),
                "dq": dq,
                "dk": dk,
                "dv": dv,
                "cu_seqlens_q": cu_q,
                "cu_seqlens_k": cu_k,
                "max_seqlen_q": int(max_q),
                "max_seqlen_k": int(max_k),
                "dropout_p": 0.0,
                "softmax_scale": scale,
                "causal": False,
                "window_size": (-1, -1),
                "window_size_left": -1,
                "window_size_right": -1,
                "softcap": 0.0,
                "alibi_slopes": None,
                "deterministic": torch.are_deterministic_algorithms_enabled(),
                "rng_state": None,
            },
        )
        return dq.float(), dk, dv

    dq = torch.empty(
        (q_routed.shape[0], 1, q_routed.shape[-1]),
        device=q_routed.device,
        dtype=torch.float32,
    )
    dk = torch.empty_like(k_packed)
    dv = torch.empty_like(v_packed)
    q_bounds = cu_q.tolist()
    k_bounds = cu_k.tolist()
    for g in range(len(q_bounds) - 1):
        qa, qb = q_bounds[g], q_bounds[g + 1]
        ka, kb = k_bounds[g], k_bounds[g + 1]
        qg = q_routed[qa:qb, 0].float()
        kg = k_packed[ka:kb, 0].float()
        vg = v_packed[ka:kb, 0].float()
        gg = dout_routed[qa:qb, 0].float()
        og = out_global_routed[qa:qb, 0].float()
        lg = lse_global_routed[qa:qb].unsqueeze(-1)
        scores = torch.matmul(qg, kg.transpose(0, 1)) * scale
        pg = torch.exp(scores - lg)
        dv[ka:kb, 0] = torch.matmul(pg.transpose(0, 1), gg).to(v_packed.dtype)
        delta = (gg * og).sum(dim=-1, keepdim=True)
        ds = pg * (torch.matmul(gg, vg.transpose(0, 1)) - delta) * scale
        dq[qa:qb, 0] = torch.matmul(ds, kg)
        dk[ka:kb, 0] = torch.matmul(ds.transpose(0, 1), qg).to(k_packed.dtype)
    return dq, dk, dv


def routed_history_attention(
    q_seg: Any,
    k_base: Any,
    v_base: Any,
    cand_kv: list[tuple[Any, Any]],
    *,
    top_k: int,
    use_flash: bool | None = None,
) -> Any:
    """Two-branch MoBA Log-Sum-Exp hybrid routed attention (arXiv:2512.15702 Sec. 3.3).

    * Branch A: every query token attends to ``(k_base, v_base)`` (conditions + own chunk).
    * Branch B: each ``(batch, query, head)`` routes via parameter-free mean-pooled key
      descriptors to its top-``k`` candidate history chunks; queries are inverted into
      per-``(chunk, batch, head)`` buckets without duplicating keys and fused with Branch A
      through exact FP32 Log-Sum-Exp alignment.
    """
    import torch

    num_cands = len(cand_kv)
    if num_cands <= top_k:
        all_k = [k_base, *(ck for ck, _ in cand_kv)]
        all_v = [v_base, *(cv for _, cv in cand_kv)]
        k_cat = torch.cat(all_k, dim=1).contiguous()
        v_cat = torch.cat(all_v, dim=1).contiguous()
        if q_seg.device.type == "cuda":
            from .fast_attention import attention as _attention

            return _attention(q_seg.contiguous(), k_cat, v_cat)
        return torch.nn.functional.scaled_dot_product_attention(
            q_seg.transpose(1, 2), k_cat.transpose(1, 2), v_cat.transpose(1, 2)
        ).transpose(1, 2)

    with torch.no_grad():
        descriptors = torch.stack([ck.float().mean(dim=1) for ck, _ in cand_kv], dim=1)
        scores = torch.einsum("bqhd,bchd->bqhc", q_seg.float(), descriptors)
        topk_indices = scores.topk(top_k, dim=-1).indices  # [B, Q, H, top_k]

    if use_flash is None:
        use_flash = (
            q_seg.device.type == "cuda"
            and q_seg.dtype in {torch.bfloat16, torch.float16}
            and _flash_varlen_backend() is not None
        )

    class _MoBARoutedFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, q: Any, kb: Any, vb: Any, *flat_cands: Any) -> Any:
            q_c = q.contiguous()
            kb_c = kb.contiguous()
            vb_c = vb.contiguous()
            cand_k = [flat_cands[2 * i].contiguous() for i in range(num_cands)]
            cand_v = [flat_cands[2 * i + 1].contiguous() for i in range(num_cands)]

            bsz, q_len, heads, dim = q_c.shape
            out_0, lse_0_bhq = _dense_branch_fwd(q_c, kb_c, vb_c, use_flash=bool(use_flash))
            lse_0 = lse_0_bhq.permute(0, 2, 1).unsqueeze(-1)  # [B, Q, H, 1]

            b_idx = torch.arange(bsz, device=q_c.device).view(bsz, 1, 1, 1)
            h_idx = torch.arange(heads, device=q_c.device).view(1, 1, heads, 1)
            bucket_ids = ((topk_indices * bsz + b_idx) * heads + h_idx).reshape(-1)
            total_buckets = num_cands * bsz * heads
            order = torch.argsort(bucket_ids)
            q_parent = torch.div(order, top_k, rounding_mode="floor")
            q_flat = q_c.reshape(bsz * q_len * heads, 1, dim)
            q_routed = q_flat.index_select(0, q_parent).contiguous()

            counts_q = torch.bincount(bucket_ids, minlength=total_buckets)
            nonempty_mask = counts_q > 0
            active_buckets = torch.nonzero(nonempty_mask, as_tuple=False).reshape(-1)
            active_counts_q = counts_q.index_select(0, active_buckets)

            cand_lengths = [ck.shape[1] for ck in cand_k]
            all_k_blocks = (
                torch.cat(
                    [
                        ck.permute(0, 2, 1, 3).reshape(bsz * heads, ck.shape[1], dim)
                        for ck in cand_k
                    ],
                    dim=0,
                )
                if len(set(cand_lengths)) == 1
                else None
            )

            if all_k_blocks is not None:
                L_const = cand_lengths[0]
                k_packed = (
                    all_k_blocks.index_select(0, active_buckets).reshape(-1, 1, dim).contiguous()
                )
                all_v_blocks = torch.cat(
                    [cv.permute(0, 2, 1, 3).reshape(bsz * heads, L_const, dim) for cv in cand_v],
                    dim=0,
                )
                v_packed = (
                    all_v_blocks.index_select(0, active_buckets).reshape(-1, 1, dim).contiguous()
                )
                active_counts_k = torch.full_like(active_counts_q, L_const)
            else:
                k_pieces, v_pieces, k_lens = [], [], []
                active_set = set(active_buckets.tolist())
                for m in range(num_cands):
                    lm = cand_lengths[m]
                    km_bh = cand_k[m].permute(0, 2, 1, 3).reshape(bsz * heads, lm, dim)
                    vm_bh = cand_v[m].permute(0, 2, 1, 3).reshape(bsz * heads, lm, dim)
                    base_g = m * bsz * heads
                    for bh in range(bsz * heads):
                        if (base_g + bh) in active_set:
                            k_pieces.append(km_bh[bh])
                            v_pieces.append(vm_bh[bh])
                            k_lens.append(lm)
                k_packed = torch.cat(k_pieces, dim=0).unsqueeze(1).contiguous()
                v_packed = torch.cat(v_pieces, dim=0).unsqueeze(1).contiguous()
                active_counts_k = torch.tensor(k_lens, device=q_c.device, dtype=torch.long)

            cu_q = torch.zeros((active_counts_q.numel() + 1,), device=q_c.device, dtype=torch.int32)
            cu_q[1:] = active_counts_q.cumsum(0).to(torch.int32)
            cu_k = torch.zeros((active_counts_k.numel() + 1,), device=q_c.device, dtype=torch.int32)
            cu_k[1:] = active_counts_k.cumsum(0).to(torch.int32)
            max_q = int(active_counts_q.max().item())
            max_k = int(active_counts_k.max().item())

            out_routed_sorted, lse_routed_sorted = _varlen_routed_fwd(
                q_routed,
                k_packed,
                v_packed,
                cu_q,
                cu_k,
                max_q,
                max_k,
                use_flash=bool(use_flash),
            )
            inv_order = torch.empty_like(order)
            inv_order[order] = torch.arange(order.numel(), device=order.device)
            out_cands = out_routed_sorted.index_select(0, inv_order).reshape(
                bsz, q_len, heads, top_k, dim
            )
            lse_cands = lse_routed_sorted.index_select(0, inv_order).reshape(
                bsz, q_len, heads, top_k
            )

            all_lse = torch.cat((lse_0, lse_cands), dim=-1)  # [B, Q, H, 1 + top_k]
            lse_global = torch.logsumexp(all_lse, dim=-1)  # [B, Q, H]
            weights = torch.exp(all_lse - lse_global.unsqueeze(-1))
            all_out = torch.cat((out_0.unsqueeze(-2), out_cands), dim=-2)
            out_global = (weights.unsqueeze(-1) * all_out.float()).sum(dim=-2).to(q_c.dtype)

            ctx.save_for_backward(
                q_c,
                kb_c,
                vb_c,
                q_routed,
                k_packed,
                v_packed,
                out_global,
                lse_global,
                q_parent,
                active_buckets,
                cu_q,
                cu_k,
            )
            ctx.cand_lengths = tuple(cand_lengths)
            ctx.max_q = max_q
            ctx.max_k = max_k
            ctx.use_flash = bool(use_flash)
            return out_global

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, ...]:
            (
                q_c,
                kb_c,
                vb_c,
                q_routed,
                k_packed,
                v_packed,
                out_global,
                lse_global,
                q_parent,
                active_buckets,
                cu_q,
                cu_k,
            ) = ctx.saved_tensors
            bsz, q_len, heads, dim = q_c.shape
            grad_c = grad_out.contiguous()
            lse_global_bhq = lse_global.permute(0, 2, 1).contiguous()

            dq_base, dk_base, dv_base = _dense_branch_bwd(
                grad_c,
                q_c,
                kb_c,
                vb_c,
                out_global,
                lse_global_bhq,
                use_flash=ctx.use_flash,
            )

            grad_flat = grad_c.reshape(bsz * q_len * heads, 1, dim)
            out_flat = out_global.reshape(bsz * q_len * heads, 1, dim)
            lse_flat = lse_global.reshape(bsz * q_len * heads)
            dout_routed = grad_flat.index_select(0, q_parent).contiguous()
            out_routed_global = out_flat.index_select(0, q_parent).contiguous()
            lse_routed_global = lse_flat.index_select(0, q_parent).contiguous()

            dq_routed_f32, dk_packed, dv_packed = _varlen_routed_bwd(
                dout_routed,
                q_routed,
                k_packed,
                v_packed,
                out_routed_global,
                lse_routed_global,
                cu_q,
                cu_k,
                ctx.max_q,
                ctx.max_k,
                use_flash=ctx.use_flash,
            )

            dq_accum = dq_base.float().reshape(bsz * q_len * heads, 1, dim)
            dq_accum.index_add_(0, q_parent, dq_routed_f32)
            dq_total = dq_accum.reshape(bsz, q_len, heads, dim).to(q_c.dtype)

            cand_lengths = ctx.cand_lengths
            dk_cands = [
                torch.zeros((bsz, lm, heads, dim), device=q_c.device, dtype=kb_c.dtype)
                for lm in cand_lengths
            ]
            dv_cands = [
                torch.zeros((bsz, lm, heads, dim), device=q_c.device, dtype=vb_c.dtype)
                for lm in cand_lengths
            ]
            k_bounds = cu_k.tolist()
            active_list = active_buckets.tolist()
            for idx_g, g in enumerate(active_list):
                ka, kb_end = k_bounds[idx_g], k_bounds[idx_g + 1]
                m = g // (bsz * heads)
                rem = g % (bsz * heads)
                b = rem // heads
                h = rem % heads
                dk_cands[m][b, :, h, :] = dk_packed[ka:kb_end, 0]
                dv_cands[m][b, :, h, :] = dv_packed[ka:kb_end, 0]

            flat_grads: list[Any] = []
            for dkm, dvm in zip(dk_cands, dv_cands, strict=True):
                flat_grads.extend((dkm, dvm))
            return (dq_total, dk_base, dv_base, *flat_grads)

    flat_inputs: list[Any] = []
    for ck, cv in cand_kv:
        flat_inputs.extend((ck, cv))
    return _MoBARoutedFn.apply(q_seg, k_base, v_base, *flat_inputs)


def segment_attention(query: Any, key: Any, value: Any, plan: H3SegmentPlan, layer: int) -> Any:
    """``[B, S, H, D]`` attention over full sequence / local heads (after any Ulysses
    exchange), segment by segment."""
    import torch

    if isinstance(plan, H3JointSegmentRun):
        return _run_joint_prefix_attention(query, key, value, plan, layer)

    if int(query.shape[1]) != plan.sequence_length:
        raise ValueError(
            f"segment plan covers {plan.sequence_length} rows, attention got {query.shape[1]}"
        )

    if plan.cache is None and not plan.routed_history and _use_cudnn_w6(query):
        from . import w6_attention as _w6

        w6_plan = _w6.H3W6Plan(
            [(start, stop, spans) for start, stop, spans, _, _ in plan.segments],
            plan.sequence_length,
        )
        return _w6.w6_attention(query, key, value, w6_plan)

    if query.device.type == "cuda":
        from .fast_attention import attention as _attention

        def flash_attn_func(q, k, v, dropout_p=0.0, causal=False):
            return _attention(q, k, v)
    else:

        def flash_attn_func(q, k, v, dropout_p=0.0, causal=False):
            out = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            )
            return out.transpose(1, 2)

    routing_by_seg = dict(plan.routed_history) if plan.routed_history else {}
    outputs = []
    for seg_idx, (start, stop, spans, cached, commit) in enumerate(plan.segments):
        keys = [key[:, a:b] for a, b in spans]
        values = [value[:, a:b] for a, b in spans]
        for chunk in cached:
            k, v = plan.cache.get(layer, chunk)
            keys.append(k)
            values.append(v)
        k_cat = keys[0] if len(keys) == 1 else torch.cat(keys, dim=1)
        v_cat = values[0] if len(values) == 1 else torch.cat(values, dim=1)
        routing = routing_by_seg.get(seg_idx)
        if routing is None:
            outputs.append(
                flash_attn_func(
                    query[:, start:stop].contiguous(),
                    k_cat.contiguous(),
                    v_cat.contiguous(),
                    dropout_p=0.0,
                    causal=False,
                )
            )
        else:
            cand_kv = [(key[:, a:b], value[:, a:b]) for a, b in routing.candidate_spans]
            for chunk in routing.candidate_cached:
                cand_kv.append(plan.cache.get(layer, chunk))
            outputs.append(
                routed_history_attention(
                    query[:, start:stop].contiguous(),
                    k_cat.contiguous(),
                    v_cat.contiguous(),
                    cand_kv,
                    top_k=routing.top_k,
                )
            )
        if commit is not None:
            plan.cache.put(layer, commit, key[:, start:stop], value[:, start:stop])
    return torch.cat(outputs, dim=1)


__all__ = [
    "REUSE_COUNTERS",
    "H3ChunkKVCache",
    "H3JointPrefixCache",
    "H3JointSegmentRun",
    "H3JointSuffix",
    "H3SegmentPlan",
    "H3SegmentRouting",
    "joint_prefix_reuse_enabled",
    "routed_history_attention",
    "segment_attention",
]
