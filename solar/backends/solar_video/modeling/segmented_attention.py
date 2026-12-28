"""Blockwise causal segmented attention, chunk KV cache, prefix reuse, and top-k history routing."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import numpy as np

_FLEX_ATTN_FN: Any = False
_BLOCK_MASK_CACHE: dict[tuple[Any, ...], Any] = {}

_SPEEDUP_ON = os.environ.get("SOLAR_VIDEO_SPEEDUP", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
_PREFIX_REUSE = _SPEEDUP_ON and os.environ.get(
    "SOLAR_VIDEO_STAGE1_PREFIX_REUSE", "1"
).strip().lower() not in {"0", "false", "no", "off"}
_RAW_BACKEND = os.environ.get("SOLAR_VIDEO_ATTENTION", "").strip().lower()
_ATTENTION_BACKEND = (
    _RAW_BACKEND if _RAW_BACKEND in {"cudnn", "flash"} else ("cudnn" if _SPEEDUP_ON else "flash")
)

REUSE_COUNTERS: dict[str, int] = {"captured_layers": 0, "suffix_layers": 0}


def stage1_prefix_reuse_enabled() -> bool:
    """Return True when Stage 1 detached AnyFlow prefix KV reuse is active."""

    return bool(_PREFIX_REUSE)


def attention_backend() -> str:
    return _ATTENTION_BACKEND


def configure_segmented_attention(
    *,
    prefix_reuse: bool,
    attention_backend: str = "cudnn",
) -> None:
    """Configure Stage 1 prefix KV reuse and CUDA dense SDPA backend in-process."""

    global _PREFIX_REUSE, _ATTENTION_BACKEND
    _PREFIX_REUSE = bool(prefix_reuse)
    backend = str(attention_backend).strip().lower()
    if backend not in {"cudnn", "flash"}:
        raise ValueError(f"attention_backend must be 'cudnn' or 'flash', got {attention_backend!r}")
    _ATTENTION_BACKEND = backend


def _get_compiled_flex_attention() -> Any:
    global _FLEX_ATTN_FN
    if _FLEX_ATTN_FN is not False:
        return _FLEX_ATTN_FN
    if os.environ.get("SOLAR_VIDEO_FLEX_ATTENTION", "0") != "1":
        _FLEX_ATTN_FN = None
        return None
    try:
        import torch
        from torch.nn.attention.flex_attention import flex_attention

        _FLEX_ATTN_FN = torch.compile(flex_attention, dynamic=False)
    except Exception:
        _FLEX_ATTN_FN = None
    return _FLEX_ATTN_FN


def _flex_block_diagonal_attention(
    query: Any,
    key: Any,
    value: Any,
    doc_spans: tuple[tuple[int, int], ...],
    active_tokens: int,
    total_tokens: int,
) -> Any | None:
    import torch

    flex_fn = _get_compiled_flex_attention()
    if flex_fn is None or query.shape[0] != 1 or active_tokens < 128:
        return None
    try:
        from torch.nn.attention.flex_attention import create_block_mask

        pad_act = ((active_tokens + 127) // 128) * 128
        pad_act = min(pad_act, total_tokens) if total_tokens >= pad_act else pad_act
        cache_key = ("doc", query.device, pad_act, doc_spans)
        block_mask = _BLOCK_MASK_CACHE.get(cache_key)
        if block_mask is None:
            doc_ids = torch.full((pad_act,), -1, device=query.device, dtype=torch.int32)
            for idx, (s, e) in enumerate(doc_spans):
                doc_ids[s:e] = idx

            def doc_mask(_b: Any, _h: Any, q_idx: Any, kv_idx: Any) -> Any:
                qd = doc_ids[q_idx]
                return (qd >= 0) & (qd == doc_ids[kv_idx])

            block_mask = create_block_mask(
                doc_mask, B=1, H=1, Q_LEN=pad_act, KV_LEN=pad_act, device=query.device
            )
            if len(_BLOCK_MASK_CACHE) >= 64:
                _BLOCK_MASK_CACHE.clear()
            _BLOCK_MASK_CACHE[cache_key] = block_mask

        if pad_act <= total_tokens:
            q_in = query[:, :pad_act].transpose(1, 2).contiguous()
            k_in = key[:, :pad_act].transpose(1, 2).contiguous()
            v_in = value[:, :pad_act].transpose(1, 2).contiguous()
        else:
            extra = pad_act - total_tokens
            pad_z = query.new_zeros((1, extra, query.shape[2], query.shape[3]))
            q_in = torch.cat((query, pad_z), dim=1).transpose(1, 2).contiguous()
            k_in = torch.cat((key, pad_z), dim=1).transpose(1, 2).contiguous()
            v_in = torch.cat((value, pad_z), dim=1).transpose(1, 2).contiguous()

        out = flex_fn(q_in, k_in, v_in, block_mask=block_mask).transpose(1, 2)
        out_act = out[:, :active_tokens]
        if active_tokens < total_tokens:
            tail = query.new_zeros(
                (1, total_tokens - active_tokens, query.shape[2], query.shape[3])
            )
            return torch.cat((out_act, tail), dim=1)
        return out_act
    except Exception:
        return None


def _flex_segment_attention(
    query: Any,
    key: Any,
    value: Any,
    plan: SegmentPlan,
) -> Any | None:
    import torch

    if plan.cache is not None or plan.routed_history or query.shape[0] != 1:
        return None
    if len(plan.segments) < 4 or plan.sequence_length < 256:
        return None
    for _s, _e, spans, cached, commit in plan.segments:
        if cached or commit is not None or len(spans) > 2:
            return None
    flex_fn = _get_compiled_flex_attention()
    if flex_fn is None:
        return None
    try:
        from torch.nn.attention.flex_attention import create_block_mask

        active_end = max(stop for _start, stop, *_ in plan.segments)
        total_tokens = int(plan.sequence_length)
        pad_act = ((active_end + 127) // 128) * 128
        sig = tuple((s, e, sp) for s, e, sp, _c, _m in plan.segments)
        cache_key = ("seg", query.device, pad_act, sig)
        block_mask = _BLOCK_MASK_CACHE.get(cache_key)
        if block_mask is None:
            seg_of_q = torch.full((pad_act,), 0, device=query.device, dtype=torch.int32)
            valid_q = torch.zeros((pad_act,), device=query.device, dtype=torch.bool)
            n_seg = len(plan.segments)
            s0_lo = torch.full((n_seg,), pad_act + 1, device=query.device, dtype=torch.int32)
            s0_hi = torch.full((n_seg,), -1, device=query.device, dtype=torch.int32)
            s1_lo = torch.full((n_seg,), pad_act + 1, device=query.device, dtype=torch.int32)
            s1_hi = torch.full((n_seg,), -1, device=query.device, dtype=torch.int32)
            for idx, (qs, qe, spans, _c, _m) in enumerate(plan.segments):
                seg_of_q[qs:qe] = idx
                valid_q[qs:qe] = True
                if len(spans) >= 1:
                    s0_lo[idx] = spans[0][0]
                    s0_hi[idx] = spans[0][1]
                if len(spans) >= 2:
                    s1_lo[idx] = spans[1][0]
                    s1_hi[idx] = spans[1][1]

            def seg_mask(_b: Any, _h: Any, q_idx: Any, kv_idx: Any) -> Any:
                sid = seg_of_q[q_idx]
                in0 = (kv_idx >= s0_lo[sid]) & (kv_idx < s0_hi[sid])
                in1 = (kv_idx >= s1_lo[sid]) & (kv_idx < s1_hi[sid])
                return valid_q[q_idx] & (in0 | in1)

            block_mask = create_block_mask(
                seg_mask, B=1, H=1, Q_LEN=pad_act, KV_LEN=pad_act, device=query.device
            )
            if len(_BLOCK_MASK_CACHE) >= 64:
                _BLOCK_MASK_CACHE.clear()
            _BLOCK_MASK_CACHE[cache_key] = block_mask

        if pad_act <= total_tokens:
            q_in = query[:, :pad_act].transpose(1, 2).contiguous()
            k_in = key[:, :pad_act].transpose(1, 2).contiguous()
            v_in = value[:, :pad_act].transpose(1, 2).contiguous()
        else:
            extra = pad_act - total_tokens
            pad_z = query.new_zeros((1, extra, query.shape[2], query.shape[3]))
            q_in = torch.cat((query, pad_z), dim=1).transpose(1, 2).contiguous()
            k_in = torch.cat((key, pad_z), dim=1).transpose(1, 2).contiguous()
            v_in = torch.cat((value, pad_z), dim=1).transpose(1, 2).contiguous()

        out = flex_fn(q_in, k_in, v_in, block_mask=block_mask).transpose(1, 2)
        out_act = out[:, :active_end]
        if active_end < total_tokens:
            tail = query.new_zeros((1, total_tokens - active_end, query.shape[2], query.shape[3]))
            return torch.cat((out_act, tail), dim=1)
        return out_act
    except Exception:
        return None


@dataclass(frozen=True)
class SegmentRouting:
    """Optional MoBA-style top-k historical chunk routing for one query segment."""

    top_k: int
    candidate_spans: tuple[tuple[int, int], ...] = ()
    candidate_cached: tuple[int, ...] = ()


class ChunkKVCache:
    """Post-rotary per-layer KV cache used during Stage 1.5 online self-resampling."""

    def __init__(self) -> None:
        self.layers: dict[int, dict[int, tuple[Any, Any]]] = {}

    def put(self, layer: int, chunk: int, key: Any, value: Any) -> None:
        # Clone sliced segment views so full multi-sample packed sub-document buffers
        # ([CONDITION | CLEAN_{k-1} | NOISY_k]) are never pinned in GPU memory.
        self.layers.setdefault(layer, {})[chunk] = (
            key.detach().clone(),
            value.detach().clone(),
        )

    def get(self, layer: int, chunk: int) -> tuple[Any, Any]:
        layer_map = self.layers.get(layer)
        if layer_map is None or chunk not in layer_map:
            raise KeyError(f"ChunkKVCache missing layer={layer}, chunk={chunk}")
        return layer_map[chunk]

    def evict_prefix_range(self, chunk_start: int, chunk_stop: int) -> None:
        """Release cached KV entries whose chunk IDs lie in ``[chunk_start, chunk_stop)``."""

        for layer_map in self.layers.values():
            stale = [cid for cid in layer_map if chunk_start <= cid < chunk_stop]
            for cid in stale:
                del layer_map[cid]

    def clear(self) -> None:
        self.layers.clear()


@dataclass(frozen=True)
class SegmentPlan:
    """Segment-by-segment visibility plan for packed causal AV documents.

    Each entry in ``segments`` is ``(q_start, q_stop, visible_spans, cached_chunks, commit_chunk)``.
    """

    segments: tuple[
        tuple[int, int, tuple[tuple[int, int], ...], tuple[int, ...], int | None],
        ...,
    ]
    sequence_length: int
    cache: ChunkKVCache | None = None
    routed_history: tuple[tuple[int, SegmentRouting], ...] = ()


def _split_span(
    start: int,
    stop: int,
    noisy_start: int,
    noisy_stop: int,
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


class CausalSuffix:
    """Static noisy-row suffix description for detached Stage 1 AnyFlow evaluations."""

    __slots__ = (
        "audio_indices",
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

        roles_np = (
            layout.roles.detach().to("cpu", torch.long).numpy()
            if torch.is_tensor(layout.roles)
            else np.asarray(layout.roles, dtype=np.int64)
        )
        noisy_idx = np.flatnonzero(roles_np == 2)
        if len(noisy_idx) == 0 or int(noisy_idx[-1] - noisy_idx[0] + 1) != len(noisy_idx):
            raise ValueError("Stage 1 prefix reuse requires one contiguous noisy block")
        noisy_start = int(noisy_idx[0])
        noisy_stop = int(noisy_idx[-1]) + 1
        self.noisy_start = noisy_start
        self.noisy_stop = noisy_stop
        self.suffix_rows = 1 + (noisy_stop - noisy_start)

        if layout.plan.routed_history or layout.plan.cache is not None:
            raise ValueError("Stage 1 prefix reuse requires an uncached non-routed SegmentPlan")

        cached_set: set[tuple[int, int]] = set()
        noisy_segments: list[tuple[int, int, tuple[tuple[bool, int, int], ...]]] = []
        for seg_start, seg_stop, spans, cached, commit in layout.plan.segments:
            if cached or commit is not None:
                raise ValueError("Stage 1 prefix reuse requires an uncached SegmentPlan")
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


class CausalPrefixCache:
    """Per-step store of post-rotary non-noisy key/value spans across layers."""

    __slots__ = ("layers",)

    def __init__(self) -> None:
        self.layers: dict[int, dict[tuple[int, int], tuple[Any, Any]]] = {}

    def clear(self) -> None:
        self.layers.clear()


@dataclass(frozen=True)
class CausalSegmentRun(SegmentPlan):
    """Segment plan wrapper for ``capture`` or ``suffix`` detached AnyFlow evaluations."""

    full_plan: SegmentPlan | None = None
    suffix: CausalSuffix | None = None
    prefix_cache: CausalPrefixCache | None = None
    mode: str = "capture"

    @classmethod
    def create(
        cls,
        full_plan: SegmentPlan,
        suffix: CausalSuffix,
        prefix_cache: CausalPrefixCache,
        mode: str,
    ) -> CausalSegmentRun:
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
        raise ValueError(f"unknown CausalSegmentRun mode {mode!r}")


def fast_dense_attention(query: Any, key: Any, value: Any) -> Any:
    """Run cuDNN / FlashAttention-2 SDPA on CUDA half tensors, else PyTorch SDPA.

    Inputs and outputs use sequence-major ``[B, S, H, D]`` layout.
    """

    import torch
    import torch.nn.functional as F

    if query.device.type == "cuda" and query.dtype in (torch.float16, torch.bfloat16):
        if _ATTENTION_BACKEND == "cudnn":
            try:
                from torch.nn.attention import SDPBackend, sdpa_kernel

                with sdpa_kernel(
                    [
                        SDPBackend.CUDNN_ATTENTION,
                        SDPBackend.FLASH_ATTENTION,
                        SDPBackend.EFFICIENT_ATTENTION,
                        SDPBackend.MATH,
                    ]
                ):
                    return F.scaled_dot_product_attention(
                        query.transpose(1, 2),
                        key.transpose(1, 2),
                        value.transpose(1, 2),
                        dropout_p=0.0,
                        is_causal=False,
                    ).transpose(1, 2)
            except Exception:
                pass
        else:
            try:
                from flash_attn import flash_attn_func

                return flash_attn_func(query, key, value, dropout_p=0.0, causal=False)
            except ImportError:
                pass
    out = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        dropout_p=0.0,
        is_causal=False,
    )
    return out.transpose(1, 2)


def _run_causal_prefix_attention(
    query: Any,
    key: Any,
    value: Any,
    run: CausalSegmentRun,
    layer: int,
) -> Any:
    import torch

    if torch.is_grad_enabled():
        raise RuntimeError("Stage 1 prefix reuse is restricted to detached evaluations")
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
        raise ValueError(
            f"Stage 1 suffix evaluation expects {run.suffix.suffix_rows} rows, got {query.shape[1]}"
        )
    cached_map = run.prefix_cache.layers[layer]
    noisy_start = run.suffix.noisy_start

    out = torch.empty_like(query)
    out[:, 0:1].copy_(value[:, 0:1])
    for start, stop, tagged_spans in run.suffix.noisy_segments:
        keys: list[Any] = []
        values: list[Any] = []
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
        out[:, start:stop].copy_(fast_dense_attention(query[:, start:stop], k_seg, v_seg))

    REUSE_COUNTERS["suffix_layers"] += 1
    return out


def routed_history_attention(
    q_seg: Any,
    k_base: Any,
    v_base: Any,
    candidates: list[tuple[Any, Any]],
    *,
    top_k: int,
) -> Any:
    """Route each query head to ``top_k`` historical clean chunks by mean-pooled cosine score."""

    import torch

    if not candidates or top_k >= len(candidates):
        all_k = torch.cat([k_base, *(ck for ck, _ in candidates)], dim=1)
        all_v = torch.cat([v_base, *(cv for _, cv in candidates)], dim=1)
        return fast_dense_attention(q_seg, all_k, all_v)

    q_mean = q_seg.float().mean(dim=1)  # [B, H, D]
    scores = torch.stack(
        [(q_mean * ck.float().mean(dim=1)).sum(dim=-1) for ck, _ in candidates],
        dim=-1,
    )  # [B, H, M]
    selected = scores.topk(k=top_k, dim=-1).indices  # [B, H, top_k]

    bsz, _, heads, _ = q_seg.shape
    head_outputs = []
    for b in range(bsz):
        b_heads = []
        for h in range(heads):
            picked = sorted(int(i) for i in selected[b, h].tolist())
            kh = torch.cat(
                [
                    k_base[b : b + 1, :, h : h + 1],
                    *(candidates[i][0][b : b + 1, :, h : h + 1] for i in picked),
                ],
                dim=1,
            )
            vh = torch.cat(
                [
                    v_base[b : b + 1, :, h : h + 1],
                    *(candidates[i][1][b : b + 1, :, h : h + 1] for i in picked),
                ],
                dim=1,
            )
            qh = q_seg[b : b + 1, :, h : h + 1]
            b_heads.append(fast_dense_attention(qh, kh, vh))
        head_outputs.append(torch.cat(b_heads, dim=2))
    return torch.cat(head_outputs, dim=0)


def segment_attention(query: Any, key: Any, value: Any, plan: SegmentPlan, layer: int) -> Any:
    """Execute ``plan`` over ``[B, S, H, D]`` tensors (after any Ulysses head exchange)."""

    import torch

    if isinstance(plan, CausalSegmentRun):
        return _run_causal_prefix_attention(query, key, value, plan, layer)

    if int(query.shape[1]) != plan.sequence_length:
        raise ValueError(f"SegmentPlan expects {plan.sequence_length} rows, got {query.shape[1]}")
    if query.device.type == "cuda" and query.dtype in (torch.float16, torch.bfloat16):
        flex_out = _flex_segment_attention(query, key, value, plan)
        if flex_out is not None:
            return flex_out

    routing_by_seg = dict(plan.routed_history) if plan.routed_history else {}
    outputs = []
    for seg_idx, (start, stop, spans, cached, commit) in enumerate(plan.segments):
        keys = [key[:, a:b] for a, b in spans]
        values = [value[:, a:b] for a, b in spans]
        for chunk_id in cached:
            if plan.cache is None:
                raise RuntimeError("SegmentPlan references cached chunks without a ChunkKVCache")
            ck, cv = plan.cache.get(layer, chunk_id)
            keys.append(ck)
            values.append(cv)
        k_cat = keys[0] if len(keys) == 1 else torch.cat(keys, dim=1)
        v_cat = values[0] if len(values) == 1 else torch.cat(values, dim=1)
        routing = routing_by_seg.get(seg_idx)
        if routing is None:
            outputs.append(
                fast_dense_attention(
                    query[:, start:stop],
                    k_cat,
                    v_cat,
                )
            )
        else:
            cand_kv = [(key[:, a:b], value[:, a:b]) for a, b in routing.candidate_spans]
            for chunk_id in routing.candidate_cached:
                if plan.cache is None:
                    raise RuntimeError("SegmentRouting references cached chunks without cache")
                cand_kv.append(plan.cache.get(layer, chunk_id))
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
            if plan.cache is None:
                raise RuntimeError("SegmentPlan requests KV commit without a ChunkKVCache")
            plan.cache.put(layer, commit, key[:, start:stop], value[:, start:stop])
        del keys, values, k_cat, v_cat
    if not outputs:
        return query.new_zeros(query.shape)
    attended = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
    if int(attended.shape[1]) < plan.sequence_length:
        pad_len = plan.sequence_length - int(attended.shape[1])
        pad = query.new_zeros((query.shape[0], pad_len, query.shape[2], query.shape[3]))
        attended = torch.cat((attended, pad), dim=1)
    return attended


@dataclass(frozen=True)
class PackedDocumentPlan:
    """Block-diagonal multi-sample attention plan with optional trailing padding.

    Each entry in ``doc_spans`` is ``(start, stop)`` inside ``[0, active_tokens)``.
    Tokens in ``[active_tokens, sequence_length)`` are trailing padding rows that
    are never attended to and emit zero attention outputs without spending FLOPs.
    """

    doc_spans: tuple[tuple[int, int], ...]
    active_tokens: int
    sequence_length: int
    max_seqlen: int
    cu_seqlens: Any = None

    def to(self, device: Any) -> PackedDocumentPlan:
        import torch

        if self.cu_seqlens is None:
            return self
        if isinstance(self.cu_seqlens, np.ndarray):
            cu = torch.from_numpy(self.cu_seqlens).to(device=device, dtype=torch.int32)
        elif torch.is_tensor(self.cu_seqlens):
            cu = self.cu_seqlens.to(device=device, dtype=torch.int32)
        else:
            cu = torch.as_tensor(self.cu_seqlens, device=device, dtype=torch.int32)
        return replace(self, cu_seqlens=cu)


def packed_document_attention(
    query: Any,
    key: Any,
    value: Any,
    plan: PackedDocumentPlan,
) -> Any:
    """Execute isolated block-diagonal full self-attention across packed documents."""

    import torch

    if int(query.shape[1]) != plan.sequence_length:
        raise ValueError(
            f"PackedDocumentPlan expects {plan.sequence_length} rows, got {query.shape[1]}"
        )
    used = int(plan.active_tokens)
    total = int(plan.sequence_length)
    if used < 0 or used > total:
        raise ValueError(f"invalid PackedDocumentPlan active_tokens={used} for length={total}")
    if used == 0 or not plan.doc_spans:
        return query.new_zeros(query.shape)
    if len(plan.doc_spans) == 1 and used == total:
        return fast_dense_attention(query, key, value)

    bsz, _, heads, head_dim = query.shape
    if bsz == 1 and query.device.type == "cuda" and query.dtype in (torch.float16, torch.bfloat16):
        try:
            from flash_attn import flash_attn_varlen_func

            if _ATTENTION_BACKEND == "cudnn" and not hasattr(
                getattr(torch.ops, "flash_attn", None), "_flash_attn_varlen_forward"
            ):
                raise ImportError("prefer dispatcher-tracked SDPA for selective AC")

            cu = plan.cu_seqlens
            if cu is None:
                bounds = [0, *(stop for _start, stop in plan.doc_spans)]
                cu = torch.tensor(bounds, device=query.device, dtype=torch.int32)
            elif not torch.is_tensor(cu) or cu.device != query.device or cu.dtype != torch.int32:
                cu = torch.as_tensor(cu, device=query.device, dtype=torch.int32)
            out_act = flash_attn_varlen_func(
                query[0, :used].contiguous(),
                key[0, :used].contiguous(),
                value[0, :used].contiguous(),
                cu,
                cu,
                int(plan.max_seqlen),
                int(plan.max_seqlen),
                dropout_p=0.0,
                causal=False,
            ).unsqueeze(0)
            if used < total:
                pad_rows = query.new_zeros((1, total - used, heads, head_dim))
                return torch.cat((out_act, pad_rows), dim=1)
            return out_act
        except ImportError:
            if os.environ.get("SOLAR_VIDEO_TORCH_VARLEN", "0") == "1":
                try:
                    from torch.nn.attention.varlen import varlen_attn

                    cu = plan.cu_seqlens
                    if cu is None:
                        bounds = [0, *(stop for _start, stop in plan.doc_spans)]
                        cu = torch.tensor(bounds, device=query.device, dtype=torch.int32)
                    elif (
                        not torch.is_tensor(cu)
                        or cu.device != query.device
                        or cu.dtype != torch.int32
                    ):
                        cu = torch.as_tensor(cu, device=query.device, dtype=torch.int32)
                    out_act = varlen_attn(
                        query[0, :used].contiguous(),
                        key[0, :used].contiguous(),
                        value[0, :used].contiguous(),
                        cu,
                        cu,
                        int(plan.max_seqlen),
                        int(plan.max_seqlen),
                    ).unsqueeze(0)
                    if used < total:
                        pad_rows = query.new_zeros((1, total - used, heads, head_dim))
                        return torch.cat((out_act, pad_rows), dim=1)
                    return out_act
                except Exception:
                    pass

    if bsz == 1 and query.device.type == "cuda" and query.dtype in (torch.float16, torch.bfloat16):
        flex_out = _flex_block_diagonal_attention(query, key, value, plan.doc_spans, used, total)
        if flex_out is not None:
            return flex_out

    parts = [
        fast_dense_attention(
            query[:, start:stop],
            key[:, start:stop],
            value[:, start:stop],
        )
        for start, stop in plan.doc_spans
    ]
    if used < total:
        parts.append(query.new_zeros((bsz, total - used, heads, head_dim)))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


__all__ = [
    "REUSE_COUNTERS",
    "CausalPrefixCache",
    "CausalSegmentRun",
    "CausalSuffix",
    "ChunkKVCache",
    "PackedDocumentPlan",
    "SegmentPlan",
    "SegmentRouting",
    "attention_backend",
    "configure_segmented_attention",
    "fast_dense_attention",
    "packed_document_attention",
    "routed_history_attention",
    "segment_attention",
    "stage1_prefix_reuse_enabled",
]
