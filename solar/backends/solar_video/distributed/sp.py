"""Ulysses Sequence Parallelism for heterogeneous packed AV tokens."""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

_SPEEDUP_ON = os.environ.get("SOLAR_VIDEO_SPEEDUP", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
_A2A_FAST = _SPEEDUP_ON and os.environ.get("SOLAR_VIDEO_A2A_FAST", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
_A2A_COPY = _A2A_FAST and os.environ.get("SOLAR_VIDEO_A2A_COPY", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
A2A_COUNTERS: dict[str, int] = {"fast": 0, "copy": 0, "reference": 0}


def configure_fast_all_to_all(*, fast_a2a: bool, a2a_copy: bool) -> None:
    """Configure single-buffer fast Ulysses all-to-all and block transpose in-process."""

    global _A2A_FAST, _A2A_COPY
    _A2A_FAST = bool(fast_a2a)
    _A2A_COPY = bool(fast_a2a and a2a_copy)


@dataclass
class SequenceParallelState:
    sp_size: int = 1
    sp_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    sp_group: Any = None
    dp_group: Any = None
    sequence_lengths: tuple[int, ...] = ()


_STATE = SequenceParallelState()


def sp_state() -> SequenceParallelState:
    return _STATE


def reset_sequence_parallel() -> None:
    global _STATE
    _STATE = SequenceParallelState()


def init_sequence_parallel(sp_size: int = 1) -> SequenceParallelState:
    """Initialize orthogonal Ulysses SP and logical DP process groups."""

    import torch.distributed as dist

    if sp_size < 1:
        raise ValueError(f"sp_size must be >= 1, got {sp_size}")
    if not (dist.is_available() and dist.is_initialized()):
        if sp_size != 1:
            raise RuntimeError("torch.distributed must be initialized when sp_size > 1")
        reset_sequence_parallel()
        return _STATE

    world_size = dist.get_world_size()
    rank = dist.get_rank()
    if world_size % sp_size != 0:
        raise ValueError(f"world_size={world_size} is not divisible by sp_size={sp_size}")
    dp_size = world_size // sp_size
    sp_rank = rank % sp_size
    dp_rank = rank // sp_size

    sp_group = None
    if sp_size > 1:
        for dp_idx in range(dp_size):
            ranks = [dp_idx * sp_size + r for r in range(sp_size)]
            group = dist.new_group(ranks)
            if dp_idx == dp_rank:
                sp_group = group

    dp_group = None
    if dp_size > 1:
        for sp_idx in range(sp_size):
            ranks = [d * sp_size + sp_idx for d in range(dp_size)]
            group = dist.new_group(ranks)
            if sp_idx == sp_rank:
                dp_group = group

    _STATE.sp_size = sp_size
    _STATE.sp_rank = sp_rank
    _STATE.dp_size = dp_size
    _STATE.dp_rank = dp_rank
    _STATE.sp_group = sp_group
    _STATE.dp_group = dp_group
    _STATE.sequence_lengths = ()
    return _STATE


def is_sequence_parallel_enabled() -> bool:
    return _STATE.sp_size > 1


def get_sp_size() -> int:
    return _STATE.sp_size


def get_sp_rank() -> int:
    return _STATE.sp_rank


def get_sp_group() -> Any:
    return _STATE.sp_group


def get_dp_world_size() -> int:
    return _STATE.dp_size


def get_dp_rank() -> int:
    return _STATE.dp_rank


def get_dp_group() -> Any:
    return _STATE.dp_group


def broadcast_sp_tensor(tensor: Any, *, src_sp_rank: int = 0) -> Any:
    """Broadcast ``tensor`` from ``src_sp_rank`` across the local SP group."""

    import torch.distributed as dist

    if not is_sequence_parallel_enabled() or _STATE.sp_group is None:
        return tensor
    global_src = _STATE.dp_rank * _STATE.sp_size + src_sp_rank
    if tensor.is_contiguous():
        dist.broadcast(tensor, src=global_src, group=_STATE.sp_group)
    else:
        staging = tensor.contiguous()
        dist.broadcast(staging, src=global_src, group=_STATE.sp_group)
        tensor.copy_(staging)
    return tensor


def contiguous_packed_bounds(total_tokens: int, *, sp_size: int, sp_rank: int) -> tuple[int, int]:
    """Compute balanced contiguous token bounds ``[start, stop)`` for one SP rank."""

    if total_tokens < sp_size:
        raise ValueError(f"packed sequence length {total_tokens} is smaller than sp_size={sp_size}")
    base, remainder = divmod(total_tokens, sp_size)
    start = sp_rank * base + min(sp_rank, remainder)
    stop = start + base + (1 if sp_rank < remainder else 0)
    return start, stop


@dataclass(frozen=True)
class PackedSequenceShard:
    hidden_states: Any
    position_ids: Any
    token_tags: Any
    timestep_indices: Any
    start: int
    stop: int
    total_tokens: int
    sequence_lengths: tuple[int, ...]


def shard_packed_sequence(
    *,
    hidden_states: Any,
    position_ids: Any,
    token_tags: Any,
    timestep_indices: Any,
) -> PackedSequenceShard:
    """Shard a packed heterogeneous AV document across the active SP group."""

    total = int(hidden_states.shape[1])
    sp_size = get_sp_size()
    sp_rank = get_sp_rank()
    start, stop = contiguous_packed_bounds(total, sp_size=sp_size, sp_rank=sp_rank)
    lengths = tuple(
        contiguous_packed_bounds(total, sp_size=sp_size, sp_rank=r)[1]
        - contiguous_packed_bounds(total, sp_size=sp_size, sp_rank=r)[0]
        for r in range(sp_size)
    )
    _STATE.sequence_lengths = lengths
    return PackedSequenceShard(
        hidden_states=hidden_states[:, start:stop].contiguous(),
        position_ids=position_ids[start:stop].contiguous(),
        token_tags=token_tags[start:stop].contiguous(),
        timestep_indices=timestep_indices[start:stop].contiguous(),
        start=start,
        stop=stop,
        total_tokens=total,
        sequence_lengths=lengths,
    )


def _all_to_all_fast(
    tensor: Any,
    *,
    scatter_dim: int,
    lengths: tuple[int, ...],
) -> Any:
    """Single-contiguous-buffer Ulysses exchange without padding or post-receive cat."""

    import torch
    import torch.distributed as dist

    from solar.backends.solar_video.modeling.fused_ops import block_transpose

    sp_size = get_sp_size()
    sp_rank = get_sp_rank()
    group = get_sp_group()

    if scatter_dim == 2:
        _bsz, local_seq, heads, dim = tensor.shape
        if heads % sp_size != 0:
            raise ValueError(f"heads={heads} must be divisible by sp_size={sp_size}")
        if local_seq != lengths[sp_rank]:
            raise RuntimeError(
                f"local sequence length {local_seq} differs from registered SP layout {lengths}"
            )
        local_heads = heads // sp_size
        if _A2A_COPY and tensor.is_contiguous():
            A2A_COUNTERS["copy"] += 1
            send = block_transpose(tensor, local_seq, sp_size, local_heads * dim).reshape(
                sp_size * local_seq, local_heads, dim
            )
        else:
            send = (
                tensor.reshape(local_seq, sp_size, local_heads, dim)
                .transpose(0, 1)
                .contiguous()
                .reshape(sp_size * local_seq, local_heads, dim)
            )
        output = torch.empty(
            (sum(lengths), local_heads, dim), dtype=tensor.dtype, device=tensor.device
        )
        dist.all_to_all_single(
            output,
            send,
            output_split_sizes=list(lengths),
            input_split_sizes=[local_seq] * sp_size,
            group=group,
        )
        return output.unsqueeze(0)

    _bsz, full_seq, local_heads, dim = tensor.shape
    if full_seq != sum(lengths):
        raise RuntimeError(
            f"full sequence length {full_seq} differs from registered SP sum {sum(lengths)}"
        )
    local_seq = lengths[sp_rank]
    send = tensor.reshape(full_seq, local_heads, dim)
    if not send.is_contiguous():
        send = send.contiguous()
    received = torch.empty(
        (sp_size * local_seq, local_heads, dim), dtype=tensor.dtype, device=tensor.device
    )
    dist.all_to_all_single(
        received,
        send,
        output_split_sizes=[local_seq] * sp_size,
        input_split_sizes=list(lengths),
        group=group,
    )
    if _A2A_COPY:
        A2A_COUNTERS["copy"] += 1
        return block_transpose(received, sp_size, local_seq, local_heads * dim).reshape(
            1, local_seq, sp_size * local_heads, dim
        )
    return (
        received.reshape(sp_size, local_seq, local_heads, dim)
        .transpose(0, 1)
        .contiguous()
        .reshape(1, local_seq, sp_size * local_heads, dim)
    )


class _AllToAll4DFn:
    """Autograd-compatible variable-length Ulysses 4D all-to-all exchange."""

    @staticmethod
    def apply(tensor: Any, scatter_dim: int, gather_dim: int) -> Any:
        import torch

        class _Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, x: torch.Tensor, s_dim: int, g_dim: int) -> torch.Tensor:
                ctx.s_dim = s_dim
                ctx.g_dim = g_dim
                return _raw_all_to_all_4d(x, scatter_dim=s_dim, gather_dim=g_dim)

            @staticmethod
            def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
                grad_in = _raw_all_to_all_4d(
                    grad_output.contiguous(),
                    scatter_dim=ctx.g_dim,
                    gather_dim=ctx.s_dim,
                )
                return grad_in, None, None

        return _Fn.apply(tensor, scatter_dim, gather_dim)


def _exchange_padded_chunks(send, receive, group):
    import torch
    import torch.distributed as dist

    # Gloo implements the tensor collective but not list all-to-all. The reference
    # path already pads every peer to one common shape.
    if send[0].device.type == "cpu" and dist.get_backend(group) == "gloo":
        outgoing = torch.stack(send)
        incoming = torch.empty_like(outgoing)
        dist.all_to_all_single(incoming, outgoing, group=group)
        return list(incoming.unbind())
    dist.all_to_all(receive, send, group=group)
    return receive


def _raw_all_to_all_4d(tensor: Any, *, scatter_dim: int, gather_dim: int) -> Any:
    import torch
    import torch.nn.functional as F

    sp_size = get_sp_size()
    if sp_size == 1:
        return tensor
    lengths = _STATE.sequence_lengths
    if not lengths or len(lengths) != sp_size:
        raise RuntimeError("Ulysses all-to-all called before packed sequence lengths were set")
    bsz, seq_len, heads, dim = tensor.shape

    if _A2A_FAST and bsz == 1 and (scatter_dim, gather_dim) in {(2, 1), (1, 2)}:
        A2A_COUNTERS["fast"] += 1
        return _all_to_all_fast(tensor, scatter_dim=scatter_dim, lengths=tuple(lengths))

    A2A_COUNTERS["reference"] += 1
    group = get_sp_group()
    max_len = max(lengths)
    uniform = len(set(lengths)) == 1

    if (scatter_dim, gather_dim) == (2, 1):
        if heads % sp_size != 0:
            raise ValueError(f"heads={heads} must be divisible by sp_size={sp_size}")
        local_heads = heads // sp_size
        src = (
            tensor
            if (uniform or seq_len == max_len)
            else F.pad(tensor, (0, 0, 0, 0, 0, max_len - seq_len))
        )
        send_chunks = [chunk.contiguous() for chunk in src.split(local_heads, dim=2)]
        buf_len = lengths[0] if uniform else max_len
        recv_chunks = [
            torch.empty((bsz, buf_len, local_heads, dim), device=tensor.device, dtype=tensor.dtype)
            for _ in range(sp_size)
        ]
        recv_chunks = _exchange_padded_chunks(send_chunks, recv_chunks, group)
        if not uniform:
            recv_chunks = [recv_chunks[r][:, : lengths[r]] for r in range(sp_size)]
        return torch.cat(recv_chunks, dim=1)

    if (scatter_dim, gather_dim) == (1, 2):
        local_seq = lengths[get_sp_rank()]
        raw_splits = tensor.split(list(lengths), dim=1)
        if uniform:
            send_chunks = [chunk.contiguous() for chunk in raw_splits]
            recv_chunks = [
                torch.empty((bsz, local_seq, heads, dim), device=tensor.device, dtype=tensor.dtype)
                for _ in range(sp_size)
            ]
            recv_chunks = _exchange_padded_chunks(send_chunks, recv_chunks, group)
            return torch.cat(recv_chunks, dim=2)
        send_chunks = [
            (
                chunk.contiguous()
                if chunk.shape[1] == max_len
                else F.pad(chunk, (0, 0, 0, 0, 0, max_len - int(chunk.shape[1]))).contiguous()
            )
            for chunk in raw_splits
        ]
        recv_chunks = [
            torch.empty((bsz, max_len, heads, dim), device=tensor.device, dtype=tensor.dtype)
            for _ in range(sp_size)
        ]
        recv_chunks = _exchange_padded_chunks(send_chunks, recv_chunks, group)
        trimmed = [chunk[:, :local_seq].contiguous() for chunk in recv_chunks]
        return torch.cat(trimmed, dim=2)

    raise ValueError(f"unsupported Ulysses dims scatter={scatter_dim}, gather={gather_dim}")


def sequence_all_to_all(tensor: Any, *, scatter_dim: int, gather_dim: int) -> Any:
    if not is_sequence_parallel_enabled():
        return tensor
    return _AllToAll4DFn.apply(tensor, scatter_dim, gather_dim)


def sequence_all_gather(tensor: Any, *, dim: int = 1) -> Any:
    """Gather variable-length packed output projections across SP ranks."""

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    if not is_sequence_parallel_enabled():
        return tensor
    if dim != 1:
        raise ValueError("sequence_all_gather only supports dim=1")
    lengths = _STATE.sequence_lengths
    sp_size = get_sp_size()
    group = get_sp_group()
    max_len = max(lengths)
    uniform = len(set(lengths)) == 1

    class _GatherFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, local_x: torch.Tensor) -> torch.Tensor:
            bsz, cur_len, width = local_x.shape
            if uniform:
                gathered = [
                    torch.empty(
                        (bsz, lengths[r], width), device=local_x.device, dtype=local_x.dtype
                    )
                    for r in range(sp_size)
                ]
                dist.all_gather(gathered, local_x.contiguous(), group=group)
                return torch.cat(gathered, dim=1)
            padded_x = (
                local_x.contiguous()
                if cur_len == max_len
                else F.pad(local_x, (0, 0, 0, max_len - cur_len)).contiguous()
            )
            gathered = [
                torch.empty((bsz, max_len, width), device=local_x.device, dtype=local_x.dtype)
                for _ in range(sp_size)
            ]
            dist.all_gather(gathered, padded_x, group=group)
            return torch.cat([gathered[r][:, : lengths[r]] for r in range(sp_size)], dim=1)

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
            parts = grad_out.split(list(lengths), dim=1)
            if uniform:
                reduced = [p.contiguous() for p in parts]
                local_grad = torch.empty_like(reduced[get_sp_rank()])
                dist.reduce_scatter(local_grad, reduced, op=dist.ReduceOp.SUM, group=group)
                return local_grad
            reduced = [
                (
                    p.contiguous()
                    if p.shape[1] == max_len
                    else F.pad(p, (0, 0, 0, max_len - int(p.shape[1]))).contiguous()
                )
                for p in parts
            ]
            local_buf = torch.empty(
                (grad_out.shape[0], max_len, grad_out.shape[2]),
                device=grad_out.device,
                dtype=grad_out.dtype,
            )
            dist.reduce_scatter(local_buf, reduced, op=dist.ReduceOp.SUM, group=group)
            return local_buf[:, : lengths[get_sp_rank()]].contiguous()

    return _GatherFn.apply(tensor)


def sync_lora_gradients(
    parameters: Iterable[Any],
    *,
    bucket_bytes: int = 64 * 1024 * 1024,
) -> None:
    """Synchronize replicated LoRA gradients using coalesced flat buffers."""

    import torch
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return
    world_size = dist.get_world_size()
    if world_size <= 1:
        return
    grads_by_group: dict[tuple[Any, Any], list[torch.Tensor]] = {}
    for param in parameters:
        if param.grad is not None:
            key = (param.grad.device, param.grad.dtype)
            grads_by_group.setdefault(key, []).append(param.grad)
    if not grads_by_group:
        return

    flatten = getattr(torch._utils, "_flatten_dense_tensors", None)
    unflatten = getattr(torch._utils, "_unflatten_dense_tensors", None)
    cap = max(1, int(bucket_bytes))

    for (_dev, _dt), grads in grads_by_group.items():
        bucket: list[torch.Tensor] = []
        cur_bytes = 0
        for g in grads:
            g_bytes = g.numel() * g.element_size()
            if bucket and cur_bytes + g_bytes > cap:
                if flatten is not None and unflatten is not None:
                    flat = flatten(bucket)
                    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
                    for dst_g, src_g in zip(bucket, unflatten(flat, bucket), strict=True):
                        dst_g.copy_(src_g)
                else:
                    for dst_g in bucket:
                        dist.all_reduce(dst_g, op=dist.ReduceOp.AVG)
                bucket = []
                cur_bytes = 0
            bucket.append(g)
            cur_bytes += g_bytes
        if bucket:
            if flatten is not None and unflatten is not None:
                flat = flatten(bucket)
                dist.all_reduce(flat, op=dist.ReduceOp.AVG)
                for dst_g, src_g in zip(bucket, unflatten(flat, bucket), strict=True):
                    dst_g.copy_(src_g)
            else:
                for dst_g in bucket:
                    dist.all_reduce(dst_g, op=dist.ReduceOp.AVG)


__all__ = [
    "A2A_COUNTERS",
    "PackedSequenceShard",
    "SequenceParallelState",
    "broadcast_sp_tensor",
    "configure_fast_all_to_all",
    "contiguous_packed_bounds",
    "get_dp_group",
    "get_dp_rank",
    "get_dp_world_size",
    "get_sp_group",
    "get_sp_rank",
    "get_sp_size",
    "init_sequence_parallel",
    "is_sequence_parallel_enabled",
    "reset_sequence_parallel",
    "sequence_all_gather",
    "sequence_all_to_all",
    "shard_packed_sequence",
    "sp_state",
    "sync_lora_gradients",
]
