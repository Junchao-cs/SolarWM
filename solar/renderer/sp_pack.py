"""Destination-major Ulysses packing for batch-one renderer training."""

from __future__ import annotations

from typing import Any

from solar.backends.minimax_h3.distributed import _all_to_all_raw, state


def packed_exchange(input_: Any, scatter_dim: int, gather_dim: int) -> Any:
    import torch
    import torch.distributed as dist

    current = state()
    lengths = current.sequence_lengths
    world = current.sp_size
    if (
        world == 1
        or input_.ndim != 4
        or input_.shape[0] != 1
        or len(lengths) != world
        or min(lengths) == 0
    ):
        return _all_to_all_raw(input_, scatter_dim, gather_dim)
    if (scatter_dim, gather_dim) == (2, 1):
        _, local_sequence, heads, head_dim = input_.shape
        if heads % world or local_sequence != lengths[current.sp_rank]:
            raise RuntimeError("invalid head count or local length for renderer SP packing")
        local_heads = heads // world
        # Destination-major, then sequence-major within each message.
        # B=1 lets received source-rank chunks flatten directly into S.
        send = input_.unflatten(2, (world, local_heads)).permute(2, 0, 1, 3, 4).contiguous()
        if len(set(lengths)) == 1:
            output = torch.empty_like(send)
            dist.all_to_all_single(output, send, group=current.sp_group)
        else:
            factor = local_heads * head_dim
            output = input_.new_empty(sum(lengths) * factor)
            dist.all_to_all_single(
                output,
                send.reshape(-1),
                output_split_sizes=[length * factor for length in lengths],
                input_split_sizes=[local_sequence * factor] * world,
                group=current.sp_group,
            )
        return output.view(1, sum(lengths), local_heads, head_dim)
    if (scatter_dim, gather_dim) == (1, 2):
        _, sequence, local_heads, head_dim = input_.shape
        if sequence != sum(lengths):
            raise RuntimeError("full sequence length differs from registered SP layout")
        local_sequence = lengths[current.sp_rank]
        # Sequence chunks already follow destination order. Only the
        # received source-head chunks need a final layout copy.
        if len(set(lengths)) == 1:
            send = input_.unflatten(1, (world, local_sequence)).transpose(0, 1).contiguous()
            output = torch.empty_like(send)
            dist.all_to_all_single(output, send, group=current.sp_group)
        else:
            factor = local_heads * head_dim
            output = input_.new_empty((world, 1, local_sequence, local_heads, head_dim))
            dist.all_to_all_single(
                output.view(-1),
                input_.contiguous().view(-1),
                output_split_sizes=[local_sequence * factor] * world,
                input_split_sizes=[length * factor for length in lengths],
                group=current.sp_group,
            )
        return (
            output.permute(1, 2, 0, 3, 4)
            .contiguous()
            .view(1, local_sequence, world * local_heads, head_dim)
        )
    raise RuntimeError(f"unsupported H3 all-to-all dimensions {scatter_dim}->{gather_dim}")
