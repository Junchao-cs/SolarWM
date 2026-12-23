"""Batch-one Ulysses: pack the three projections into one exchange."""

import torch.distributed as dist

from solar.backends.minimax_h3 import distributed as sp


def shard(length):
    state = sp.state()
    if state.sp_size != 8:
        raise ValueError("This execution plan requires SP8")
    spans = [sp.contiguous_packed_bounds(length, sp_size=8, sp_rank=i) for i in range(8)]
    state.sequence_lengths = tuple(end - start for start, end in spans)
    return slice(*spans[state.sp_rank])


def exchange(send):
    state = sp.state()
    lengths = state.sequence_lengths
    local = lengths[state.sp_rank]
    if send.shape != (8 * local, 3, 7, 128):
        raise RuntimeError("Invalid packed SP send shape")
    recv = send.new_empty((sum(lengths), 3, 7, 128))
    # Use the same explicit split path in both directions, including equal shards.
    dist.all_to_all_single(
        recv,
        send,
        output_split_sizes=list(lengths),
        input_split_sizes=[local] * 8,
        group=state.sp_group,
    )
    return recv.transpose(0, 1).contiguous().unsqueeze(1)


def restore(rows):
    return sp.sequence_all_to_all(rows, scatter_dim=1, gather_dim=2).flatten(2)
