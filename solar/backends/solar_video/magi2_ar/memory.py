"""Memory scheduling for full-history training, independent of attention."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def pack_residual(tensor, slab_bytes=256 << 20):
    """Use equal-sized pinned allocations even when the sequence length changes.

    The outer checkpoint only saves its inputs. Consecutive copies are ordered
    on the current stream, including the reverse copy during recomputation.
    """
    if tensor.numel() * tensor.element_size() < slab_bytes:
        return tensor
    chunks = []
    for source in tensor.contiguous().view(-1).split(slab_bytes // tensor.element_size()):
        storage = torch.empty(
            slab_bytes // tensor.element_size(),
            dtype=tensor.dtype,
            device="cpu",
            pin_memory=tensor.is_cuda,
        )
        view = storage[: source.numel()]
        view.copy_(source, non_blocking=tensor.is_cuda)
        chunks.append(view)
    return tensor.device, tensor.shape, chunks


def unpack_residual(packed):
    if isinstance(packed, torch.Tensor):
        return packed
    device, shape, chunks = packed
    tensor = torch.empty(shape, dtype=chunks[0].dtype, device=device)
    offset = 0
    for chunk in chunks:
        tensor.view(-1)[offset : offset + len(chunk)].copy_(chunk, non_blocking=tensor.is_cuda)
        offset += len(chunk)
    return tensor


def move_moments(optimizer, *, to_cpu):
    """Only the two local FP32 moments move. AdamW still steps on GPU DTensors."""
    for p, slot in optimizer.state.items():
        for key in ("exp_avg", "exp_avg_sq"):
            if key not in slot:
                continue
            value = slot[key]
            if to_cpu:
                slot[key] = local(value).cpu()
            elif not hasattr(value, "to_local"):
                restored = torch.empty_like(p)
                local(restored).copy_(value)
                slot[key] = restored


def local(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def _replay(module, x, args, names, *weights):
    return torch.func.functional_call(module, dict(zip(names, weights, strict=True)), (x, *args))


def _branch(module, x, *args):
    # Capture temporary native dtypes explicitly. The outer functional_call
    # may have already restored the FP32 master weights on backward.
    if not torch.is_grad_enabled():
        return module(x, *args)
    names, weights = zip(*module.named_parameters(), strict=True)
    return checkpoint(
        _replay, module, x, args, names, *weights, use_reentrant=False, preserve_rng_state=False
    )


class _Pre(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.mixer = module

    def forward(self, x, ctx):
        return self.mixer.pre(x, ctx)


def _mix(mixer, branch, streams, context, args, rows):
    # Only pre/post are pointwise across tokens. Run the branch once over
    # the entire sequence, including all earlier chunks.
    before, after, inputs = [], [], []
    pre = _Pre(mixer)
    # Share the same views between pre and post to preserve the order of
    # BF16 gradient additions at the residual input.
    parts = streams.split(rows)
    for index, part in enumerate(parts):
        start = index * rows
        stop = min(len(streams), start + rows)
        sizes = []
        first = 0
        for count in context.sizes:
            end = first + count
            sizes.append(max(0, min(stop, end) - max(start, first)))
            first = end
        h, r, x = _branch(pre, part, SimpleNamespace(sizes=sizes))
        before.append(h)
        after.append(r)
        inputs.append(x)
    # Frozen experts already implement a bounded replay. The block checkpoint
    # still wraps the complete layer, including the MLP and its projections.
    expert = getattr(branch, "moe_mlp", None)
    if expert is not None and not (expert.W_gate_up.requires_grad or expert.W_down.requires_grad):
        branch_out = branch(torch.cat(inputs), *args)
    else:
        branch_out = _branch(branch, torch.cat(inputs), *args)
    del inputs
    pieces = []
    for s, y, h, r in zip(parts, branch_out.split(rows), before, after, strict=True):
        if torch.is_grad_enabled():
            part = checkpoint(mixer.post, s, y, h, r, use_reentrant=False, preserve_rng_state=False)
        else:
            part = mixer.post(s, y, h, r)
        pieces.append(part)
    return torch.cat(pieces)


def streamed_block(self, x, rope, ctx):
    """Same two native residual updates with tiled pointwise workspaces."""
    streams = x.view(x.shape[0], self.n, -1)
    streams = _mix(self.mhc_attn, self.attention, streams, ctx, (rope, ctx), 8192)
    streams = _mix(self.mhc_mlp, self.mlp, streams, ctx, (ctx,), 8192)
    return streams.reshape(x.shape[0], -1)
