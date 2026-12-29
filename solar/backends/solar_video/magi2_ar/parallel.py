"""Differentiable head exchange, block attention and routed experts for MAGI-2."""

from __future__ import annotations

import math
from itertools import accumulate
from types import MethodType

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class _Exchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, group, to_heads):
        ctx.group, ctx.to_heads = group, to_heads
        n = dist.get_world_size(group)
        if to_heads:
            local = value.reshape(len(value), n, -1, value.size(-1)).transpose(0, 1).contiguous()
        else:
            local = value.view(n, -1, *value.shape[1:]).contiguous()
        result = torch.empty_like(local)
        dist.all_to_all_single(result, local, group=group)
        if to_heads:
            return result.flatten(0, 1)
        return result.transpose(0, 1).flatten(1, 2)

    @staticmethod
    def backward(ctx, grad):
        return _Exchange.apply(grad.contiguous(), ctx.group, not ctx.to_heads), None, None


def sink_attention(q, k, v, sinks, ends, text_sizes=None):
    """One extra zero-value key adds each trainable sink to the softmax denominator."""
    d = q.size(-1)
    # Keep the original scaling after adding a constant query feature.
    # The extra key has logit sink[h] for every query of head h.
    width = 8
    queries = F.pad(q, (0, width), value=0)
    queries[..., d] = math.sqrt(d)
    keys = F.pad(k, (0, width))
    values = F.pad(v, (0, width))
    ratio = q.size(1) // k.size(1)
    keys = keys.repeat_interleave(ratio, 1)
    values = values.repeat_interleave(ratio, 1)
    extra = F.pad(sinks[:, None].to(q.dtype), (d, width - 1))[None]
    keys = torch.cat((extra, keys))
    values = F.pad(values, (0, 0, 0, 0, 1, 0))

    def attend(start, stop, key, value):
        out = F.scaled_dot_product_attention(
            queries[start:stop].transpose(0, 1)[None],
            key.transpose(0, 1)[None],
            value.transpose(0, 1)[None],
            scale=d**-0.5,
        )
        return out[0].transpose(0, 1)[..., :d]

    # The first key is the sink. Condition queries read only conditions
    # available by their chunk, as in the SolarVideo lower triangular mask.
    lo = 0
    pieces = []
    text_keys, text_values = [keys[:1]], [values[:1]]
    if text_sizes is None:
        text_sizes = [0] * len(ends)
    for end, count in zip(ends, text_sizes, strict=True):
        if not lo < end <= len(q) or not 0 <= count < end - lo:
            raise ValueError("invalid causal block")
        middle = end - count
        pieces.append(attend(lo, middle, keys[: end + 1], values[: end + 1]))
        if count:
            text_keys.append(keys[middle + 1 : end + 1])
            text_values.append(values[middle + 1 : end + 1])
            pieces.append(attend(middle, end, torch.cat(text_keys), torch.cat(text_values)))
        lo = end
    return F.pad(torch.cat(pieces), (0, 0, 0, 0, 0, len(q) - lo))


def _attention(self, x, rope, ctx):
    from inference.model.magi2 import apply_rope

    s, h, g, d = len(x), self.num_heads_q, self.num_heads_kv, self.head_dim
    x = self.pre_norm(x, ctx.sizes)
    gate = self.linear_g(x.float(), ctx.sizes).sigmoid()
    q, k, v = self.linear_qkv(x, ctx.sizes).split([self.q_size, self.kv_size, self.kv_size], 1)
    q = apply_rope(self.q_norm(q.reshape(s, h, d), ctx.sizes)[ctx.inv_perm], rope)
    k = apply_rope(self.k_norm(k.reshape(s, g, d), ctx.sizes)[ctx.inv_perm], rope)
    v = v.reshape(s, g, d)[ctx.inv_perm]
    # Exchange Q/K/V together to keep backward collectives in the same order on every rank.
    packed = torch.cat((q.view(s, g, h // g, d), k.unsqueeze(2), v.unsqueeze(2)), dim=2)
    rows = _Exchange.apply(packed.flatten(1, 2), ctx.group, True)
    rows = rows.reshape(len(rows), g // ctx.sp, h // g + 2, d)
    query = rows[:, :, :-2].flatten(1, 2)
    sinks = self.sinks.chunk(ctx.sp)[ctx.rank]
    y = sink_attention(
        query, rows[:, :, -2], rows[:, :, -1], sinks, ctx.ends, getattr(ctx, "text_sizes", None)
    )
    local = _Exchange.apply(y.contiguous(), ctx.group, False)
    result = local[ctx.perm].float() * gate.unsqueeze(-1)
    return self.linear_proj(result.flatten(1).to(x.dtype), ctx.sizes)


def _linear(self, x, sizes=None):
    if self.num_modality == 1:
        return F.linear(x, self.weight)
    # Upstream inference uses out= which disables autograd.
    parts = self.weight.view(self.num_modality, self.out_features, self.in_features)
    return torch.cat(
        [F.linear(rows, weight) for rows, weight in zip(x.split(sizes), parts, strict=True)]
    )


def expert_layout(ids, experts, alignment=8):
    """Map real routes to aligned grouped GEMM rows, leaving holes for padding."""
    flat = ids.flatten()
    counts = torch.bincount(flat, minlength=experts)
    sizes = (counts.clamp_min(1) + alignment - 1) // alignment * alignment
    before = (sizes - counts).cumsum(0) - (sizes - counts)
    order = flat.argsort(stable=True)
    slots = torch.arange(len(flat), device=ids.device) + before[flat[order]]
    inverse = torch.empty_like(order).scatter_(0, order, slots)
    return order, slots, inverse, sizes.cumsum(0, dtype=torch.int32)


def expert_tiles(ends, limit=65536):
    """Group adjacent whole experts, bounding the fp32 activation workspace.

    A single busy expert may exceed the limit, but can have at most one
    route per input token. Never split an expert gradient across tiles.
    """
    groups = []
    start = base = 0
    for i, end in enumerate(ends):
        if i > start and end - base > limit:
            groups.append(i - start)
            start, base = i, ends[i - 1]
    groups.append(len(ends) - start)
    return groups


def _activate(part, activation):
    return activation(part).to(part.dtype)


def _activation(hidden, activation, limit):
    if len(hidden) > limit:
        # A hot expert alone can exceed the target row count. Tile only its
        # pointwise activation. Both GEMMs still have exactly one reduction
        # per expert, including their original weight gradients.
        parts = []
        for chunk in hidden.split(limit):
            if torch.is_grad_enabled():
                part = checkpoint(
                    _activate, chunk, activation, use_reentrant=False, preserve_rng_state=False
                )
            else:
                part = _activate(chunk, activation)
            parts.append(part)
        hidden = torch.cat(parts)
        del parts, part, chunk
    else:
        hidden = _activate(hidden, activation)
    return hidden


def _mlp(self, x, ctx):
    from inference.model.magi2 import swiglu7

    x = self.pre_norm(x, ctx.sizes)
    projected = self.gate_up_proj(x, ctx.sizes)
    return self.down_proj(_activation(projected, swiglu7, 4096), ctx.sizes)


def _moe(self, x, ctx):
    from inference.model.magi2 import swiglu7

    x = self.pre_norm(x, ctx.sizes)
    routed = self.merge_linear(self.moe_mlp(self.split_linear(x)))
    shared = self.shared_down_proj(_activation(self.shared_gate_up_proj(x), swiglu7, 16384))
    specific = _activation(self.modality_gate_up_proj(x, ctx.sizes), swiglu7, 16384)
    return routed + (shared + self.modality_down_proj(specific, ctx.sizes))


def _tile(x, up, down, offsets, activation, limit=65536):
    hidden = torch._grouped_mm(x, up.transpose(1, 2), offs=offsets)
    hidden = _activation(hidden, activation, limit)
    return torch._grouped_mm(hidden, down.transpose(1, 2), offs=offsets)


class _CombineRoutes(torch.autograd.Function):
    """Restore original top-k order and sum in FP32 in bounded token tiles."""

    @staticmethod
    def forward(ctx, rows, probs, inverse, tile):
        ctx.save_for_backward(rows, probs, inverse)
        ctx.tile = tile
        result = rows.new_empty(len(probs), rows.size(-1))
        indices = inverse.view_as(probs)
        for lo in range(0, len(probs), tile):
            sl = slice(lo, lo + tile)
            selected = rows.index_select(0, indices[sl].flatten()).view(*probs[sl].shape, -1)
            result[sl] = (selected.float() * probs[sl].unsqueeze(-1)).sum(1).to(rows.dtype)
        return result

    @staticmethod
    def backward(ctx, grad):
        rows, probs, inverse = ctx.saved_tensors
        indices = inverse.view_as(probs)
        drows = torch.zeros_like(rows)
        dprobs = torch.empty_like(probs)
        for lo in range(0, len(probs), ctx.tile):
            sl = slice(lo, lo + ctx.tile)
            index = indices[sl].flatten()
            selected = rows.index_select(0, index).view(*probs[sl].shape, -1)
            dy = grad[sl].float().unsqueeze(1)
            dprobs[sl] = (selected.float() * dy).sum(-1)
            # Every route owns a distinct slot. Leave alignment holes zero.
            drows.index_copy_(0, index, (dy * probs[sl].unsqueeze(-1)).flatten(0, 1).to(rows.dtype))
        return drows, dprobs, None, None


def expert_forward(x, probs, ids, up, down, activation, tile_rows=65536, combine_rows=0):
    order, slots, inverse, ends = expert_layout(ids, len(up))
    boundaries = ends.tolist()
    if combine_rows:
        # Gather padding from a single constant row instead of materializing
        # all unpadded routes and a second full-size workspace.
        source = order.new_full((boundaries[-1],), len(x))
        source[slots] = order // ids.size(-1)
        padded = F.pad(x, (0, 0, 0, 1)).index_select(0, source)
    else:
        padded = x.new_zeros((boundaries[-1], x.size(-1)))
        padded.index_copy_(0, slots, x.index_select(0, order // ids.size(-1)))
    sizes = expert_tiles(boundaries, tile_rows)
    pieces = []
    start = first = 0
    stops = [boundaries[i - 1] for i in accumulate(sizes)]
    lengths = [stop - start for start, stop in zip([0, *stops[:-1]], stops, strict=True)]
    for block, w1, w2 in zip(
        padded.split(lengths), up.split(sizes), down.split(sizes), strict=True
    ):
        last = first + len(w1)
        stop = boundaries[last - 1]
        args = (block, w1, w2, ends[first:last] - start, activation, tile_rows)
        if torch.is_grad_enabled():
            piece = checkpoint(_tile, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            piece = _tile(*args)
        pieces.append(piece)
        first, start = last, stop
    rows = torch.cat(pieces)
    del pieces, piece, block, padded, args
    if combine_rows:
        return _CombineRoutes.apply(rows, probs, inverse, combine_rows)
    real = rows.index_select(0, inverse).view(len(x), -1, x.size(-1))
    return (real.float() * probs.unsqueeze(-1)).sum(1).to(x.dtype)


def _expert_batches(ends, limit):
    boundaries = ends.tolist()
    batches = []
    row = first = 0
    for size in expert_tiles(boundaries, limit):
        last = first + size
        stop = boundaries[last - 1]
        batches.append((slice(row, stop), slice(first, last)))
        row, first = stop, last
    return batches


class _FrozenExperts(torch.autograd.Function):
    """Replay one group of frozen experts at a time for the input and gating VJP."""

    @staticmethod
    def forward(ctx, x, probs, ids, up, down, activation, tile_rows, combine_rows):
        order, slots, inverse, ends = expert_layout(ids, len(up))
        ctx.batches = _expert_batches(ends, tile_rows)
        ctx.activation, ctx.limit = activation, tile_rows
        # Use a final zero token and zero route for alignment holes. No expert
        # receives more than one tile, even when its token count exceeds the limit.
        size = ctx.batches[-1][0].stop
        routes = order.new_full((size,), order.numel())
        routes[slots] = order
        source = routes // ids.size(-1)
        ctx.save_for_backward(x, probs, routes, source, inverse, ends, up, down)
        padded = F.pad(x, (0, 0, 0, 1))
        rows = x.new_empty(size, x.size(-1))
        for part, experts in ctx.batches:
            block = padded.index_select(0, source[part])
            offsets = ends[experts] - part.start
            rows[part] = _tile(block, up[experts], down[experts], offsets, activation, tile_rows)
        return _CombineRoutes.apply(rows, probs, inverse, combine_rows)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, probs, routes, source, inverse, ends, up, down = ctx.saved_tensors
        padded = F.pad(x, (0, 0, 0, 1))
        weights = F.pad(probs.reshape(-1), (0, 1))
        dy = F.pad(grad, (0, 0, 0, 1))
        dx = x.new_empty(len(source), x.size(-1))
        dp = probs.new_empty(len(source))
        for part, experts in ctx.batches:
            token = source[part]
            block = padded.index_select(0, token).requires_grad_(True)
            offsets = ends[experts] - part.start
            with torch.enable_grad():
                y = _tile(block, up[experts], down[experts], offsets, ctx.activation, ctx.limit)
            g = dy.index_select(0, token).float()
            dp[part] = (y.float() * g).sum(-1)
            drows = (g * weights.index_select(0, routes[part])[:, None]).to(y.dtype)
            dx[part] = torch.autograd.grad(y, block, drows)[0]
            del block, y, g, drows
        # Same single index_select backward as the ordinary padded gather.
        # Combining tile results via successive adds would change BF16 rounding.
        dx = torch.ops.aten.index_select_backward(dx, padded.shape, 0, source)[:-1]
        return dx, dp.index_select(0, inverse).view_as(probs), None, None, None, None, None, None


def _experts(self, x):
    from inference.model.magi2 import swiglu7

    seq = x.reshape(len(x), self.num_heads, self.d_head)
    heads = _Exchange.apply(seq, self.seq_group, True)
    scores, indices = self._route(heads)
    result = []
    for h in range(self.local_heads):
        rows = slice(h * self.num_experts, (h + 1) * self.num_experts)
        args = (
            heads[:, h],
            scores[h],
            indices[h],
            self.W_gate_up[rows],
            self.W_down[rows],
            swiglu7,
            65536,
            self.combine_rows,
        )
        if (
            self.combine_rows
            and torch.is_grad_enabled()
            and not (self.W_gate_up.requires_grad or self.W_down.requires_grad)
        ):
            out = _FrozenExperts.apply(*args)
        elif self.combine_rows and torch.is_grad_enabled():
            # Keep at most one head of routed rows live during backward.
            out = checkpoint(expert_forward, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            out = expert_forward(*args)
        result.append(out)
    return _Exchange.apply(torch.stack(result, 1), self.seq_group, False).flatten(1)


def adapt_model(model, native, group, *, stream=False):
    for module in model.modules():
        if isinstance(module, native.GroupedLinear):
            module.forward = MethodType(_linear, module)
        elif isinstance(module, native.Attention):
            module.forward = MethodType(_attention, module)
        elif stream and isinstance(module, native.MLP):
            module.forward = MethodType(_mlp, module)
        elif stream and isinstance(module, native.MoELayer):
            module.forward = MethodType(_moe, module)
        elif isinstance(module, native.MultiHeadMoE):
            module.combine_rows = 8192 if stream else 0
            module.seq_group = group
            module.forward = MethodType(_experts, module)
