"""AV-only refresh. Bank rows are never part of the clean history."""

import torch
from flash_attn.cute.interface import flash_attn_func

from solar.backends.minimax_h3.fused_ops import gated_residual, rmsnorm_modulate
from solar.backends.minimax_h3.fused_prope import _launch, prope_project, rope_prope

from ....standard.acceleration.attention.sequence import exchange, restore


def flash(q, k, v):
    y = flash_attn_func(q, k, v, causal=False)
    return y[0] if isinstance(y, tuple) else y


def conditioned(q, keys, values, av_end, visible):
    if visible is not None:
        # Read only prefix, sink, historical video (not audio), and this bank.
        return flash(q, keys.index_select(1, visible), values.index_select(1, visible))
    # Unlike a joint AV pass, audio has no direct edge to the bank.
    video = flash(q[:, :5040], keys, values)
    audio = flash(q[:, 5040:], keys[:, :av_end], values[:, :av_end])
    return torch.cat((video, audio), 1)


def blocks(
    model,
    projections,
    window,
    total,
    memory_rows,
    *,
    refresh,
    staging,
    x,
    indices,
    modulation,
    cos,
    sin,
    qm,
    km,
    om,
    visible=None,
    tape=None,
):
    av_end = total - memory_rows
    rows = len(cos)
    end = av_end if visible is None else total
    if (
        memory_rows not in (0, 2016, 5040)
        or len(sin) != rows
        or qm.size(1) != rows
        or km.size(1) != rows
        or om.size(1) != rows
        or (visible is not None and (rows != memory_rows or refresh))
        or (visible is None and rows not in (5096, 5098))
    ):
        raise ValueError("Invalid conditioned AV plan")
    for i, block in enumerate(model.transformer_blocks):
        shift, scale, gate, shift_ff, scale_ff, gate_ff = modulation[i].unbind()
        norm = rmsnorm_modulate(block.norm1, x, scale, shift, indices)
        attn = block.attn
        send = projections(attn, norm)
        packed = exchange(send) if tape is None else tape.collective(exchange, send)
        q, k, v = packed.unbind(0)
        last = i == len(model.transformer_blocks) - 1
        if refresh:
            staging[0, i].copy_(k)
            staging[1, i].copy_(v)
            if last:
                return None
        if memory_rows:
            keys, values = window.positioned[:, i, :, :total].unbind()
        else:
            keys, values = window.warm_layer(i, total)
        target = slice(end - rows, end)
        rope_prope(k, cos, sin, km, out=keys[:, target])
        _launch(v.transpose(1, 2), km, False, out=values[:, target].transpose(1, 2))
        if last and visible is not None:
            return None  # only the final bank K/V can affect AV
        q = rope_prope(q, cos, sin, qm)
        out = (
            conditioned(q, keys, values, av_end, visible) if memory_rows else flash(q, keys, values)
        )
        out = prope_project(out.transpose(1, 2), om).transpose(1, 2)
        gathered = restore(out) if tape is None else tape.collective(restore, out)
        out = attn.to_out[1](attn.to_out[0](gathered))
        x = gated_residual(x, gate, indices, out)
        y = rmsnorm_modulate(block.norm2, x, scale_ff, shift_ff, indices)
        x = gated_residual(x, gate_ff, indices, block.ff(y))
    return x
