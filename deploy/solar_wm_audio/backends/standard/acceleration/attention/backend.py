"""Segmented joint attention: prefix-only or current AV over the visible bank."""

from flash_attn.cute.interface import flash_attn_func

from solar.backends.minimax_h3.fused_ops import gated_residual, rmsnorm_modulate
from solar.backends.minimax_h3.fused_prope import _launch, prope_project, rope_prope

from .sequence import exchange, restore


def blocks(
    model,
    projections,
    window,
    total,
    *,
    prefix,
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
    tape=None,
):
    rows = cos.shape[0]
    if len(sin) != rows or qm.size(1) != rows or km.size(1) != rows:
        raise ValueError("Misaligned joint rotation tables")
    for i, block in enumerate(model.transformer_blocks):
        shift, scale, gate, shift_ff, scale_ff, gate_ff = modulation[i].unbind()
        norm = rmsnorm_modulate(block.norm1, x, scale, shift, indices)
        attn = block.attn
        send = projections(attn, norm)
        packed = exchange(send) if tape is None else tape.collective(exchange, send)
        q, k, v = packed.unbind(0)
        if refresh:
            staging[0, i].copy_(k)
            staging[1, i].copy_(v)
            if i == len(model.transformer_blocks) - 1:
                # No later layer consumes the last refresh residual or output heads.
                return None
        keys, values = window.positioned[:, i, :, :total].unbind()
        rope_prope(k, cos, sin, km, out=keys[:, -rows:])
        _launch(v.transpose(1, 2), km, False, out=values[:, -rows:].transpose(1, 2))
        q = rope_prope(q, cos, sin, qm)
        if prefix:
            from solar.backends.minimax_h3.fast_attention import attention

            out = attention(q, keys, values)
        else:
            out = flash_attn_func(q, keys, values, causal=False)
            if isinstance(out, tuple):
                out = out[0]
        out = prope_project(out.transpose(1, 2), om).transpose(1, 2)
        gathered = restore(out) if tape is None else tape.collective(restore, out)
        out = attn.to_out[1](attn.to_out[0](gathered))
        x = gated_residual(x, gate, indices, out)
        y = rmsnorm_modulate(block.norm2, x, scale_ff, shift_ff, indices)
        x = gated_residual(x, gate_ff, indices, block.ff(y))
    return x
