"""Fused Triton kernels and eager PyTorch fallbacks for MiniMax-H3 blocks.

Remains completely torch-free and triton-free at module import time. When running
on CUDA BF16 with Triton available, executes single-pass fused kernels for:
- ``rmsnorm_modulate``: ``norm(x) * (1 + scale[idx]) + shift[idx]``
- ``gated_residual``: ``residual + gate[idx] * update``
- ``qk_norm_rope`` / ``qk_norm``: per-head RMSNorm + 3D MM-RoPE rotation
- ``swiglu`` / ``_fused_swiglu_forward``: single-pass ``up * silu(gate)``
- ``block_transpose``: contiguous rank/sequence block transpose for Ulysses SP

On CPU, FP32, or environments without Triton, falls back cleanly to exact eager
PyTorch operations with identical autograd semantics.
"""

from __future__ import annotations

import functools
import os
from types import SimpleNamespace
from typing import Any

_SPEEDUP_ON = os.environ.get("SOLAR_VIDEO_SPEEDUP", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
_ENABLED = _SPEEDUP_ON and os.environ.get("SOLAR_VIDEO_FUSED", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
_SWIGLU = _SPEEDUP_ON and os.environ.get("SOLAR_VIDEO_SWIGLU_FUSED", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}

COUNTERS: dict[str, int] = {
    "rmsnorm_modulate": 0,
    "gated_residual": 0,
    "qk_norm_rope": 0,
    "qk_norm": 0,
    "swiglu": 0,
    "block_transpose": 0,
    "fallback": 0,
}


def fused_enabled() -> bool:
    return bool(_ENABLED)


def swiglu_fused_enabled() -> bool:
    return bool(_SWIGLU)


@functools.cache
def _get_triton_bundle() -> Any | None:
    # Triton 3.3 resolves kernel dependencies through module globals, not closures.
    # Bind them here to keep Torch and Triton optional at module import time.
    global tl, _libdevice, _bf16

    try:
        import torch
        import triton
        import triton.language as tl
    except ImportError:
        return None

    try:
        from triton.language.extra.cuda import libdevice as _libdevice
    except ImportError:
        _libdevice = None

    @triton.jit
    def _bf16(x):
        return x.to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def _rmsnorm_modulate_fwd(
        X, W, SCALE, SHIFT, IDX, OUT, RSTD, N, inv_n, eps, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) * inv_n
        rstd = tl.math.rsqrt(mean_sq + eps)
        normed = _bf16(x * rstd)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        h = _bf16(normed * w)
        t = tl.load(IDX + row)
        s = tl.load(SCALE + t * N + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(SHIFT + t * N + cols, mask=mask, other=0.0).to(tl.float32)
        one_plus = _bf16(1.0 + s)
        m = _bf16(h * one_plus)
        out = m + b
        tl.store(OUT + row * N + cols, out.to(tl.bfloat16), mask=mask)
        tl.store(RSTD + row, rstd)

    @triton.jit
    def _rmsnorm_modulate_bwd(DOUT, X, W, SCALE, IDX, RSTD, DX, N, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        do = tl.load(DOUT + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        t = tl.load(IDX + row)
        s = tl.load(SCALE + t * N + cols, mask=mask, other=0.0).to(tl.float32)
        one_plus = _bf16(1.0 + s)
        dh = _bf16(do * one_plus)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        dn = _bf16(dh * w)
        x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + row)
        dot = tl.sum(dn * x, axis=0)
        dx = dn * rstd - x * (rstd * rstd * rstd) * dot / N
        tl.store(DX + row * N + cols, dx.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _gated_residual_fwd(RES, GATE, IDX, UPD, OUT, N, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        block = tl.program_id(1)
        cols = block * BLOCK + tl.arange(0, BLOCK)
        mask = cols < N
        t = tl.load(IDX + row)
        g = tl.load(GATE + t * N + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(UPD + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(RES + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        out = r + _bf16(g * u)
        tl.store(OUT + row * N + cols, out.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _gated_residual_bwd(DOUT, GATE, IDX, DUPD, N, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        block = tl.program_id(1)
        cols = block * BLOCK + tl.arange(0, BLOCK)
        mask = cols < N
        t = tl.load(IDX + row)
        g = tl.load(GATE + t * N + cols, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(DOUT + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(DUPD + row * N + cols, (do * g).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _qk_norm_rope_fwd(
        X,
        W,
        COS,
        SIN,
        OUT,
        RSTD,
        n_vec,
        heads,
        inv_d,
        eps,
        D: tl.constexpr,
        R: tl.constexpr,
        HALF: tl.constexpr,
        VB: tl.constexpr,
    ):
        pid = tl.program_id(0)
        vec = pid * VB + tl.arange(0, VB)
        vmask = vec < n_vec
        cols = tl.arange(0, D)
        offs = vec[:, None] * D + cols[None, :]
        x = tl.load(X + offs, mask=vmask[:, None], other=0.0).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x * x, axis=1) * inv_d + eps)
        w = tl.load(W + cols).to(tl.float32)
        h = _bf16(_bf16(x * rstd[:, None]) * w[None, :])
        partner = tl.where(cols < HALF, cols + HALF, cols - HALF)
        hp = tl.load(
            X + vec[:, None] * D + partner[None, :],
            mask=vmask[:, None] & (cols < R)[None, :],
            other=0.0,
        ).to(tl.float32)
        hp = _bf16(_bf16(hp * rstd[:, None]) * tl.load(W + partner).to(tl.float32)[None, :])
        rot = tl.where((cols < HALF)[None, :], -hp, hp)
        row = vec // heads
        rmask = vmask[:, None] & (cols < R)[None, :]
        c = _bf16(tl.load(COS + row[:, None] * R + cols[None, :], mask=rmask, other=0.0))
        sn = _bf16(tl.load(SIN + row[:, None] * R + cols[None, :], mask=rmask, other=0.0))
        rotated = _bf16(_bf16(h * c) + _bf16(rot * sn))
        out = tl.where((cols < R)[None, :], rotated, h)
        tl.store(OUT + offs, out.to(tl.bfloat16), mask=vmask[:, None])
        tl.store(RSTD + vec, rstd, mask=vmask)

    @triton.jit
    def _qk_norm_rope_bwd(
        G,
        X,
        W,
        COS,
        SIN,
        RSTD,
        DX,
        n_vec,
        heads,
        inv_d,
        D: tl.constexpr,
        R: tl.constexpr,
        HALF: tl.constexpr,
        VB: tl.constexpr,
    ):
        pid = tl.program_id(0)
        vec = pid * VB + tl.arange(0, VB)
        vmask = vec < n_vec
        cols = tl.arange(0, D)
        offs = vec[:, None] * D + cols[None, :]
        g = tl.load(G + offs, mask=vmask[:, None], other=0.0).to(tl.float32)
        partner = tl.where(cols < HALF, cols + HALF, cols - HALF)
        rmask = vmask[:, None] & (cols < R)[None, :]
        gp = tl.load(G + vec[:, None] * D + partner[None, :], mask=rmask, other=0.0).to(tl.float32)
        row = vec // heads
        c = _bf16(tl.load(COS + row[:, None] * R + cols[None, :], mask=rmask, other=0.0))
        sp = _bf16(tl.load(SIN + row[:, None] * R + partner[None, :], mask=rmask, other=0.0))
        from_cos = _bf16(g * c)
        from_sin = _bf16(gp * sp)
        from_sin = tl.where((cols < HALF)[None, :], from_sin, -from_sin)
        dh = tl.where((cols < R)[None, :], _bf16(from_cos + from_sin), g)
        w = tl.load(W + cols).to(tl.float32)
        dn = _bf16(dh * w[None, :])
        x = tl.load(X + offs, mask=vmask[:, None], other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + vec, mask=vmask, other=0.0)
        dot = tl.sum(dn * x, axis=1)
        dx = dn * rstd[:, None] - x * (rstd * rstd * rstd * dot * inv_d)[:, None]
        tl.store(DX + offs, dx.to(tl.bfloat16), mask=vmask[:, None])

    if _libdevice is not None:

        @triton.jit
        def _swiglu_fwd(H, OUT, M, N, BLOCK: tl.constexpr):
            row = tl.program_id(0)
            cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            mask = cols < N
            h = tl.load(H + row * 2 * N + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(H + row * 2 * N + N + cols, mask=mask, other=0.0).to(tl.float32)
            s = _bf16(_libdevice.div_rn(g, 1.0 + _libdevice.exp(-g)))
            tl.store(OUT + row * N + cols, (h * s).to(tl.bfloat16), mask=mask)

        @triton.jit
        def _swiglu_bwd(DY, H, DH, M, N, BLOCK: tl.constexpr):
            row = tl.program_id(0)
            cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            mask = cols < N
            dy = tl.load(DY + row * N + cols, mask=mask, other=0.0).to(tl.float32)
            h = tl.load(H + row * 2 * N + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(H + row * 2 * N + N + cols, mask=mask, other=0.0).to(tl.float32)
            e = _libdevice.exp(-g)
            s = _bf16(_libdevice.div_rn(g, 1.0 + e))
            d_h = dy * s
            d_s = _bf16(dy * h)
            sig = _libdevice.div_rn(1.0, 1.0 + e)
            d_g = d_s * sig * (1.0 + g * (1.0 - sig))
            tl.store(DH + row * 2 * N + cols, d_h.to(tl.bfloat16), mask=mask)
            tl.store(DH + row * 2 * N + N + cols, d_g.to(tl.bfloat16), mask=mask)

    else:

        @triton.jit
        def _swiglu_fwd(H, OUT, M, N, BLOCK: tl.constexpr):
            row = tl.program_id(0)
            cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            mask = cols < N
            h = tl.load(H + row * 2 * N + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(H + row * 2 * N + N + cols, mask=mask, other=0.0).to(tl.float32)
            s = _bf16(g / (1.0 + tl.exp(-g)))
            tl.store(OUT + row * N + cols, (h * s).to(tl.bfloat16), mask=mask)

        @triton.jit
        def _swiglu_bwd(DY, H, DH, M, N, BLOCK: tl.constexpr):
            row = tl.program_id(0)
            cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            mask = cols < N
            dy = tl.load(DY + row * N + cols, mask=mask, other=0.0).to(tl.float32)
            h = tl.load(H + row * 2 * N + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(H + row * 2 * N + N + cols, mask=mask, other=0.0).to(tl.float32)
            e = tl.exp(-g)
            s = _bf16(g / (1.0 + e))
            d_h = dy * s
            d_s = _bf16(dy * h)
            sig = 1.0 / (1.0 + e)
            d_g = d_s * sig * (1.0 + g * (1.0 - sig))
            tl.store(DH + row * 2 * N + cols, d_h.to(tl.bfloat16), mask=mask)
            tl.store(DH + row * 2 * N + N + cols, d_g.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _block_transpose_kernel(SRC, DST, outer, inner, width, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        o = row // inner
        i = row % inner
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < width
        val = tl.load(SRC + row.to(tl.int64) * width + cols, mask=mask)
        dst_row = i.to(tl.int64) * outer + o
        tl.store(DST + dst_row * width + cols, val, mask=mask)

    def _inv(n: int) -> float:
        return float(torch.tensor(1.0 / n, dtype=torch.float32).item())

    def _rows(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(-1, x.shape[-1])

    class _RMSNormModulate(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any, x: Any, weight: Any, scale: Any, shift: Any, idx: Any, eps: float
        ) -> Any:
            n = x.shape[-1]
            x2 = _rows(x.contiguous())
            rows = x2.shape[0]
            out = torch.empty_like(x2)
            rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
            block = triton.next_power_of_2(n)
            _rmsnorm_modulate_fwd[(rows,)](
                x2, weight, scale, shift, idx, out, rstd, n, _inv(n), eps, BLOCK=block, num_warps=8
            )
            ctx.save_for_backward(x2, weight, scale, idx, rstd)
            ctx.shape = x.shape
            COUNTERS["rmsnorm_modulate"] += 1
            return out.view(x.shape)

        @staticmethod
        def backward(ctx: Any, grad: Any) -> tuple[Any, ...]:
            x2, weight, scale, idx, rstd = ctx.saved_tensors
            n = x2.shape[-1]
            g2 = _rows(grad.contiguous())
            dx = torch.empty_like(x2)
            block = triton.next_power_of_2(n)
            _rmsnorm_modulate_bwd[(x2.shape[0],)](
                g2, x2, weight, scale, idx, rstd, dx, n, BLOCK=block, num_warps=8
            )
            return dx.view(ctx.shape), None, None, None, None, None

    class _GatedResidual(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, residual: Any, gate: Any, idx: Any, update: Any) -> Any:
            n = residual.shape[-1]
            r2 = _rows(residual.contiguous())
            u2 = _rows(update.contiguous())
            out = torch.empty_like(r2)
            block = 1024
            grid = (r2.shape[0], triton.cdiv(n, block))
            _gated_residual_fwd[grid](r2, gate, idx, u2, out, n, BLOCK=block, num_warps=4)
            ctx.save_for_backward(gate, idx)
            ctx.shape = residual.shape
            COUNTERS["gated_residual"] += 1
            return out.view(residual.shape)

        @staticmethod
        def backward(ctx: Any, grad: Any) -> tuple[Any, ...]:
            gate, idx = ctx.saved_tensors
            n = grad.shape[-1]
            g2 = _rows(grad.contiguous())
            du = torch.empty_like(g2)
            block = 1024
            grid = (g2.shape[0], triton.cdiv(n, block))
            _gated_residual_bwd[grid](g2, gate, idx, du, n, BLOCK=block, num_warps=4)
            return grad, None, None, du.view(ctx.shape)

    class _QKNormRope(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any, weight: Any, cos: Any, sin: Any, eps: float) -> Any:
            b, s, h, d = x.shape
            r = cos.shape[-1]
            xc = x.contiguous()
            out = torch.empty_like(xc)
            n_vec = b * s * h
            rstd = torch.empty(n_vec, device=x.device, dtype=torch.float32)
            vb = 16
            _qk_norm_rope_fwd[(triton.cdiv(n_vec, vb),)](
                xc,
                weight,
                cos,
                sin,
                out,
                rstd,
                n_vec,
                h,
                _inv(d),
                eps,
                D=d,
                R=r,
                HALF=r // 2,
                VB=vb,
                num_warps=4,
            )
            ctx.save_for_backward(xc, weight, cos, sin, rstd)
            COUNTERS["qk_norm_rope"] += 1
            return out

        @staticmethod
        def backward(ctx: Any, grad: Any) -> tuple[Any, ...]:
            xc, weight, cos, sin, rstd = ctx.saved_tensors
            b, s, h, d = xc.shape
            r = cos.shape[-1]
            g = grad.contiguous()
            dx = torch.empty_like(xc)
            n_vec = b * s * h
            vb = 16
            _qk_norm_rope_bwd[(triton.cdiv(n_vec, vb),)](
                g,
                xc,
                weight,
                cos,
                sin,
                rstd,
                dx,
                n_vec,
                h,
                _inv(d),
                D=d,
                R=r,
                HALF=r // 2,
                VB=vb,
                num_warps=4,
            )
            return dx, None, None, None, None

    class _QKNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any, weight: Any, eps: float) -> Any:
            b, s, h, d = x.shape
            xc = x.contiguous()
            out = torch.empty_like(xc)
            n_vec = b * s * h
            rstd = torch.empty(n_vec, device=x.device, dtype=torch.float32)
            vb = 16
            _qk_norm_rope_fwd[(triton.cdiv(n_vec, vb),)](
                xc,
                weight,
                xc,
                xc,
                out,
                rstd,
                n_vec,
                h,
                _inv(d),
                eps,
                D=d,
                R=0,
                HALF=0,
                VB=vb,
                num_warps=4,
            )
            ctx.save_for_backward(xc, weight, rstd)
            COUNTERS["qk_norm"] += 1
            return out

        @staticmethod
        def backward(ctx: Any, grad: Any) -> tuple[Any, ...]:
            xc, weight, rstd = ctx.saved_tensors
            b, s, h, d = xc.shape
            g = grad.contiguous()
            dx = torch.empty_like(xc)
            n_vec = b * s * h
            vb = 16
            _qk_norm_rope_bwd[(triton.cdiv(n_vec, vb),)](
                g,
                xc,
                weight,
                xc,
                xc,
                rstd,
                dx,
                n_vec,
                h,
                _inv(d),
                D=d,
                R=0,
                HALF=0,
                VB=vb,
                num_warps=4,
            )
            return dx, None, None

    class _SwiGLU(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, projected: Any) -> Any:
            hc = projected.contiguous()
            n = hc.shape[-1] // 2
            m = hc.numel() // (2 * n)
            out = torch.empty((*hc.shape[:-1], n), device=hc.device, dtype=hc.dtype)
            block = 1024
            _swiglu_fwd[(m, triton.cdiv(n, block))](hc, out, m, n, BLOCK=block, num_warps=4)
            ctx.save_for_backward(hc)
            COUNTERS["swiglu"] += 1
            return out

        @staticmethod
        def backward(ctx: Any, grad: Any) -> Any:
            (hc,) = ctx.saved_tensors
            g = grad.contiguous()
            n = hc.shape[-1] // 2
            m = hc.numel() // (2 * n)
            dh = torch.empty_like(hc)
            block = 1024
            _swiglu_bwd[(m, triton.cdiv(n, block))](g, hc, dh, m, n, BLOCK=block, num_warps=4)
            return dh

    def _run_block_transpose(src: Any, outer: int, inner: int, width: int) -> Any:
        src_c = src.contiguous()
        out = torch.empty((inner, outer, width), device=src.device, dtype=src.dtype)
        block = 1024
        _block_transpose_kernel[(outer * inner, triton.cdiv(width, block))](
            src_c, out, outer, inner, width, BLOCK=block
        )
        COUNTERS["block_transpose"] += 1
        return out

    return SimpleNamespace(
        RMSNormModulate=_RMSNormModulate,
        GatedResidual=_GatedResidual,
        QKNormRope=_QKNormRope,
        QKNorm=_QKNorm,
        SwiGLU=_SwiGLU,
        block_transpose=_run_block_transpose,
    )


def _is_cuda_bf16(*tensors: Any) -> bool:
    import torch

    return all(t.is_cuda and t.dtype == torch.bfloat16 for t in tensors)


def rmsnorm_modulate(norm: Any, x: Any, scale: Any, shift: Any, idx: Any) -> Any:
    """Compute ``norm(x) * (1 + scale[idx]) + shift[idx]`` with fused Triton or eager PyTorch."""

    import torch

    weight = norm.weight
    eps = norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps
    bundle = _get_triton_bundle() if _ENABLED else None
    if (
        bundle is None
        or not _is_cuda_bf16(x, weight, scale, shift)
        or scale.requires_grad
        or shift.requires_grad
        or weight.requires_grad
        or x.ndim != 3
        or x.shape[0] != 1
        or idx.ndim != 1
        or idx.numel() != x.shape[1]
        or x.shape[-1] > 8192
        or tuple(norm.normalized_shape) != (x.shape[-1],)
    ):
        COUNTERS["fallback"] += 1
        h = norm(x)
        s = scale.index_select(0, idx)
        b = shift.index_select(0, idx)
        if x.ndim == 3 and s.ndim == 2:
            s = s.unsqueeze(0)
            b = b.unsqueeze(0)
        return (h * (1.0 + s) + b).to(x.dtype)

    eps_value = float(torch.tensor(eps, dtype=x.dtype).item())
    return bundle.RMSNormModulate.apply(
        x, weight, scale.contiguous(), shift.contiguous(), idx, eps_value
    )


def gated_residual(residual: Any, gate: Any, idx: Any, update: Any) -> Any:
    """Compute ``residual + gate[idx] * update`` with fused Triton or eager PyTorch."""

    bundle = _get_triton_bundle() if _ENABLED else None
    if (
        bundle is None
        or not _is_cuda_bf16(residual, gate, update)
        or gate.requires_grad
        or residual.shape != update.shape
        or residual.ndim != 3
        or residual.shape[0] != 1
        or idx.ndim != 1
        or idx.numel() != residual.shape[1]
    ):
        COUNTERS["fallback"] += 1
        g = gate.index_select(0, idx)
        if residual.ndim == 3 and g.ndim == 2:
            g = g.unsqueeze(0)
        return residual + (g * update).to(residual.dtype)

    return bundle.GatedResidual.apply(residual, gate.contiguous(), idx, update)


def qk_norm_rope(
    norm: Any,
    x: Any,
    cos: Any,
    sin: Any,
    *,
    rotary_fn: Any = None,
) -> Any:
    """Compute ``rotary_fn(norm(x), cos, sin)`` on ``[B, S, H, D]`` tensors."""

    import torch

    weight = norm.weight
    eps = norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps
    bundle = _get_triton_bundle() if _ENABLED else None
    if (
        bundle is None
        or not _is_cuda_bf16(x, weight)
        or weight.requires_grad
        or x.ndim != 4
        or x.shape[0] != 1
        or x.shape[-1] != 128
        or cos.shape != sin.shape
        or cos.ndim != 2
        or cos.shape[0] != x.shape[1]
        or cos.shape[-1] % 2 != 0
        or cos.shape[-1] > x.shape[-1]
        or cos.dtype != torch.float32
        or cos.requires_grad
        or sin.requires_grad
    ):
        COUNTERS["fallback"] += 1
        if rotary_fn is None:
            from .transformer import apply_rotary_emb as rotary_fn
        return rotary_fn(norm(x), cos, sin)

    eps_value = float(torch.tensor(eps, dtype=x.dtype).item())
    return bundle.QKNormRope.apply(x, weight, cos.contiguous(), sin.contiguous(), eps_value)


def qk_norm(norm: Any, x: Any) -> Any:
    """Compute per-head ``norm(x)`` without rotary rotation."""

    import torch

    weight = norm.weight
    eps = norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps
    bundle = _get_triton_bundle() if _ENABLED else None
    if (
        bundle is None
        or not _is_cuda_bf16(x, weight)
        or weight.requires_grad
        or x.ndim != 4
        or x.shape[0] != 1
        or x.shape[-1] != 128
    ):
        COUNTERS["fallback"] += 1
        return norm(x)

    eps_value = float(torch.tensor(eps, dtype=x.dtype).item())
    return bundle.QKNorm.apply(x, weight, eps_value)


def swiglu(projected: Any) -> Any:
    """Compute ``up * silu(gate)`` from ``projected`` ``[..., 2 * inner_dim]``."""

    import torch

    bundle = _get_triton_bundle() if _SWIGLU else None
    if (
        bundle is None
        or not projected.is_cuda
        or projected.dtype != torch.bfloat16
        or projected.shape[-1] % 2 != 0
    ):
        COUNTERS["fallback"] += 1
        hidden, gate = projected.chunk(2, dim=-1)
        return hidden * torch.nn.functional.silu(gate)
    return bundle.SwiGLU.apply(projected)


def _fused_swiglu_forward(self: Any, hidden_states: Any) -> Any:
    return swiglu(self.proj(hidden_states))


def unpack_adaln_projections(
    adaln_proj: Any,
    temb: Any,
    *,
    modality_num: int = 3,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Unpack ``(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)`` tables."""

    import torch

    temb_in = temb
    if isinstance(adaln_proj, torch.nn.Linear):
        temb_in = temb.to(adaln_proj.weight.dtype)
    out = adaln_proj(temb_in)
    if isinstance(out, (tuple, list)):
        if len(out) != 6:
            raise ValueError(f"adaln_proj returned {len(out)} tensors, expected 6")
        return tuple(out)  # type: ignore[return-value]
    hidden_dim = int(out.shape[-1]) // (6 * modality_num)
    return out.reshape(-1, 6, hidden_dim).unbind(dim=1)


def _fused_block_forward(
    self: Any,
    hidden_states: Any,
    temb: Any,
    adaln_indices: Any,
    rotary_emb: tuple[Any, Any],
    attention_mask: Any = None,
) -> Any:
    """Fused AdaLN modulation + gated residual forward for MiniMax-H3 transformer blocks."""

    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = unpack_adaln_projections(
        self.adaln_proj, temb
    )
    norm_hidden_states = rmsnorm_modulate(
        self.norm1, hidden_states, scale_msa, shift_msa, adaln_indices
    )
    attn_output = self.attn(norm_hidden_states, rotary_emb, attention_mask)
    hidden_states = gated_residual(hidden_states, gate_msa, adaln_indices, attn_output)
    norm_hidden_states = rmsnorm_modulate(
        self.norm2, hidden_states, scale_mlp, shift_mlp, adaln_indices
    )
    ff_output = self.ff(norm_hidden_states)
    return gated_residual(hidden_states, gate_mlp, adaln_indices, ff_output)


def block_transpose(src: Any, outer: int, inner: int, width: int) -> Any:
    """View ``src`` as ``[outer, inner, width]`` and return contiguous ``[inner, outer, width]``."""

    if int(src.numel()) != outer * inner * width:
        raise ValueError(
            f"block_transpose numel={src.numel()} != outer*inner*width={outer * inner * width}"
        )
    bundle = _get_triton_bundle()
    if bundle is not None and src.is_cuda:
        return bundle.block_transpose(src, outer, inner, width)
    COUNTERS["fallback"] += 1
    return src.contiguous().reshape(outer, inner, width).transpose(0, 1).contiguous()


def configure_fused_ops(*, fused_block: bool, fused_swiglu: bool) -> None:
    """Enable or disable fused block modulation and fused SwiGLU in-process."""

    global _ENABLED, _SWIGLU
    _ENABLED = bool(fused_block)
    _SWIGLU = bool(fused_swiglu)


__all__ = [
    "COUNTERS",
    "_fused_block_forward",
    "_fused_swiglu_forward",
    "block_transpose",
    "configure_fused_ops",
    "fused_enabled",
    "gated_residual",
    "qk_norm",
    "qk_norm_rope",
    "rmsnorm_modulate",
    "swiglu",
    "swiglu_fused_enabled",
    "unpack_adaln_projections",
]
