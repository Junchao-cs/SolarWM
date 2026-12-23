"""Materialize chronological FA4 rows from the five-slot positioned ring."""

import triton
import triton.language as tl


@triton.jit
def _rounded(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _restore(K, V, COS, SIN, DK, DV, N, SRC, DST, STEP, BLOCK: tl.constexpr):
    # One CTA owns complete heads in one layer. Source and destination are
    # disjoint; no whole-history scratch tensor or rotation of rounded keys.
    head = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    layer = tl.program_id(1)
    valid = (head < N)[:, None]
    src = layer * SRC + head[:, None] * 128
    dst = layer * DST + head[:, None] * 128
    t = tl.arange(0, 16)[None, :]
    phase = (head // 7)[:, None] * STEP + t
    a = tl.load(K + src + t, valid, 0.0).to(tl.float32)
    b = tl.load(K + src + 48 + t, valid, 0.0).to(tl.float32)
    ca = tl.load(COS + phase, valid, 0.0).to(tl.float32)
    cb = tl.load(COS + phase + 48, valid, 0.0).to(tl.float32)
    sa = tl.load(SIN + phase, valid, 0.0).to(tl.float32)
    sb = tl.load(SIN + phase + 48, valid, 0.0).to(tl.float32)
    tl.store(DK + dst + t, _rounded(a * ca) + _rounded(-b * sa), valid)
    tl.store(DK + dst + 48 + t, _rounded(b * cb) + _rounded(a * sb), valid)
    # XY and PRoPE are already in their final BF16 representation.
    x = tl.arange(0, 32)[None, :] + 16
    y = tl.arange(0, 64)[None, :] + 64
    v = tl.arange(0, 128)[None, :]
    tl.store(DK + dst + x, tl.load(K + src + x, valid, 0.0), valid)
    tl.store(DK + dst + y, tl.load(K + src + y, valid, 0.0), valid)
    tl.store(DV + dst + v, tl.load(V + src + v, valid, 0.0), valid)


def restore(src, dst, cos, sin):
    rows = src.size(3)
    if (
        src.shape != (2, 50, 1, rows, 7, 128)
        or src.shape != dst.shape
        or src.stride()[3:] != (896, 128, 1)
        or dst.stride()[3:] != (896, 128, 1)
        or cos.shape != (rows, 96)
        or sin.shape != cos.shape
        or cos.stride() != sin.stride()
        or cos.stride(-1) != 1
        or not (src.dtype == dst.dtype == cos.dtype == sin.dtype)
    ):
        raise ValueError("Expected dense H3 joint heads and aligned rotation rows")
    _restore[(triton.cdiv(rows * 7, 32), 50)](
        src[0],
        src[1],
        cos,
        sin,
        dst[0],
        dst[1],
        rows * 7,
        src.stride(1),
        dst.stride(1),
        cos.stride(0),
        BLOCK=32,
        num_warps=4,
    )
