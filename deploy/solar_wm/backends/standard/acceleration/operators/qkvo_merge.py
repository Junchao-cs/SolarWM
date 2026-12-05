"""Merge the 200 main-block attention adapters in the in-memory benchmark replica."""
import ast
from collections import Counter
import json
from pathlib import Path

from ..compile.ffn_plan import weight

_NAMES = ('to_q', 'to_k', 'to_v', 'to_out.0')


def route_rank_gemms(unit):
    """Leave the base-weight GEMMs and previously specialized FFNs intact."""
    count = 0
    for call in ast.walk(unit):
        if not isinstance(call, ast.Call) or ast.unparse(call.func) != 'extern_kernels.mm':
            continue
        if len(call.args) != 2 or [k.arg for k in call.keywords] != ['out']:
            continue
        view = weight(call)
        if view is None or 384 not in view[0]:
            continue
        call.args.insert(0, call.func)
        call.func = ast.copy_location(ast.Name('_qkvo_mm', ast.Load()), call.func)
        count += 1
    if count < 400:
        raise RuntimeError(f'Expected at least 400 rank-384 GEMM sites, found {count}')
    return ast.fix_missing_locations(unit)


def merge_weights(engine):
    import torch

    pointers = {}
    blocks = engine.base.transformer_blocks
    if len(blocks) != 50:
        raise ValueError(f'Unexpected number of main blocks: {len(blocks)}')
    allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.no_grad():
            for index, block in enumerate(blocks):
                for name in _NAMES:
                    adapter = block.attn.get_submodule(name)
                    if (list(adapter.active_adapters) != ['default'] or adapter.merged
                            or adapter.training or adapter.disable_adapters):
                        raise ValueError(f'Unexpected adapter state at {index}.{name}')
                    w = adapter.base_layer.weight
                    a = adapter.lora_A['default'].weight
                    b = adapter.lora_B['default'].weight
                    scale = float(adapter.scaling['default'])
                    if (a.shape != (384, w.shape[1]) or b.shape != (w.shape[0], 384)
                            or scale != 1 or any(t.dtype != torch.bfloat16 or t.device != engine.device
                                                 for t in (w, a, b))):
                        raise ValueError(f'Unexpected adapter tensors at {index}.{name}')
                    for side, tensor in [('A', a), ('B', b)]:
                        ptr = tensor.data_ptr()
                        if ptr in pointers:
                            raise ValueError('Shared adapter weight')
                        pointers[ptr] = (index, name, side)
                    a32 = a.float()
                    for start in range(0, len(w), 512):
                        rows = slice(start, start + 512)
                        w[rows].copy_(torch.addmm(w[rows].float(), b[rows].float(), a32, alpha=scale))
                    # The reference graphs still run the generic adapter after the merge.
                    b.zero_()
            torch.cuda.synchronize(engine.device)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    return pointers


def install():
    from . import merged_ffn
    from ..graph import resident_prefix
    from deploy.solar_wm.backends.standard.runtime.engine import Engine

    pointers = {}
    hits = Counter()
    original_init = Engine.__init__
    original_transform = resident_prefix.transform

    def init(engine, *args, **kwargs):
        original_init(engine, *args, **kwargs)
        if pointers:
            raise RuntimeError('Duplicate in-memory QKVO merge')
        pointers.update(merge_weights(engine))
        print(f'QKVO_MERGED rank={engine.rank} count={len(pointers)//2}', flush=True)

    def transform(method, module, bank, phase, directory, operators):
        def dispatch(mm, x, w, *, out):
            target = pointers.get(w.data_ptr())
            if target is None:
                return mm(x, w, out=out)
            layer, name, side = target
            hits[phase, layer, name, side] += 1
            if side == 'B':
                # Existing epilogues and aliased buffers consume the usual BF16 delta.
                # CUDA graph captures this clear and its cost is included in B timing.
                out.zero_()
            return out

        module._qkvo_mm = dispatch
        previous = merged_ffn.specialize

        def specialize(unit):
            counts = previous(unit)
            route_rank_gemms(unit)
            return counts

        merged_ffn.specialize = specialize
        try:
            return original_transform(method, module, bank, phase, directory, operators)
        finally:
            merged_ffn.specialize = previous

    original_generate = Engine.generate

    def generate(engine, *args, **kwargs):
        report = engine.session_count == 1 and engine.index == 7
        value = original_generate(engine, *args, **kwargs)
        if report:
            expected = {(phase, i, n, side) for phase in ('denoise', 'refresh')
                        for i in range(50) for n in _NAMES for side in ('A', 'B')}
            if set(hits) != expected:
                raise RuntimeError(f'Missing captured QKVO sites: {sorted(expected - set(hits))[:16]}')
            rows = [dict(phase=p, layer=i, projection=n, side=s, capture_calls=c)
                    for (p, i, n, s), c in sorted(hits.items())]
            (Path(engine.run) / f'qkvo-rank{engine.rank}.json').write_text(json.dumps(rows))
        return value

    Engine.__init__ = init
    Engine.generate = generate
    resident_prefix.transform = transform
