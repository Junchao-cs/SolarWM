"""Run the compact history-K RoPE producer while the V exchange is in flight."""
import ast
import json
from pathlib import Path
from .output_schedule import alias_roots, callee, COMM, WAIT


def names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def rewrite(unit, writes):
    body, = (s.body for s in ast.walk(unit) if isinstance(s,ast.With) and sum(callee(n)==COMM for n in s.body)==200)
    roots = alias_roots(body)
    launches=[n for n in body if callee(n)==COMM]
    rotations=[n for n in body if callee(n).startswith('triton_poi_fused__to_copy_add_cat_clone_mul_neg_slice_split_transpose_unsqueeze_') and len(n.value.args)==11]
    assert len(rotations)==50
    receipt=[]
    for layer in range(1,50):
        rotate=rotations[layer]
        call=rotate.value
        vrecv=launches[4*layer+2].targets[0].id
        wait, = (i for i,n in enumerate(body) if callee(n)==WAIT and ast.unparse(n.value.args[0])==vrecv)
        end=body.index(rotate)
        group=body[end-5:end+1]
        alloc,alias,release,numel,stream,_=group
        assert callee(alloc)=='empty_strided_cuda' and isinstance(alias,ast.Assign) and isinstance(alias.value,ast.Name)
        assert alias.value.id==alloc.targets[0].id and isinstance(release,ast.Delete) and release.targets[0].id==alias.value.id
        assert alias.targets[0].id==call.args[0].id and set(writes[callee(rotate)])=={0}
        assert callee(stream)=='get_raw_stream' and numel.targets[0].id==call.args[-1].id
        assert wait<end-5
        crossed=body[wait:end-5]
        input_names={n.id for n in call.args[1:-1] if isinstance(n,ast.Name)}
        assert len(input_names)==len(call.args[1:-1])
        protected=set().union(*(roots(n) for n in input_names if n.startswith(('buf','arg'))))
        fresh=names(alias)|{numel.targets[0].id}
        assert not fresh & set().union(*(names(s) for s in crossed))
        for stmt in crossed:
            bound={n.id for n in ast.walk(stmt) if isinstance(n,ast.Name) and isinstance(n.ctx,(ast.Store,ast.Del))}
            assert not bound & input_names,(layer,bound & input_names)
            for c in ast.walk(stmt):
                if not isinstance(c,ast.Call):
                    continue
                op=ast.unparse(c.func)
                if op in writes:
                    dest=[c.args[i] for i in writes[op]]
                elif op.startswith('extern_kernels.'):
                    dest=[k.value for k in c.keywords if k.arg=='out']
                    assert len(dest)==1,op
                elif op in ('reinterpret_tensor','empty_strided_cuda','get_raw_stream','assert_size_stride','assert_alignment',
                            WAIT,'_h3_prefix_bank.flash','_h3_prefix_bank.geometry_compute','_h3_prefix_bank.fetch'):
                    continue
                else:
                    # Opaque calls may write any passed tensor, including a tuple element.
                    dest=c.args+[k.value for k in c.keywords]
                written=set().union(*(roots(n) for d in dest for n in names(d) if n.startswith(('buf','arg'))))
                assert not protected & written,(layer,op,protected & written)
        del body[end-5:end+1]
        body[wait:wait]=group
        receipt.append(dict(layer=layer,rotary_line=rotate.lineno,wait_line=crossed[0].lineno))
    return receipt


def install():
    from ..compile import geometry as geom
    from . import output_schedule
    from ..graph import resident_prefix
    previous=resident_prefix.transform
    def transform(method,module,bank,phase,directory,operators):
        if phase!='denoise':
            return previous(method,module,bank,phase,directory,operators)
        original=output_schedule.rewrite
        effects=geom.prior.kernel_writes(Path(module.__file__).read_text())
        def schedule(unit):
            out=original(unit)
            receipt=rewrite(unit,effects)
            (Path(directory)/'denoise-value-schedule.json').write_text(json.dumps(receipt))
            print(f'VALUE_SCHEDULE rank={operators.rank} layers={len(receipt)}',flush=True)
            return out
        output_schedule.rewrite=schedule
        try:return previous(method,module,bank,phase,directory,operators)
        finally:output_schedule.rewrite=original
    resident_prefix.transform=transform
