"""Delay each matched output-exchange wait until independent modulation is enqueued."""
import ast
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import json

COMM = 'torch.ops._c10d_functional.all_to_all_single.default'
WAIT = 'torch.ops._c10d_functional.wait_tensor.default'


def callee(node):
    if isinstance(node, (ast.Expr, ast.Assign)) and isinstance(node.value, ast.Call):
        return ast.unparse(node.value.func)
    return ''


def is_tensor(name):
    return name.startswith('buf') or name.startswith('arg')


def alias_roots(body):
    # Collect every possible binding including conditional prefix/geometry paths.
    bindings = defaultdict(set)
    for stmt in body:
        for item in ast.walk(stmt):
            if not isinstance(item, ast.Assign) or len(item.targets) != 1 or not isinstance(item.targets[0], ast.Name):
                continue
            target = item.targets[0].id
            if not is_tensor(target):
                continue
            expr = item.value
            if isinstance(expr, ast.Name) and is_tensor(expr.id):
                bindings[target].add(expr.id)
            elif isinstance(expr, ast.Call) and ast.unparse(expr.func) == 'reinterpret_tensor':
                if not isinstance(expr.args[0], ast.Name):
                    raise ValueError('Unknown view base')
                bindings[target].add(expr.args[0].id)
            else:
                bindings[target].add('#'+target)
    @lru_cache(None)
    def roots(name):
        if name.startswith('#') or name not in bindings:
            return {name}
        return set().union(*(roots(src) for src in bindings[name]))
    return roots


def rewrite(unit):
    scopes = [n for n in ast.walk(unit) if isinstance(n, ast.With) and
              sum(callee(s) == COMM for s in n.body) == 200]
    if len(scopes) != 1:
        raise ValueError('Expected one SP8 scope with 200 collectives')
    body = scopes[0].body
    roots = alias_roots(body)
    launches = [i for i, s in enumerate(body) if callee(s) == COMM]
    records = []
    for layer, i in enumerate(launches[3::4]):
        launch = body[i]
        send, recv = launch.value.args[0].id, launch.targets[0].id
        j = i+3
        if [callee(s) for s in body[i+1:j+1]] != ['assert_size_stride', 'assert_alignment', WAIT]:
            raise ValueError('Expected metadata checks and immediate output wait')
        if ast.unparse(body[j].value.args[0]) != recv:
            raise ValueError('Mismatched collective wait')
        if layer == 49:
            continue
        k = next(k for k in range(j+1, min(j+14,len(body))) if callee(body[k]) == 'extern_kernels.addmm')
        moved_across = body[j+1:k+1]
        allowed = {'get_raw_stream','empty_strided_cuda','extern_kernels.addmm'}
        gpu_ops = []
        touched = set()
        for stmt in moved_across:
            name = callee(stmt)
            if isinstance(stmt, ast.Expr):
                if name.endswith('.run') and 'to_copy_addmm_silu' in name:
                    gpu_ops.append('silu')
                elif name == 'extern_kernels.addmm':
                    gpu_ops.append('addmm')
                else:
                    raise ValueError(f'Unexpected calculation: {name}')
            elif not (isinstance(stmt, ast.Delete) or (isinstance(stmt, ast.Assign)
                      and (isinstance(stmt.value, ast.Name) or name in allowed))):
                raise ValueError(f'Unrecognized binding: {ast.unparse(stmt)}')
            for n in ast.walk(stmt):
                if isinstance(n, ast.Name) and is_tensor(n.id):
                    touched.update(roots(n.id))
        if gpu_ops != ['silu','addmm'] or touched & (roots(send) | roots(recv)):
            raise ValueError(f'Modulation aliases pending exchange in layer {layer}')
        # Keep the launch order, both buffer lifetimes, and all GPU calls.
        wait = body.pop(j)
        body.insert(k,wait)
        records.append(dict(layer=layer, send=send, receive=recv, wait_line=wait.lineno,
                            modulation_line=body[k-1].lineno))
    if len(records) != 49:
        raise ValueError('Expected 49 matched modulation blocks')
    return records


def install():
    from . import qkvo_merge
    from ..graph import resident_prefix
    previous_transform = resident_prefix.transform
    def transform(method,module,bank,phase,directory,operators):
        original = qkvo_merge.route_rank_gemms
        def route(unit):
            result = original(unit)
            records = rewrite(unit)
            path = Path(directory)/f'{phase}-output-schedule.json'
            path.write_text(json.dumps(records))
            print(f'OUTPUT_SCHEDULE rank={operators.rank} phase={phase} layers={len(records)}', flush=True)
            return result
        qkvo_merge.route_rank_gemms = route
        try:
            return previous_transform(method,module,bank,phase,directory,operators)
        finally:
            qkvo_merge.route_rank_gemms = original
    resident_prefix.transform = transform
