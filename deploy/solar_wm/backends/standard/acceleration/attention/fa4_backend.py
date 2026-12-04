"""Bind FA4 to the long-video attention call in compiled steady SP8 graphs."""
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch
from deploy.solar_wm.backends.standard.acceleration.operators.portable import PortableOperators

OP = 'torch.ops.aten._scaled_dot_product_cudnn_attention.default'


class WithOverride:
    def __init__(self, original, **changes):
        self.original = original
        vars(self).update(changes)

    def __getattr__(self, key):
        return getattr(self.original, key)


def validate_sites(path):
    text = Path(path).read_text()
    # Compile-generated source can be several MB. Only inspect the runner method.
    fn = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name=='Runner')
    fn = next(n for n in fn.body if isinstance(n,ast.FunctionDef) and n.name=='call')
    targets = {n.targets[0].id for n in ast.walk(fn) if isinstance(n,ast.Assign)
               and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute)
               and n.value.func.attr=='default' and ast.unparse(n.value.func)==OP}
    parents={id(child): node for node in ast.walk(fn) for child in ast.iter_child_nodes(node)}
    uses={name:0 for name in targets}
    for n in ast.walk(fn):
        if isinstance(n,ast.Name) and n.id in targets and isinstance(n.ctx,ast.Load):
            parent=parents[id(n)]
            assert isinstance(parent,ast.Subscript) and isinstance(parent.slice,ast.Constant) and parent.slice.value==0
            uses[n.id]+=1
    assert len(targets)==50 and set(uses.values())=={1},(path,len(targets),set(uses.values()))
    return hashlib.sha256(text.encode()).hexdigest()


def install():
    original = PortableOperators._bind_module
    from flash_attn.cute.interface import flash_attn_func
    def video(owner,q,k,v,bias,compute_lse):
        # The bound request contains the unpadded rows of the current forward.
        # Five prior chunks contribute only their video rows to the K/V window.
        prompt, prefix, current_rows = owner.request
        query_rows = 5 * 1008
        if (prefix != prompt + 1008 or current_rows != prefix + 526 + query_rows
                or q.shape != (1,7,query_rows,128)
                or k.shape != v.shape or k.shape != (1,7,current_rows + 5 * query_rows,128)):
            raise ValueError(("invalid steady attention layout", owner.request, q.shape, k.shape, v.shape))
        assert q.dtype==k.dtype==v.dtype==torch.bfloat16 and bias is None and compute_lse is False
        # Use the tensors produced by Inductor, with stride-only views on input and output.
        out=flash_attn_func(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),causal=False)
        if isinstance(out,tuple):
            out=out[0]
        return (out.transpose(1,2),)
    def bind(owner,module,path):
        phase=owner.current_phase
        if phase is not None and phase[0]==5 and hasattr(module,'Runner') and id(module) not in owner.modules:
            digest=validate_sites(path)
            print(f'attention_bound rank={owner.rank} phase={phase} backend=FA4 sites=50 wrapper={digest}',flush=True)
            assert module.torch is torch
            def bound_video(q,k,v,bias,compute_lse):
                return video(owner,q,k,v,bias,compute_lse)
            aten=WithOverride(torch.ops.aten,_scaled_dot_product_cudnn_attention=SimpleNamespace(default=bound_video))
            module.torch=WithOverride(torch,ops=WithOverride(torch.ops,aten=aten))
        return original(owner,module,path)
    PortableOperators._bind_module=bind
