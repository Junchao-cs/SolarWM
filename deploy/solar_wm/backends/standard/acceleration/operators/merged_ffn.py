"""Independent-process FFN-only merge, preserving FA4, Inductor and existing CUDA Graph scopes."""
import ast
import builtins
import json
from pathlib import Path
import torch
from ..compile import geometry as geometry
from ..graph import resident_prefix
from deploy.solar_wm.backends.standard.runtime.engine import Engine
from ..compile.ffn_plan import specialize

pointers={}
zeros={}
def validate(layer,side,part,tensor):
    if tensor.data_ptr()!=pointers[layer,side,part]:
        raise RuntimeError(f'FFN weight pointer mismatch: {layer} {side} {part}')

def skip_b(layer,side,weight,out):
    validate(layer,side,'B',weight)
    if layer==49 and side=='down':
        out.zero_()

def zero(out):
    key=(out.device,out.dtype,tuple(out.shape),tuple(out.stride()))
    if key not in zeros:
        if torch.cuda.is_current_stream_capturing():raise RuntimeError('FFN zero buffer first allocation inside capture')
        zeros[key]=torch.zeros_like(out)
    return zeros[key]

def merge(engine):
    if pointers:raise RuntimeError('duplicate merge')
    records=[]
    tf32=torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        with torch.no_grad():
            for idx,block in enumerate(engine.base.transformer_blocks):
                for side,mod,shape in [('up',block.ff.net[0].proj,(28672,5376)),('down',block.ff.net[2],(5376,14336))]:
                    assert list(mod.active_adapters)==['default'] and not mod.merged and not mod.disable_adapters
                    w=mod.base_layer.weight;a=mod.lora_A['default'].weight;b=mod.lora_B['default'].weight
                    assert w.shape==shape and a.shape==(384,shape[1]) and b.shape==(shape[0],384)
                    assert w.dtype==a.dtype==b.dtype==torch.bfloat16 and w.device==a.device==b.device==engine.device
                    scale=float(mod.scaling['default']);assert scale==1 and mod.training is False
                    pointers[idx,side,'A']=a.data_ptr();pointers[idx,side,'B']=b.data_ptr()
                    af=a.float()
                    # Merge into the working model after the EMA checkpoint is applied. Bound temporary VRAM.
                    for off in range(0,shape[0],512):
                        end=min(off+512,shape[0])
                        chunk=torch.addmm(w[off:end].float(),b[off:end].float(),af,alpha=scale)
                        w[off:end].copy_(chunk)
                    del af,chunk
                    # Unmodified reference graphs still execute the standard PEFT path. Their delta is now zero.
                    b.zero_()
                    records.append(dict(layer=idx,projection=side,scale=scale,rank=a.shape[0],shape=shape))
            torch.cuda.synchronize(engine.device)
    finally:
        torch.backends.cuda.matmul.allow_tf32=tf32
    assert len(records)==100 and len(set(pointers.values()))==200
    (Path(engine.run)/f'ffn-merge-rank{engine.rank}.json').write_text(json.dumps(records))
    print(f'FFN_MERGE_READY rank={engine.rank} merged_projections=100',flush=True)

def install():
    init0=Engine.__init__
    def init(engine,*a,**kw):
        init0(engine,*a,**kw)
        merge(engine)
    Engine.__init__=init
    transform0=resident_prefix.transform
    def transform(method,module,bank,phase,directory,operators):
        from ..graph import window_kv
        if not hasattr(bank,'positioned_window'):bank.positioned_window=window_kv.Window(bank)
        module._positioned_window=bank.positioned_window
        module._h3_ffn_validate=validate;module._h3_ffn_skip_b=skip_b;module._h3_ffn_zero=zero
        assert 'compile' not in vars(geometry)
        def compile_ffn(unit,filename,mode):
            assert isinstance(unit,ast.Module) and mode=='exec'
            counts=specialize(unit)
            window_kv.rewrite(unit)
            print(f'FFN_STEADY_PLAN rank={operators.rank} phase={phase} counts={dict(counts)}',flush=True)
            return builtins.compile(unit,filename,mode)
        geometry.compile=compile_ffn
        try:return transform0(method,module,bank,phase,directory,operators)
        finally:del geometry.compile
    resident_prefix.transform=transform
