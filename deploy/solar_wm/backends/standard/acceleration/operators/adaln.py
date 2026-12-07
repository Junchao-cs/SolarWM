"""Instrument the 50 compiled main-block modulation projections and their actual replays."""
import ast
import torch

WIDTH = 96768


def sites(unit):
    found = []
    for c in ast.walk(unit):
        if not isinstance(c,ast.Call) or ast.unparse(c.func) != 'extern_kernels.addmm':
            continue
        if len(c.args)!=3 or not isinstance(c.args[2],ast.Call):
            continue
        weight=c.args[2]
        if ast.unparse(weight.func)!='reinterpret_tensor' or ast.unparse(weight.args[1])!='(2688, 96768)':
            continue
        kw={k.arg:k.value for k in c.keywords}
        assert set(kw)=={'out','alpha','beta'} and kw['alpha'].value==kw['beta'].value==1
        assert isinstance(kw['out'],ast.Name) and isinstance(c.args[1],ast.Name)
        found.append(c)
    found.sort(key=lambda c:c.lineno)
    assert len(found)==50 and len({c.args[2].args[0].id for c in found})==50
    return found


def time_key(phase,times):
    assert times.ndim==1 and times.dtype==torch.float32
    return phase+'-'+times.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes().hex()


def install():
    from ..graph import resident_prefix
    from . import layout_variant
    from .cache_mode import Cache
    import os
    rank=int(os.environ['RANK'])
    state=Cache(None, rank)
    original=resident_prefix.transform
    def transform(method,module,bank,phase,directory,operators):
        module._adaln_project=state.bind_function(phase,bank)
        if hasattr(state,"register_module"):state.register_module(phase,module)
        parent=layout_variant.rewrite
        def rewrite(unit):
            result=parent(unit)
            calls=sites(unit)
            if hasattr(state,'prepare'):state.prepare(unit,calls,phase,module)
            for layer,c in enumerate(calls):
                c.args=[ast.Constant(layer),c.func]+c.args
                c.func=ast.copy_location(ast.Name('_adaln_project',ast.Load()),c)
            ast.fix_missing_locations(unit)
            print(f'ADALN_SITES rank={rank} phase={phase} layers=50',flush=True)
            return result
        layout_variant.rewrite=rewrite
        try:return original(method,module,bank,phase,directory,operators)
        finally:layout_variant.rewrite=parent
    resident_prefix.transform=transform
    runtime=resident_prefix.PrefixResidentRuntime
    selected=runtime._selected_step
    def step(self,*,engine,compiler,noisy):
        assert state.context is None
        state.context=(engine,self.active['slot'])
        try:
            state.enter(engine,self.active['slot'])
            return selected(self,engine=engine,compiler=compiler,noisy=noisy)
        finally:state.context=None
    runtime._selected_step=step
    cursor=resident_prefix.SessionCursor
    take=cursor.take
    def select(self,refresh=False):
        ordinal=self.ordinal
        state.select(ordinal)
        return take(self,refresh)
    cursor.take=select
