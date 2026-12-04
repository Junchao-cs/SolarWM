"""Cache live prefix-processing boundaries, not GEMM internals.

Keep all allocations/aliases, waits, QKV communication, global transposes and
video arithmetic. During three denoise reuses, omit only the prefix QKV
position-transform/geometry BMM/Triton work between the three forward waits
and the second prefix FlashAttention. The text-prefix cache owns attention outputs.
Restore only dirty live views at the region exit. Do not skip these calls on refresh.
"""
import ast
import re
from . import text_prefix as old

WAIT='torch.ops._c10d_functional.wait_tensor.default'
SEND='torch.ops._c10d_functional.all_to_all_single.default'


def collective_transposes(calls, sends, kernels):
    # Generated suffixes are local to each rank's wrapper. The three layout
    # conversions must read the actual Q/K/V collective results after their
    # respective waits and write only their second argument. Never cache them.
    pending = set(sends)
    waited = set()
    retained = set()
    for call in calls:
        name = old.call_name(call)
        first = call.args[0].id if call.args and isinstance(call.args[0], ast.Name) else None
        if name == WAIT:
            waited.add(first)
        elif re.fullmatch(r"triton_poi_fused_cat_slice_view_\d+\.run", name):
            if (first not in pending or first not in waited or kernels.get(name) != [1]
                    or len(call.args) != 6 or not isinstance(call.args[1], ast.Name)):
                raise ValueError("unexpected collective transpose ABI or input")
            pending.remove(first)
            retained.add(name)
    if pending or len(sends) != 3 or len(retained) != 1:
        raise ValueError("unmatched Q/K/V global transposes")
    return retained


def load_names(node):
    return {x.id for x in ast.walk(node) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load)}


def kernel_writes(source):
    result={}
    for n in ast.parse(source).body:
        if not isinstance(n,ast.Assign) or not isinstance(n.value,ast.Call) or old.call_name(n.value)!='async_compile.triton':continue
        text=n.value.args[1].value
        f=next(x for x in ast.parse(text).body if isinstance(x,ast.FunctionDef))
        args=[x.arg for x in f.args.args]
        stored=set()
        for call in ast.walk(f):
            if isinstance(call,ast.Call) and ast.unparse(call.func)=='tl.store':
                pointers=load_names(call.args[0])&set(args)
                pointers={p for p in pointers if 'ptr' in p}
                if len(pointers)!=1:raise ValueError('unresolved kernel store')
                stored|=pointers
        if stored:result[n.targets[0].id+'.run']=[args.index(x) for x in sorted(stored)]
    return result


def regions(body,flash,kernels):
    """Conservative alias/liveness check of each of 50 concrete prefix regions."""
    indices={id(n.value):i for i,n in enumerate(body) if isinstance(n,(ast.Assign,ast.Expr)) and isinstance(n.value,ast.Call)}
    send_indices=[i for i,n in enumerate(body) if isinstance(n,ast.Assign) and old.call_name(n.value)==SEND]
    wait_indices=[i for i,n in enumerate(body) if isinstance(n,ast.Expr) and old.call_name(n.value)==WAIT]
    specs=[]
    for layer in range(50):
        f,z=flash[2+layer*2:4+layer*2]
        sends=[i for i in send_indices if i<indices[id(f)]][-3:]
        if len(sends)!=3:raise ValueError('three QKV sends required')
        lo=next(i for i in wait_indices if i>sends[-1])
        hi=indices[id(z)]+1
        while hi<len(body):
            n=body[hi]
            if isinstance(n,ast.Delete):hi+=1;continue
            if isinstance(n,ast.Assign) and isinstance(n.value,ast.Subscript):hi+=1;continue
            if isinstance(n,ast.Expr) and old.call_name(n.value).startswith('assert_'):hi+=1;continue
            break
        calls=[n.value for n in body[lo:hi] if isinstance(n,(ast.Expr,ast.Assign)) and isinstance(n.value,ast.Call)]
        if sum(old.call_name(c)==WAIT for c in calls)!=3:raise ValueError('prefix wait count changed')
        names = [body[i].targets[0].id for i in sends]
        global_ops = collective_transposes(calls, names, kernels)
        selected=[]
        for n in body[lo:hi]:
            if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call):
                name=old.call_name(n.value)
                if name==WAIT or name in global_ops or name.startswith('assert_'):continue
                if name=='extern_kernels.bmm' or name.startswith('triton_') and name.endswith('.run'):
                    selected.append(n)
                else:raise ValueError('unknown effect inside prefix region: '+name)
        if not selected:raise ValueError('empty prefix region')
        specs.append(dict(layer=layer,lo=lo,hi=hi,selected=selected,global_ops=global_ops))
    # Track live buffer aliases across the entire schedule; no runtime tensors
    # are read by this analysis. Old generated buffers use unique names.
    roots={};serial=0;bylo={s['lo']:s for s in specs};byhi={s['hi']:s for s in specs}
    last_load={}
    for i,n in enumerate(body):
        for name in load_names(n):last_load[name]=i
    active=None
    for i,n in enumerate(body):
        if i in bylo:
            active=bylo[i];active['dirty']=set();active['global_roots']=set()
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
            target=n.targets[0].id
            if target.startswith('buf'):
                value=n.value;alias=None
                if isinstance(value,ast.Name):alias=value.id
                elif isinstance(value,ast.Call) and old.call_name(value)=='reinterpret_tensor':alias=value.args[0].id
                elif isinstance(value,ast.Subscript) and isinstance(value.value,ast.Name):alias=value.value.id
                if alias in roots:roots[target]=roots[alias]
                else:serial+=1;roots[target]=serial
        if active is not None and isinstance(n,ast.Expr) and isinstance(n.value,ast.Call):
            call=n.value;name=old.call_name(call)
            if name in active['global_ops'] or n in active['selected']:
                if name=='extern_kernels.bmm':outs=[k.value for k in call.keywords if k.arg=='out']
                else:
                    if name not in kernels:raise ValueError('missing source store ABI: '+name)
                    outs=[call.args[j] for j in kernels[name]]
                for out in outs:
                    if not isinstance(out,ast.Name) or out.id not in roots:raise ValueError('nonlocal store')
                    active['global_roots' if name in active['global_ops'] else 'dirty'].add(roots[out.id])
        if isinstance(n,ast.Delete):
            for target in n.targets:
                if isinstance(target,ast.Name):roots.pop(target.id,None)
        if i+1 in byhi:
            s=byhi[i+1]
            if s['dirty']&s['global_roots']:raise ValueError('prefix writes alias live global QKV')
            s['live']=sorted(name for name,root in roots.items() if root in s['dirty'] and last_load.get(name,-1)>=s['hi'])
            if not s['live'] or len(s['live'])>64:raise ValueError('unexpected prefix live boundary')
            active=None
    return specs


class PrefixBank(old.PrefixBank):
    def __init__(self):
        super().__init__();self.boundary_enabled=False;self.boundary_reports=[]

    def boundary(self,key,values):
        if not self.boundary_enabled or self.mode=='bypass':return
        if self.mode=='fill':
            import torch
            if key not in self.values:
                if torch.cuda.is_current_stream_capturing():raise RuntimeError('boundary allocation during capture')
                self.values[key]=tuple(torch.empty_strided(x.shape,x.stride(),dtype=x.dtype,device=x.device) for x in values)
            saved=self.values[key]
            if len(saved)!=len(values):raise RuntimeError('boundary arity changed')
            for prior,x in zip(saved,values):
                if (x.shape,x.stride(),x.dtype,x.device)!=(prior.shape,prior.stride(),prior.dtype,prior.device):raise RuntimeError('boundary fill shape changed')
                prior.copy_(x)
            self.prepared.add(key);return
        if self.mode!='reuse' or key not in self.prepared:raise RuntimeError('boundary reuse before fill')
        saved=self.values[key]
        if len(saved)!=len(values):raise RuntimeError('boundary arity changed')
        for out,prior in zip(values,saved):
            if (out.shape,out.stride(),out.dtype,out.device)!=(prior.shape,prior.stride(),prior.dtype,prior.device):raise RuntimeError('boundary shape changed')
            out.copy_(prior)
