"""Reuse camera-matrix construction across layers of the same forward.

Not a camera-origin change and not cross-chunk caching. The first layer of
EVERY full denoise or refresh recomputes the original two geometry matrices.
Later layers reuse only those matrices, keeping original feature BMMs. A
non-captured shadow checks all layer outputs before graph capture.
"""
import ast
import hashlib
from pathlib import Path
from types import MethodType
from ..graph import prefix_region as base
prior=base.base
old=prior.old



def poly(node):
    """Exact integer polynomial for generated shape/stride metadata only."""
    if isinstance(node,ast.Constant) and type(node.value) is int:return {():node.value}
    if isinstance(node,ast.Name):return {(node.id,):1}
    if not isinstance(node,ast.BinOp):raise ValueError('unknown shape expression')
    a,b=poly(node.left),poly(node.right);out={}
    if isinstance(node.op,(ast.Add,ast.Sub)):
        out=dict(a)
        for k,v in b.items():out[k]=out.get(k,0)+v*(-1 if isinstance(node.op,ast.Sub) else 1)
    elif isinstance(node.op,ast.Mult):
        for ka,va in a.items():
            for kb,vb in b.items():
                k=tuple(sorted(ka+kb));out[k]=out.get(k,0)+va*vb
    else:raise ValueError('unknown shape operation')
    return {k:v for k,v in out.items() if v}

def dense_span(shape,strides):
    if not isinstance(shape,ast.Tuple) or not isinstance(strides,ast.Tuple) or len(shape.elts)!=len(strides.elts):return None
    product=ast.Constant(1);extent=ast.Constant(1)
    for size,stride in zip(shape.elts,strides.elts):
        product=ast.BinOp(product,ast.Mult(),size)
        extent=ast.BinOp(extent,ast.Add(),ast.BinOp(ast.BinOp(size,ast.Sub(),ast.Constant(1)),ast.Mult(),stride))
    try:a,b=poly(product),poly(extent)
    except ValueError:return None  # Unrelated non-polynomial layouts remain unproven.
    return a if a==b else None

def layouts_before(body,start):
    layouts={}
    for s in body[:start]:
        if not isinstance(s,ast.Assign) or len(s.targets)!=1 or not isinstance(s.targets[0],ast.Name):continue
        name=s.targets[0].id;v=s.value
        if isinstance(v,ast.Name):layouts[name]=layouts.get(v.id)
        elif isinstance(v,ast.Call):
            c=old.call_name(v)
            if c=='empty_strided_cuda':layouts[name]=dense_span(v.args[0],v.args[1])
            elif c=='reinterpret_tensor':
                offset=v.args[3]
                span=dense_span(v.args[1],v.args[2])
                layouts[name]=span if isinstance(offset,ast.Constant) and offset.value==0 and span==layouts.get(v.args[0].id) else None
    return layouts


def scratch_overwritten(body,start,name,kernels,layoutmap=None):
    """Track direct aliases until an original output-only geometry writer.

    A generated scratch allocation may survive under a new name for the next
    layer. Metadata aliases are not tensor reads. Reject every other consumer,
    partial-span reinterpret alias, or in-place reader. Only the exact geometry writer ABI
    is admitted; runtime equality remains a separate required check.
    """
    aliases={name};span=(layouts_before(body,start) if layoutmap is None else layoutmap).get(name)
    for s in body[start:]:
        touched=prior.load_names(s)&aliases
        if isinstance(s,ast.Delete):
            aliases-={x.id for x in s.targets if isinstance(x,ast.Name)}
            if not aliases:return True
            continue
        if not touched:continue
        if isinstance(s,ast.Assign) and isinstance(s.value,ast.Name) and s.value.id in aliases:
            if len(s.targets)!=1 or not isinstance(s.targets[0],ast.Name):return False
            aliases.add(s.targets[0].id);continue
        if isinstance(s,ast.Assign) and isinstance(s.value,ast.Call) and old.call_name(s.value)=='reinterpret_tensor':
            v=s.value
            if len(s.targets)!=1 or not isinstance(s.targets[0],ast.Name) or not isinstance(v.args[0],ast.Name) or v.args[0].id not in aliases:return False
            if span is None or not isinstance(v.args[3],ast.Constant) or v.args[3].value!=0 or dense_span(v.args[1],v.args[2])!=span:return False
            aliases.add(s.targets[0].id);continue
        if isinstance(s,ast.Expr) and isinstance(s.value,ast.Call):
            call=s.value;callee=old.call_name(call)
            if callee=='extern_kernels.bmm':
                out=[k.value for k in call.keywords if k.arg=='out']
                return (len(out)==1 and isinstance(out[0],ast.Name) and out[0].id in aliases
                        and not any(prior.load_names(a)&aliases for a in call.args))
            if callee not in kernels:return False
            writes=set(kernels[callee])
            positions={i for i,a in enumerate(call.args) if prior.load_names(a)&aliases}
            # The known pointwise camera writers read their earlier arguments
            # and write the final tensor pointer. No output pointer is loaded.
            if positions and positions<=writes and callee in GEOMETRY_OUTPUT_ONLY:
                return True
        return False
    return not aliases


GEOMETRY_OUTPUT_ONLY=set()

def geometry_plan(body,kernels):
    specs=[]
    layoutmap=layouts_before(body,len(body))
    counters={'query':0,'history':0}
    for i,s in enumerate(body):
        if not isinstance(s,ast.Expr) or old.call_name(s.value)!='extern_kernels.bmm':continue
        a=s.value.args[0]
        if not isinstance(a,ast.Call) or old.call_name(a)!='reinterpret_tensor':continue
        shape=a.args[1]
        if not isinstance(shape,ast.Tuple) or len(shape.elts)!=3 or [ast.unparse(x) for x in shape.elts[1:]]!=['4','4']:continue
        extent=shape.elts[0]
        if isinstance(extent,ast.Constant) and extent.value==5040:kind='query'
        elif (isinstance(extent,ast.BinOp) and isinstance(extent.op,ast.Add)
              and isinstance(extent.left,ast.Constant) and extent.left.value==30766
              and isinstance(extent.right,ast.Name)):kind='history'
        else:continue
        marker=('__to_copy_clamp_min_clone_copy_div_expand_gt_linalg_vector_norm_log1p_mul_select_slice_unsqueeze_view_where_zeros_like_'
                if kind=='query' else '_fill_lift_fresh_new_zeros_select_zeros_like_')
        candidates=[j for j in range(i) if isinstance(body[j],ast.Expr) and marker in old.call_name(body[j].value)]
        if not candidates:raise ValueError('camera geometry start missing')
        lo=candidates[-1];hi=i+1
        selected=[x for x in body[lo:hi] if isinstance(x,ast.Expr) and isinstance(x.value,ast.Call)]
        if len(selected)!=(6 if kind=='query' else 14):
            raise ValueError('camera geometry effect count changed: '+str((kind,len(selected))))
        if any(not (old.call_name(x.value)=='extern_kernels.bmm' or old.call_name(x.value) in kernels) for x in selected):
            raise ValueError('unknown geometry effect')
        out=next(k.value for k in s.value.keywords if k.arg=='out')
        if not isinstance(out,ast.Name):raise ValueError('geometry output must be a local buffer')
        specs.append(dict(kind=kind,layer=counters[kind],lo=lo,hi=hi,selected=selected,out=out.id))
        counters[kind]+=1
    if counters!={'query':50,'history':50}:raise ValueError('two camera geometry regions per layer required: '+str(counters))
    # Confirm that skipping these writes leaves precisely the matrix output
    # live; all other dirty storage dies inside the region. Allocations and
    # alias operations themselves remain in the original method.
    by_start={s['lo']:s for s in specs};by_end={s['hi']:s for s in specs}
    if len(by_start)!=100 or len(by_end)!=100:raise ValueError('overlapping geometry regions')
    roots={};serial=0;active=None
    last={name:i for i,s in enumerate(body) for name in prior.load_names(s)}
    for i,s in enumerate(body):
        if i in by_start:
            if active is not None:raise ValueError('nested geometry regions')
            active=by_start[i];active['dirty']=set()
        if isinstance(s,ast.Assign) and len(s.targets)==1 and isinstance(s.targets[0],ast.Name):
            name=s.targets[0].id;value=s.value;alias=None
            if isinstance(value,ast.Name):alias=value.id
            elif isinstance(value,ast.Call) and old.call_name(value)=='reinterpret_tensor':alias=value.args[0].id
            if name.startswith('buf'):
                if alias in roots:roots[name]=roots[alias]
                else:serial+=1;roots[name]=serial
        if active is not None and s in active['selected']:
            call=s.value;name=old.call_name(call)
            outs=([k.value for k in call.keywords if k.arg=='out'] if name=='extern_kernels.bmm'
                  else [call.args[j] for j in kernels[name]])
            for out in outs:
                if not isinstance(out,ast.Name) or out.id not in roots:raise ValueError('nonlocal geometry write')
                active['dirty'].add(roots[out.id])
        if isinstance(s,ast.Delete):
            for name in s.targets:
                if isinstance(name,ast.Name):roots.pop(name.id,None)
        if i+1 in by_end:
            spec=by_end[i+1]
            live=sorted(n for n,r in roots.items() if r in spec['dirty'] and last.get(n,-1)>=spec['hi'])
            extra=[n for n in live if n!=spec['out']]
            if spec['out'] not in live or any(not scratch_overwritten(body,spec['hi'],n,kernels,layoutmap) for n in extra):
                raise ValueError('unexpected camera live outputs: '+str((spec['kind'],spec['layer'],live)))
            spec['scratch_recycled']=extra
            active=None
    return specs


class PrefixBank(base.PrefixBank):
    def __init__(self):
        super().__init__();self.geometry_enabled=False;self.geometry_values={};self.geometry_reports=[];self.geometry_shadow={}
    def geometry_compute(self,layer):
        if not self.geometry_enabled or layer==0:return True
        import torch
        # Warmup executes the originals and verifies equality. Capture/replay
        # skips their redundant execution. This check is not inside timing.
        return not torch.cuda.is_current_stream_capturing()
    def geometry(self,key,layer,out):
        if not self.geometry_enabled:return
        import torch
        if layer==0:
            if key not in self.geometry_values:
                if torch.cuda.is_current_stream_capturing():raise RuntimeError('allocate geometry cache before capture')
                self.geometry_values[key]=torch.empty_strided(out.shape,out.stride(),device=out.device,dtype=out.dtype)
            saved=self.geometry_values[key]
            if (saved.shape,saved.stride(),saved.dtype,saved.device)!=(out.shape,out.stride(),out.dtype,out.device):
                raise RuntimeError('geometry first-layer shape changed')
            saved.copy_(out);return
        if key not in self.geometry_values:raise RuntimeError('geometry before first layer')
        saved=self.geometry_values[key]
        if (saved.shape,saved.stride(),saved.dtype,saved.device)!=(out.shape,out.stride(),out.dtype,out.device):
            raise RuntimeError('geometry later-layer shape changed')
        if not torch.cuda.is_current_stream_capturing():
            if not torch.equal(saved,out):raise RuntimeError('layer camera matrix differs: '+str((key,layer)))
            self.geometry_shadow.setdefault(key,set()).add(layer)
        out.copy_(saved)


def transform(method,module,bank,phase,directory,operators):
    path=Path(method.__func__.__code__.co_filename)
    tree,fn,body,selected,end,live,flash,report=old.plan(path.read_text())
    source=Path(module.__file__).read_text();kernels=prior.kernel_writes(source)
    GEOMETRY_OUTPUT_ONLY.clear()
    for node in ast.parse(source).body:
        if not isinstance(node,ast.Assign) or not isinstance(node.value,ast.Call) or old.call_name(node.value)!='async_compile.triton':continue
        name=node.targets[0].id+'.run'
        if name not in kernels:continue
        text=node.value.args[1].value;func=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef))
        args=[n.arg for n in func.args.args]
        read=set()
        for n in ast.walk(func):
            if isinstance(n,ast.Call) and old.call_name(n)=='tl.load':read|=prior.load_names(n.args[0])&set(args)
        # Admit only the existing pointwise geometry producers; no feature
        # projection, collective, in-place write, or unknown writer.
        if ('fused_' in name and any(t in name for t in
                ('clamp_min','zeros_like','copy_fill_lift_fresh','fill_lift_fresh_select',
                 '_to_copy_clone_expand_slice','copy_div_fill_lift_fresh',
                 '_to_copy_cat_clone_expand_slice','_to_copy_cat_clone_copy',
                 '_to_copy_bmm_cat_clone_expand','_to_copy_cat_clone_expand_linalg_vector'))):
            if not any(args[j] in read for j in kernels[name]):GEOMETRY_OUTPUT_ONLY.add(name)
    geom=geometry_plan(body,kernels)
    boundary=prior.regions(body,flash,kernels) if phase=='denoise' else []
    text_ids={id(s) for s in selected}
    boundary_ids={id(s) for spec in boundary for s in spec['selected']}
    geom_ids={id(s):spec for spec in geom for s in spec['selected']}
    if boundary_ids&set(geom_ids):raise ValueError('geometry overlaps cached prefix computations')
    boundary_end={s['hi']:s for s in boundary};geom_end={s['hi']:s for s in geom}
    for ordinal,call in enumerate(flash[2:] if phase=='denoise' else []):
        original=call.func
        call.func=ast.Attribute(ast.Name('_h3_prefix_bank',ast.Load()),'flash',ast.Load())
        call.args=[ast.Constant('prefix-'+str(ordinal)),original]+call.args
    def located(code,statement):
        nodes=ast.parse(code).body
        for node in nodes:
            for x in ast.walk(node):
                if hasattr(x,'lineno'):x.lineno=statement.lineno;x.end_lineno=statement.lineno
        return nodes
    new=[]
    for i,s in enumerate(body):
        if i==end:
            new+=located(f"if _h3_prefix_bank.mode == 'reuse':\n    {', '.join(live)}, = _h3_prefix_bank.fetch('text')\nelif _h3_prefix_bank.mode == 'fill':\n    _h3_prefix_bank.store('text', ({', '.join(live)},))",s)
        if i in boundary_end:
            spec=boundary_end[i]
            new+=located(f"_h3_prefix_bank.boundary('boundary-{spec['layer']}', ({', '.join(spec['live'])},))",s)
        if i in geom_end:
            spec=geom_end[i]
            new+=located(f"_h3_prefix_bank.geometry('{phase}-{spec['kind']}', {spec['layer']}, {spec['out']})",s)
        if id(s) in text_ids:expr="_h3_prefix_bank.mode != 'reuse'"
        elif id(s) in boundary_ids:expr="not (_h3_prefix_bank.boundary_enabled and _h3_prefix_bank.mode == 'reuse')"
        elif id(s) in geom_ids:expr=f"_h3_prefix_bank.geometry_compute({geom_ids[id(s)]['layer']})"
        else:new.append(s);continue
        node=ast.If(ast.parse(expr,mode='eval').body,[s],[]);ast.copy_location(node,s);new.append(node)
    body[:]=new;ast.fix_missing_locations(tree)
    target=Path(directory)/f'{phase}-prefix-call.py';target.parent.mkdir(parents=True,exist_ok=True)
    unit=ast.Module(body=[fn],type_ignores=[])
    with target.open('x') as f:f.write(ast.unparse(unit)+'\n')
    namespace=dict(vars(module),_h3_prefix_bank=bank);defined={}
    exec(compile(unit,str(path),'exec'),namespace,defined)
    changed=MethodType(defined['call'],method.__self__)
    if hasattr(method,'_boxed_call'):changed.__func__._boxed_call=method._boxed_call
    bank.boundary_reports=[dict(layer=s['layer'],skipped_compute=len(s['selected']),live=s['live']) for s in boundary] or bank.boundary_reports
    rows=[dict(phase=phase,kind=s['kind'],layer=s['layer'],effects=len(s['selected']),out=s['out'],scratch_recycled=s['scratch_recycled']) for s in geom]
    bank.geometry_reports+=rows
    report.update(phase=phase,artifact=str(target),line_numbers_preserved=True,geometry=rows,
        kernel_declaration_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        scope='v6b plus original camera-matrix construction shared across layers of each individual forward; no changed camera conditions')
    bank.bindings.append(report);return changed
