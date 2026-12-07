"""Memory-only lowering adapter: edit an in-memory Runner, never an Inductor cache file."""
import ast
import copy
import hashlib
from pathlib import Path

FA='torch.ops.snow_memory_port.long_attention.default'
SHORT='torch.ops.flash_attn._flash_attn_forward.default'
COMM='torch.ops._c10d_functional.all_to_all_single.default'
WAIT='torch.ops._c10d_functional.wait_tensor.default'
PACKS={'6aad9566cd79d65b0d3ebc638eb5c228ad6130f7ddb3dfc19f6b943a81d4a12f':True,
       '4315f296aea8014a6e96f55517539edcddb4a06b9edc11e4b3bb9b0bb9d5f188':False}

def op(s):
    c=getattr(s,'value',None)
    return ast.unparse(c.func) if isinstance(c,ast.Call) else ''

def variables(n):
    return {x.id for x in ast.walk(n) if isinstance(x,ast.Name) and x.id.startswith(('arg','buf'))}

def scope(r):
    scopes=[w.body for w in ast.walk(r) if isinstance(w,ast.With) and sum(op(s)==COMM for s in w.body)==200]
    if len(scopes)!=1:raise ValueError('full 50-block SP8 collective scope required')
    return scopes[0]

def schedule(r):
    """Sink only a pure wait; never cross a collective, a write/read of either allocation,
    a release of their storage, stream change, or unknown operation. Snapshot allocation
    identity in statement order to distinguish Inductor buffer reuse from new storage."""
    body=scope(r); roots={}; effects={}; touches={}
    for i,s in enumerate(body):
        names=variables(s)
        touches[id(s)]={roots.get(n,n) for n in names}
        callee=op(s)
        if isinstance(s,ast.Assign) and len(s.targets)==1 and isinstance(s.targets[0],ast.Name):
            target=s.targets[0].id
            if target.startswith(('buf','arg')):
                val=s.value
                if isinstance(val,ast.Name): rt=roots.get(val.id,val.id)
                elif callee=='reinterpret_tensor' and isinstance(val.args[0],ast.Name):
                    rt=roots.get(val.args[0].id,val.args[0].id)
                elif callee in ('empty_strided_cuda',COMM):rt=(target,i)
                else: rt=('opaque',target,i)
                # Include both old/new identities in the set; conservative for rebinds.
                roots[target]=rt; touches[id(s)].add(rt)
            if callee==COMM:
                if not isinstance(s.value.args[0],ast.Name):raise ValueError('unknown collective input')
                arg=s.value.args[0].id
                effects[target]=(roots.get(arg,arg),roots[target],i)
    orig=[ast.dump(s) for s in body if op(s) in (COMM,WAIT)]
    launches=[s for s in body if op(s)==COMM]; counts=[0]*4; already=[0]*4
    for num,launch in enumerate(launches):
        recv=launch.targets[0].id;i=body.index(launch)
        found=next((j for j in range(i+1,min(i+125,len(body))) if op(body[j])==WAIT
                    and isinstance(body[j],ast.Expr) and ast.unparse(body[j].value.args[0])==recv),None)
        if found is None:continue
        if any(op(z).startswith('extern_kernels.') or op(z).endswith('.run') for z in body[i+1:found]):already[num%4]+=1
        protected=set(effects[recv][:2]);end=found+1;work=False
        while end<len(body):
            s=body[end]; fn=op(s)
            if protected & touches[id(s)]:break
            if fn.startswith('extern_kernels.') and fn not in ('extern_kernels.mm','extern_kernels.bmm','extern_kernels.addmm'):break
            gpu=fn.endswith('.run') or fn in ('extern_kernels.mm','extern_kernels.bmm','extern_kernels.addmm')
            if not (gpu or fn in ('empty_strided_cuda','get_raw_stream','reinterpret_tensor','assert_size_stride','assert_alignment')
                    or (not fn and isinstance(s,(ast.Assign,ast.Delete)) and not any(isinstance(z,ast.Call) for z in ast.walk(s)))):break
            work |= gpu
            end+=1
        if work:
            body.insert(end-1,body.pop(found));counts[num%4]+=1
    if orig!=[ast.dump(s) for s in body if op(s) in (COMM,WAIT)]:raise ValueError('collective/wait order changed')
    return dict(moved_qkvo=counts,already_overlapped_qkvo=already)

def bindcall(s,method,lead):
    c=s.value;c.func=ast.Attribute(ast.Name('_port',ast.Load()),method,ast.Load())
    c.args=[ast.Constant(v) for v in lead]+c.args

def transformed(unit,runner):
    r=copy.deepcopy(runner)
    timing=schedule(r)
    b=scope(r); nf=sum(op(s)==FA for s in b)
    full=nf==100
    mods=[s for s in b if op(s)=='extern_kernels.addmm' and '(2688, 96768)' in ast.unparse(s.value.args[2])]
    if len(mods)!=50:raise ValueError(('AdaLN count',len(mods)))
    for i,s in enumerate(mods):bindcall(s,'ada',(i,))
    if full:
        short=[s for s in b if op(s)==SHORT]
        if len(short)!=102:raise ValueError(('short count',len(short)))
        needed={s.targets[0].id:[] for s in short[2::2]}
        for st in b:
            for v in variables(st)&needed.keys():needed[v].append(st)
        for i,s in enumerate(short[2::2]):
            name=s.targets[0].id
            # Output 0 only; no LSE or RNG state used by this inference branch.
            nload=[z for z in needed[name] if z is not s]
            # Do not scan the complete 50-layer tree for every subsequent call.
            if not nload:raise ValueError('shared output missing')
            for st in nload:
                if isinstance(st,ast.Delete):continue
                if not (isinstance(st,ast.Assign) and isinstance(st.value,ast.Subscript) and
                        ast.unparse(st.value)==name+'[0]'):raise ValueError('unexpected shared-output escape')
            bindcall(s,'shared_attention',(i,))
        weights={'(5376, 7168)':'qkv','(7168, 5376)':'o','(5376, 28672)':'up','(14336, 5376)':'down'}
        selected=[]
        for s in b:
            if op(s)!='extern_kernels.mm':continue
            arg=s.value.args[1]
            if not isinstance(arg,ast.Call) or len(arg.args)<2:continue
            kind=weights.get(ast.unparse(arg.args[1]))
            if kind:selected.append((s,kind))
        expected=['qkv','qkv','qkv','o','up','down']*50
        # Exclude refiner projections by matching the six main-block sites per layer
        # between the first and last modulation regions, using actual per-weight checks too.
        first_comm=next(s for s in b if op(s)==COMM)
        q0=max(s.lineno for s,k in selected if k=='qkv' and s.lineno<first_comm.lineno)
        selected=[p for p in selected if p[0].lineno>=q0]
        if [k for _,k in selected]!=expected:raise ValueError(('main projections',len(selected),[k for _,k in selected[:12]]))
        for i,(s,k) in enumerate(selected):bindcall(s,'project',(i//6,('q','k','v','o','up','down')[i%6]))
    defs={}
    if not full:
        for n in unit.body:
            if not isinstance(n,ast.Assign) or not isinstance(n.targets[0],ast.Name):continue
            for val in ast.walk(n):
                if not isinstance(val,ast.Constant) or not isinstance(val.value,str) or 'def triton_' not in val.value:continue
                fs=[f for f in ast.parse(val.value).body if isinstance(f,ast.FunctionDef)]
                if len(fs)!=1:continue
                h=hashlib.sha256(ast.dump(ast.Module(fs[0].body,[])).encode()).hexdigest()
                if h in PACKS:defs[n.targets[0].id+'.run']=PACKS[h]
    pairs=0
    if defs:
        for call in [s for s in b if op(s)==FA]:
            end=b.index(call)
            group=[(j,b[j]) for j in range(max(0,end-32),end) if op(b[j]) in defs][-2:]
            if len(group)!=2:raise ValueError('two pack sites required')
            (a,sa),(d,sd)=group
            if not all(isinstance(st,(ast.Assign,ast.Delete)) and op(st) in ('','get_raw_stream','reinterpret_tensor','empty_strided_cuda')
                       and not any(isinstance(x,ast.Call) and ast.unparse(x.func) not in ('get_raw_stream','reinterpret_tensor','empty_strided_cuda') for x in ast.walk(st))
                       for st in b[a+1:d]):raise ValueError('unexpected work between pack sites')
            if [ast.unparse(z.value.args[3]) for z in (sa,sd)]!=[ast.unparse(z) for z in call.value.args[1:]]:raise ValueError('K/V destinations')
            if not all(len(s.value.args)==8 for s in (sa,sd)):raise ValueError('pack signature')
            def values(s):
                return ast.Tuple([s.value.func,ast.Constant(defs[op(s)]),ast.Tuple(s.value.args,ast.Load()),s.value.keywords[0].value],ast.Load())
            b[a]=ast.Assign([ast.Name('_port_saved_k',ast.Store())],values(sa))
            b[d]=ast.Expr(ast.Call(ast.Attribute(ast.Name('_port',ast.Load()),'packs',ast.Load()),[ast.Name('_port_saved_k',ast.Load()),values(sd)],[]))
            b.insert(d+1,ast.Delete([ast.Name('_port_saved_k',ast.Del())]))
            pairs+=1
        if pairs!=50:raise ValueError('pack layer coverage')
    return ast.fix_missing_locations(ast.Module([r],[])),dict(full=full,adaln=len(mods),shared=50 if full else 0,pack_pairs=pairs,**timing)

def plan(path):
    unit=ast.parse(Path(path).read_text());cl,=[x for x in unit.body if isinstance(x,ast.ClassDef) and x.name=='Runner']
    r,=[x for x in cl.body if isinstance(x,ast.FunctionDef) and x.name=='call']
    return unit,r
