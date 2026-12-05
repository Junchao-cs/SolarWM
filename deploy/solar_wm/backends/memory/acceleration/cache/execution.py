"""Single-worker cache owner. Only closed text/anchor rows survive between chunks."""
from collections import Counter
from contextlib import contextmanager
import types
from pathlib import Path
import torch
from torch._inductor.select_algorithm import extern_kernels
from ..compile import wrapper
from .pack import paired

KINDS=('q','k','v','o','up','down')
PATHS=('attn.to_q','attn.to_k','attn.to_v','attn.to_out.0','ff.net.0.proj','ff.net.2')
PHASES=('full-fill','derived-fill','reuse','reuse','refresh')

def stamp(t):return (id(t),t.data_ptr(),tuple(t.shape),tuple(t.stride()),t._version)

class Owner:
    def __init__(self,engine,private_cache):
        self.e=engine;self.root=private_cache.resolve();self.bindings={};self.saved={}
        self.started=False;self.phase=None;self.events=[];self.pair_proofs=set()
        self.weights={};self.modulations={}
        for i,block in enumerate(engine.base.transformer_blocks):
            for kind,path in zip(KINDS,PATHS):self.weights[i,kind]=block.get_submodule(path).weight
            self.modulations[i]=block.adaln_proj.linear
        if len(self.weights)!=300 or engine.base.uses_anyflow:raise ValueError('trained SP8 single-time Memory only')
        self.original_hook=None

    def begin(self,domain):
        if self.phase is not None:raise RuntimeError('active step')
        self.started=True
        if not hasattr(domain,"prefix_storage"):
            domain.prefix_storage=({}, {})
        self.fixed,self.lives=domain.prefix_storage
        self.filled=set()
        self.tables={};self.selected={}
        self.d0time=None;self.session=None;self.proved=False;self.counts=Counter()
        self.param_stamps=[(p,p._version) for p in self.e.base.parameters()]
        self.flag=None;self.anchor=None

    def check_inputs(self,kw):
        e=self.e;inp=e.inputs;c=kw['sgf_attention'];l=c.layout
        # All references below are held by this session; first-row camera values, not the
        # version of the entire mutable trajectory, are what condition the shared branch.
        tensors=(inp.prompt, inp.anchor_rows, inp.text_tags, l.position_ids, l.token_tags)
        sig=tuple(stamp(t) for t in tensors)
        if self.session is None:
            self.session=(e.session_count,id(l),sig)
            self.anchor=(c.viewmats[:,:1].clone(),c.intrinsics[:,:1].clone())
        if self.session!=(e.session_count,id(l),sig) or not torch.equal(c.viewmats[:,:1],self.anchor[0]) or not torch.equal(c.intrinsics[:,:1],self.anchor[1]):
            raise RuntimeError('prompt, anchor, geometry or layout changed within fixed-cache owner')
        if any(p._version!=v for p,v in self.param_stamps):raise RuntimeError('weights changed')
        from solar.backends.minimax_h3 import distributed as d
        lo,hi=d.contiguous_packed_bounds(l.sequence_length,sp_size=8,sp_rank=e.rank)
        self.rows=hi-lo;self.shared=int(l.text_indices.numel())+l.rows_per_video_frame
        self.skip=max(0,min(hi,self.shared)-lo)
        if len(c.bank_indices)!=5 or c.chunk_index<6:raise ValueError('mature Memory required')

    @contextmanager
    def step(self,phase,kw):
        if self.phase is not None:raise RuntimeError('nested step')
        self.phase=phase
        try:
            t=kw['timestep']
            if t.ndim!=1 or t.dtype!=torch.float32 or not 0<len(t)<=8 or kw.get('r_timestep') is not None:
                raise ValueError('unexpected native time')
            key=(phase,t.detach().cpu().contiguous().numpy().tobytes());self.tk=key;self.n=len(t)
            if phase=='full-fill':
                self.check_inputs(kw)
                if self.d0time is None:self.d0time=key
                if key!=self.d0time:raise ValueError('D0 time changed; invalidate prefix')
            self.record=key not in self.tables
            if self.record:
                if self.e.index!=6 or len(self.tables)>=5:raise ValueError('unseen timestep after warmup')
                self.tables[key]=t.new_empty((50,len(t),96768),dtype=torch.bfloat16)
                self.seen=set()
            else:
                if self.selected.get(phase)!=key:
                    self.lives[phase][:,:len(t)].copy_(self.tables[key])
                    self.selected[phase]=key
            yield
            if self.record:
                if self.seen!=set(range(50)):raise ValueError(('incomplete AdaLN table',phase,len(self.seen)))
                if phase not in self.lives:self.lives[phase]=t.new_empty((50,8,96768),dtype=torch.bfloat16)
                self.counts['actual_time_tables']+=1
        finally:self.phase=None

    def ada(self,i,bias,x,w,**kw):
        out=kw['out'];mod=self.modulations[i]
        if w.data_ptr()!=mod.weight.data_ptr() or bias.data_ptr()!=mod.bias.data_ptr() or (
            x.shape!=(self.n,2688) or out.shape!=(self.n,96768) or kw['alpha']!=1 or kw['beta']!=1):
            raise ValueError('timestep projection owner')
        if self.record:
            result=extern_kernels.addmm(bias,x,w,**kw)
            self.tables[self.tk][i].copy_(out);self.seen.add(i);return result
        out.copy_(self.lives[self.phase][i,:self.n]);return out

    def stored(self,key,value):
        if self.flag=='fill':
            if key in self.filled:raise ValueError(('duplicate fixed producer',key))
            self.filled.add(key)
            if key in self.fixed:
                fixed=self.fixed[key]
                if (fixed.shape,fixed.dtype,fixed.device)!=(value.shape,value.dtype,value.device):
                    raise ValueError("fixed-prefix storage changed within one Graph shape")
                fixed.copy_(value)
            else:self.fixed[key]=value.detach().clone()
        elif self.flag=='audit':
            if key not in self.filled or not torch.equal(self.fixed[key],value):raise ValueError(('fixed rows changed across retrieval',key))
            self.counts['cross_chunk_exact']+=1

    def project(self,i,kind,x,w,*,out):
        if not self.skip:return extern_kernels.mm(x,w,out=out)
        n=self.skip;key=(i,kind)
        if self.phase!='full-fill' or x.shape[0]!=self.rows or out.shape[0]!=self.rows or self.weights[key].data_ptr()!=w.data_ptr():
            raise ValueError(('D0 packed shard/weight owner',key))
        if self.flag in ('fill','audit'):
            result=extern_kernels.mm(x,w,out=out)
            if kind!='up':self.stored(key,out[:n])
            return result
        if self.flag!='hit':raise ValueError('unknown fixed-cache state')
        if n<self.rows:extern_kernels.mm(x[n:],w,out=out[n:])
        if kind=='up':
            # Only consumed by the row-local activation then FFN down: its fixed
            # rows are replaced by the validated final FFN outputs. Never read stale storage.
            out[:n].zero_()
        else:out[:n].copy_(self.fixed[key])
        return out

    def shared_attention(self,i,*args):
        orig=torch.ops.flash_attn._flash_attn_forward.default
        q,k,v=args[:3]
        if self.phase!='full-fill' or not q.shape==k.shape==v.shape==(1,self.shared,7,128):
            raise ValueError('not the closed text+anchor branch')
        if self.flag in ('fill','audit'):
            result=orig(*args);self.stored((i,'short'),result[0])
            if i in (0,24,49):
                for j,x in enumerate((q,k,v)):self.stored((i,'short-input',j),x)
            return result
        if self.flag!='hit':raise ValueError('unknown attention cache state')
        return (self.fixed[i,'short'].clone(),)

    def packs(self,k,v):
        kfn,kh,ka,ks=k;vfn,vh,va,vs=v
        def old():kfn(*ka,stream=ks);vfn(*va,stream=vs)
        if ks!=vs:raise ValueError('pack stream mismatch')
        if self.phase not in ('reuse','refresh'):raise ValueError('fixed K/V not available')
        # Generated buffers can be views: compare the physical byte intervals touched by
        # these two source-validated kernels rather than assuming distinct variable names.
        def spans(a):
            return [(x.data_ptr(),x.data_ptr()+n*x.element_size()) for x,n in
                    zip(a[:4],(a[5]*896,5040*896,5040*224,a[7]))]
        ak,av=spans(ka),spans(va)
        def overlap(a,b):return a[0]<b[1] and b[0]<a[1]
        if any(overlap(out,src) for out in (ak[3],av[3]) for src in ak[:3]+av[:3]) or overlap(ak[3],av[3]):
            self.counts['aliased_pack_fallback']+=1;return old()
        key=(kh,vh,ka[4:8],va[4:8],tuple(t.dtype for t in ka[:4]+va[:4]))
        proof=key not in self.pair_proofs
        if proof:
            if torch.cuda.is_current_stream_capturing():raise RuntimeError('new pack inside capture')
            old();a=ka[3].clone();b=va[3].clone()
        paired(ka,va,khead=kh,vhead=vh)
        if proof:
            if not torch.equal(ka[3],a) or not torch.equal(va[3],b):raise ValueError('real packed bytes differ')
            self.pair_proofs.add(key)
        self.counts['paired_calls_during_setup']+=1

    def bind(self,m):
        path=Path(getattr(m,'__file__','')).resolve()
        if id(m) in self.bindings or not path.is_relative_to(self.root) or not hasattr(m,'Runner') or path.stat().st_size<500000:return
        if 'torch.ops.snow_memory_port.long_attention.default(' not in path.read_text():return
        unit,r=wrapper.plan(path)
        tree,stats=wrapper.transformed(unit,r);ns=dict(vars(m),_port=self)
        exec(compile(tree,str(path)+'#memory', 'exec'),ns)
        scheduled=types.MethodType(ns['call'],m.runner)
        old=m.call
        def call(args):
            if not self.started:return old(args)
            check=stats['full']
            if check:
                self.flag='fill' if self.e.index==6 else ('hit' if self.proved else 'audit')
                if self.flag=='audit' and torch.cuda.is_current_stream_capturing():raise RuntimeError('unvalidated cache at capture')
            result=scheduled(args)
            if check and self.flag=='audit':self.proved=True
            return result
        self.saved[id(m)]=(m,old);m.call=call;m.runner.call=call
        self.bindings[id(m)]=stats

    def install(self):
        from torch._inductor.codecache import PyCodeCache
        owner=self
        orig=PyCodeCache.__dict__['load_by_key_path'];self.original_hook=orig
        @classmethod
        def hooked(cls,*a,**kw):
            m=orig.__func__(cls,*a,**kw);owner.bind(m);return m
        PyCodeCache.load_by_key_path=hooked

    def close(self):
        from torch._inductor.codecache import PyCodeCache
        if self.original_hook:PyCodeCache.load_by_key_path=self.original_hook
        for m,old in self.saved.values():m.call=old;m.runner.call=old
