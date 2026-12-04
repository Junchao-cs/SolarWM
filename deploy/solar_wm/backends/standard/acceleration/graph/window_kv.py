"""Keep positioned history for ONE chunk. Always recompute current + condition rows.

K/V use owned token-major storage. Only their history span is read across
the five forwards; a D0 graph repacks it on every chunk, including prefix hits.
"""
import ast
import torch
import triton
import triton.language as tl
from ..operators import layout_variant as layout

@triton.jit(do_not_specialize=['P','C','N'])
def active_v(dst,cur,geo,P,C,N,M:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    tok=i//896
    h=i//128%7
    lane=i%128
    row=tl.where(tok<P,tok,N-M+tok-P)
    ok=tok<C
    a=tl.load(cur+(h*C+tok)*128+lane,ok & (lane<96),other=0)
    b=tl.load(geo+(row*7+h)*32+(lane%32),ok & (lane>=96),other=0)
    tl.store(dst+row*896+h*128+lane,tl.where(lane<96,a,b),ok)

class Window:
    def __init__(self,bank):
        self.bank=bank
        self.pairs={}
    def target(self,layer,which,out):
        t=self.pairs.get((layer,which))
        if t is None:
            assert not torch.cuda.is_current_stream_capturing() and not self.bank.window_hit
            t=torch.empty_strided(out.size(),out.stride(),device=out.device,dtype=out.dtype)
            self.pairs[layer,which]=t
        assert t.shape==out.shape and t.stride()==out.stride() and t.transpose(1,2).is_contiguous()
        return t
    def key(self,layer,rot,geo,out,n,**kw):
        dst=self.target(layer,'k',out)
        if not self.bank.window_hit:return layout.key(rot,geo,dst,n,**kw)
        N=dst.shape[2];P=N-25200-5040
        assert rot.is_contiguous() and geo.is_contiguous() and P>0
        for lo,hi in ((0,P),(N-5040,N)):
            layout.key(rot.view(N,7,96)[lo:hi],geo.view(N,7,32)[lo:hi],
                       dst.transpose(1,2)[:,lo:hi],(hi-lo)*896)
    def value(self,layer,out,cur,hist,geo,p,s,offset,n,**kw):
        dst=self.target(layer,'v',out)
        if not self.bank.window_hit:return layout.value(dst,cur,hist,geo,p,s,offset,n,**kw)
        N=dst.shape[2];C=p+5040
        assert p==s+526 and N==p+25200+5040 and n==N*896
        active_v[(triton.cdiv(C*896,2048),)](dst,cur,geo,p,C,N,5040,2048,num_warps=4)
    def bmm(self,mm,a,b,*,out):
        if not self.bank.window_hit:return mm(a,b,out=out)
        N=a.shape[0];P=N-25200-5040
        assert a.shape==(N,56,4) and b.shape==(N,4,4) and out.shape==a.shape and P>0
        for lo,hi in ((0,P),(N-5040,N)):
            mm(a[lo:hi],b[lo:hi],out=out[lo:hi])
        return out
    def attend(self,layer,fn,q,k,v,*rest):
        # Admission uses the normal source matcher and live capture/replay
        # against the original full Graph, not pointer equality alone.
        return fn(q,self.pairs[layer,'k'],self.pairs[layer,'v'],*rest)

def rewrite(unit):
    calls=sorted((c for c in ast.walk(unit) if isinstance(c,ast.Call)),key=lambda c:c.lineno)
    name=lambda c:ast.unparse(c.func)
    ks=[c for c in calls if name(c)=='_layout_key'];vs=[c for c in calls if name(c)=='_layout_value']
    at=[c for c in calls if name(c)=='torch.ops.aten._scaled_dot_product_cudnn_attention.default']
    assert len(ks)==len(vs)==len(at)==50
    bm=[c for c in calls if name(c)=='extern_kernels.bmm' and c.args and isinstance(c.args[0],ast.Call)
        and isinstance(c.args[0].args[1],ast.Tuple) and [ast.unparse(n) for n in c.args[0].args[1].elts[-2:]]==['56','4']
        and '30766' in ast.unparse(c.args[0].args[1].elts[0])]
    assert len(bm)==100,len(bm)
    def use(c,fn,args):
        c.func=ast.Attribute(ast.Name('_positioned_window',ast.Load()),fn,ast.Load());c.args=args
    for layer,(k,v,a) in enumerate(zip(ks,vs,at)):
        assert k.lineno<v.lineno<a.lineno and ast.unparse(k.args[2])==ast.unparse(a.args[1]) and ast.unparse(v.args[0])==ast.unparse(a.args[2])
        for c,fn in ((k,'key'),(v,'value')):use(c,fn,[ast.Constant(layer),*c.args])
        use(a,'attend',[ast.Constant(layer),a.func,*a.args])
    for c in bm:use(c,'bmm',[c.func,*c.args])
    ast.fix_missing_locations(unit)
