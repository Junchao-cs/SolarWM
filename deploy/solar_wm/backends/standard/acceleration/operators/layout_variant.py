"""Elide K materialization before its 32-channel geometry transform. Pack V by sequence segment."""
import ast
import triton
import triton.language as tl
from . import merged_ffn

@triton.jit(do_not_specialize=['N'])
def pack_compact_key(ROT,GEO,DST,N,BLOCK:tl.constexpr):
    x=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    row=x//128
    lane=x%128
    a=tl.load(ROT+row*96+lane,(x<N)&(lane<96),other=0)
    b=tl.load(GEO+row*32+(lane%32),(x<N)&(lane>=96),other=0)
    tl.store(DST+x,tl.where(lane<96,a,b),x<N)

@triton.jit(do_not_specialize=['P','C'])
def pack_segment_value(DST,CUR,HIST,GEO,P,H:tl.constexpr,C,BLOCK:tl.constexpr):
    pid=tl.program_id(0)
    pre=tl.cdiv(P*896,BLOCK)
    mid=tl.cdiv(H*896,BLOCK)
    t=tl.arange(0,BLOCK)
    if pid<pre:
        x=pid*BLOCK+t
        tok=x//896
        head=(x//128)%7
        lane=x%128
        main=tl.load(CUR+(head*C+tok)*128+lane,(tok<P)&(lane<96),other=0)
        suffix=tl.load(GEO+(x//128)*32+(lane%32),(tok<P)&(lane>=96),other=0)
        tl.store(DST+x,tl.where(lane<96,main,suffix),tok<P)
    elif pid<pre+mid:
        x=(pid-pre)*BLOCK+t
        lane=x%128
        main=tl.load(HIST+x,(x<H*896)&(lane<96),other=0)
        suffix=tl.load(GEO+P*224+(x//128)*32+(lane%32),(x<H*896)&(lane>=96),other=0)
        tl.store(DST+P*896+x,tl.where(lane<96,main,suffix),x<H*896)
    else:
        x=(pid-pre-mid)*BLOCK+t
        tok=x//896
        head=(x//128)%7
        lane=x%128
        main=tl.load(CUR+(head*C+tok+P)*128+lane,(tok<C-P)&(lane<96),other=0)
        suffix=tl.load(GEO+(P+H)*224+(x//128)*32+(lane%32),(tok<C-P)&(lane>=96),other=0)
        tl.store(DST+(P+H)*896+x,tl.where(lane<96,main,suffix),tok<C-P)

def key(rot,geo,out,n,**kw):
    assert rot.numel()*4==3*n and geo.numel()*4==n and out.numel()==n
    assert out.data_ptr()!=rot.data_ptr()
    pack_compact_key[(triton.cdiv(n,2048),)](rot,geo,out,n,2048,num_warps=4)

def value(out,cur,hist,geo,p,s,offset,n,**kw):
    c=5566+s; h=25200
    assert p==526+s and offset==128*s and n==(c+h)*896 and geo.numel()==n//4,(p,s,offset,n)
    block=2048
    grid=sum(triton.cdiv(tok*896,block) for tok in (p,h,c-p))
    pack_segment_value[(grid,)](out,cur,hist,geo,p,h,c,block,num_warps=4)

def rewrite(unit):
    calls=sorted((node for node in ast.walk(unit) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)),key=lambda c:c.lineno)
    runs=[c for c in calls if c.func.attr=='run']
    videos=[c for c in calls if c.func.attr=='default' and ast.unparse(c.func)=='torch.ops.aten._scaled_dot_product_cudnn_attention.default']
    assert len(videos)==50
    replaces={}
    for video in videos:
        rotate,full,tail,assemble,vtail,vpack=[c for c in runs if c.lineno<video.lineno][-6:]
        names=['to_copy_add_cat_clone_mul_neg','cat_clone_slice_transpose','clone_permute_slice_transpose_unsqueeze','scaled_dot_product_cudnn_attention','cat_clone_permute_slice_transpose_unsqueeze','scaled_dot_product_cudnn_attention']
        assert all(s in ast.unparse(c.func) for s,c in zip(names,(rotate,full,tail,assemble,vtail,vpack)))
        assert [len(c.args) for c in (full,tail,assemble,vtail,vpack)]==[8,3,4,7,8]
        assert ast.unparse(full.args[3])==ast.unparse(tail.args[0])==ast.unparse(assemble.args[0])
        assert ast.unparse(full.args[0])==ast.unparse(rotate.args[0])
        assert ast.unparse(assemble.args[2])==ast.unparse(video.args[1])
        saved=['_layout_rot','_layout_cur','_layout_hist','_layout_p','_layout_s','_layout_off']
        store=ast.Tuple([ast.Name(n,ast.Store()) for n in saved],ast.Store())
        replaces[id(full)]=ast.Assign([store],ast.Tuple(full.args[:3]+full.args[4:7],ast.Load()))
        tail.func=vtail.func
        tail.args=[ast.Name(n,ast.Load()) for n in saved[1:3]]+[tail.args[1]]+[ast.Name(n,ast.Load()) for n in saved[3:]]+[tail.args[2]]
        assemble.func=ast.Name('_layout_key',ast.Load())
        assemble.args[0]=ast.Name(saved[0],ast.Load())
        vpack.func=ast.Name('_layout_value',ast.Load())
        replaces[id(assemble)]=[ast.Expr(assemble),ast.Delete([ast.Name(n,ast.Del()) for n in saved])]
    class Change(ast.NodeTransformer):
        def visit_Expr(self,node):
            v=replaces.get(id(node.value))
            if v is None:return self.generic_visit(node)
            if isinstance(v,list):return [ast.copy_location(x,node) for x in v]
            return ast.copy_location(v,node)
    Change().visit(unit)
    ast.fix_missing_locations(unit)
    return len(videos)

def transform(previous,method,module,bank,phase,directory,operators):
    module._layout_key=key;module._layout_value=value
    original=merged_ffn.specialize
    def specialize(unit):
        result=original(unit)
        count=rewrite(unit)
        print(f'LAYOUT_READY rank={operators.rank} phase={phase} layers={count}',flush=True)
        return result
    merged_ffn.specialize=specialize
    try:return previous(method,module,bank,phase,directory,operators)
    finally:merged_ffn.specialize=original
