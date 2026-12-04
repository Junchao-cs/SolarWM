"""One segmented copy launch for K and V; the fixed region is contiguous per head.
Data types and the FP32-to-BF16 rounding of the original pack kernels are retained.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['P'])
def _pair(FK, CK, GK, OK, FV, CV, GV, OV, P, C:tl.constexpr,
          KHEAD:tl.constexpr, VHEAD:tl.constexpr, BLOCK:tl.constexpr):
    pid = tl.program_id(0)
    h = tl.program_id(1)
    fixed_tiles = tl.cdiv(P * 128, BLOCK)
    u = tl.arange(0, BLOCK)
    if pid < fixed_tiles:
        x = pid * BLOCK + u
        d = h * (P+C)*128 + x
        off = h*P*128+x
        tl.store(OK+d, tl.load(FK+off,x<P*128,0), x<P*128)
        tl.store(OV+d, tl.load(FV+off,x<P*128,0), x<P*128)
    else:
        x = (pid-fixed_tiles)*BLOCK + u
        row=x//128
        lane=x%128
        a=tl.load(CK+(h*C*128+x if KHEAD else row*896+h*128+lane),(x<C*128)&(lane<96),0).to(tl.float32)
        b=tl.load(CV+(h*C*128+x if VHEAD else row*896+h*128+lane),(x<C*128)&(lane<96),0).to(tl.float32)
        g=row*224+h*32+lane%32
        ak=tl.load(GK+g,(x<C*128)&(lane>=96),0).to(tl.float32)
        bv=tl.load(GV+g,(x<C*128)&(lane>=96),0).to(tl.float32)
        d=(h*(P+C)+P)*128+x
        tl.store(OK+d,tl.where(lane<96,a,ak),x<C*128)
        tl.store(OV+d,tl.where(lane<96,b,bv),x<C*128)


def paired(k,v,*,khead,vhead):
    fk,ck,gk,ok,tk,pk,sk,nk=k
    fv,cv,gv,ov,tv,pv,sv,nv=v
    if not (tk==tv and pk==pv and sk==sv==128*tk and nk==nv==896*tk and tk-pk==5040 and pk>30240):
        raise ValueError("unsupported Memory packed extent")
    ts=(fk,ck,gk,ok,fv,cv,gv,ov)
    if not all(t.device==ok.device and t.device.type=='cuda' for t in ts) or not all(
        t.dtype==torch.bfloat16 for t in (fk,ok,fv,ov)):
        raise ValueError("unsupported pack tensor")
    if ok.data_ptr()==ov.data_ptr():raise ValueError("alias of pack outputs")
    _pair[(triton.cdiv(pk*128,2048)+triton.cdiv(5040*128,2048),7)](
        fk,ck,gk,ok,fv,cv,gv,ov,pk,5040,khead,vhead,2048,num_warps=4)
