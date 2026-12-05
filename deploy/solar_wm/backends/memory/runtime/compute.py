def merge_linear(module, *, stripe=256):
    import torch
    names=tuple(module.active_adapters)
    if names!=('default','memory') or module.training or module.merged or module.disable_adapters:
        raise ValueError('two active unmerged inference adapters required')
    base=module.get_base_layer(); w=base.weight
    if type(base) is not torch.nn.Linear or module.fan_in_fan_out or w.dtype!=torch.bfloat16 or w.requires_grad:
        raise ValueError('expected frozen BF16 Linear')
    for name in names:
        a=module.lora_A[name].weight;b=module.lora_B[name].weight
        if (a.shape[1]!=w.shape[1] or b.shape!=(w.shape[0],a.shape[0]) or
            a.device!=w.device or b.device!=w.device or a.dtype!=w.dtype or b.dtype!=w.dtype or
            module.lora_A[name].bias is not None or module.lora_B[name].bias is not None or
            module.use_dora.get(name,False) or module.lora_dropout[name].training):
            raise ValueError('unsupported adapter projection')
    with torch.no_grad():
        a32=[module.lora_A[n].weight.float() for n in names]
        for i in range(0,len(w),stripe):
            rows=slice(i,i+stripe);m=w[rows].float()
            for n,a in zip(names,a32):
                m.addmm_(module.lora_B[n].weight[rows].float(),a,alpha=float(module.scaling[n]))
            w[rows].copy_(m)
    return base

def merge_blocks(engine):
    import torch
    paths=('attn.to_q','attn.to_k','attn.to_v','attn.to_out.0','ff.net.0.proj','ff.net.2')
    assert len(engine.base.transformer_blocks)==50
    plan=[];seen=set()
    for block in engine.base.transformer_blocks:
        for path in paths:
            parent,leaf=path.rsplit('.',1)
            owner=block.get_submodule(parent);module=getattr(owner,leaf)
            if module.base_layer.weight.data_ptr() in seen:raise ValueError('tied projection')
            seen.add(module.base_layer.weight.data_ptr())
            assert all(module.lora_A[n].weight.shape[0]==384 for n in ('default','memory'))
            plan.append((owner,leaf,module))
    precision=torch.backends.cuda.matmul.fp32_precision
    witnesses=[]
    try:
        torch.backends.cuda.matmul.fp32_precision='ieee'
        for j,(owner,leaf,module) in enumerate(plan):
            probe=j in (0,4,150,299)
            if probe:
                layer=module.get_base_layer();names=tuple(module.active_adapters)
                rows=layer.weight[:16].float()
                half=rows.addmm(module.lora_B[names[0]].weight[:16].float(),module.lora_A[names[0]].weight.float(),alpha=float(module.scaling[names[0]]))
                both=half.addmm(module.lora_B[names[1]].weight[:16].float(),module.lora_A[names[1]].weight.float(),alpha=float(module.scaling[names[1]]))
            new=merge_linear(module);setattr(owner,leaf,new)
            if probe:
                # Independent 16-row FP32 GEMMs may select a different kernel;
                # compare errors diagnostically instead of demanding bit identity.
                actual=new.weight[:16].float()
                witnesses.append(dict(projection=j,changed_by_memory=int((actual!=half.bfloat16().float()).sum().item()),
                    max_delta_from_both=float((actual-both.bfloat16().float()).abs().max().item()),
                    memory_rms=float((both-half).square().mean().sqrt().item())))
    finally:torch.backends.cuda.matmul.fp32_precision=precision
    torch.cuda.synchronize(engine.device)
    if not all(r['memory_rms']>0 and r['changed_by_memory']>0 for r in witnesses):
        raise ValueError('no observed contribution from Memory at a sampled projection')
    return len(plan),witnesses

def install_long_attention():
    import torch
    from torch import Tensor
    from flash_attn.cute.interface import flash_attn_func
    from ..acceleration.attention import memory as attention
    original=attention.video_segment
    # The operator name is part of the serialized Inductor graph ABI.
    @torch.library.custom_op("snow_memory_port::long_attention",mutates_args=())
    def long_attention(q:Tensor,k:Tensor,v:Tensor)->Tensor:
        if not(q.ndim==k.ndim==v.ndim==4 and q.shape==(1,5040,7,128) and k.shape==v.shape
               and k.shape[0]==1 and k.shape[1]>30240 and k.shape[2:]==(7,128)
               and q.device==k.device==v.device and q.dtype==k.dtype==v.dtype==torch.bfloat16):
            raise ValueError("unexpected mature Memory query/key layout")
        # FA4 needs contiguous head dimension only.
        seq=[x if x.stride(-1)==1 else x.contiguous() for x in (q,k,v)]
        out=flash_attn_func(*seq,causal=False)
        return (out[0] if isinstance(out,tuple) else out).contiguous()
    @long_attention.register_fake
    def fake(q,k,v):return torch.empty_like(q,memory_format=torch.contiguous_format)
    def video_segment(q,k,v):
        # projected_function has already selected the five-latent video segment.
        if k.shape[1]>30240:
            return torch.ops.snow_memory_port.long_attention.default(q,k,v)
        return original(q,k,v)
    attention.video_segment=video_segment

def install_compute(engine):
    if engine.session_count or engine.route is not None:raise RuntimeError('install before first request')
    count,witness=merge_blocks(engine)
    install_long_attention()
    return dict(merged_projections=count,adapters=['default','memory'],main_blocks=50,weight_contribution_samples=witness,
                fa4_long=True,weights_on_disk_changed=False)
