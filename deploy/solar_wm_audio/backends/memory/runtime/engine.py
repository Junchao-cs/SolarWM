"""Load Stage2, then the separate AV Memory delta following the native pipeline."""
import numpy as np
import torch
from ...standard.runtime.engine import inputs as joint_inputs


def load(cfg, device, fusion):
    from solar.backends.minimax_h3.lora import inject_h3_lora
    from solar.backends.minimax_h3.optional import load_transformer
    from solar.backends.minimax_h3.runtime import _base_model_load_receipt
    from solar.backends.minimax_h3.stage_scope import set_stage
    from solar.backends.minimax_h3.memory_audio_weights import load_audio_memory

    set_stage("stage2")
    mc = cfg["model"]
    base = load_transformer(mc, device=device).transformer
    model, lora = inject_h3_lora(
        base, mc["adapter"], base_identity=_base_model_load_receipt(mc, base)
    )
    if fusion == "live":
        _, identity = load_audio_memory(cfg, lora)
    else:
        from ..acceleration.operators.merge import load_fused
        model.eval().requires_grad_(False)
        _, identity = load_fused(cfg, lora, fusion)
    copies = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(copies, identity)
    if any(other != identity for other in copies):
        raise RuntimeError("SP ranks disagree about the AV Memory checkpoint")
    return model.eval().requires_grad_(False), identity


def inputs(path, chunks, generator, device, step):
    from solar.backends.minimax_h3.camera import wan_fixed_intrinsics_like
    from solar.backends.minimax_h3.memory_stage2_rollout import OnlineMemory
    from solar.backends.minimax_h3.stage2_conditions import OnlineMemoryInputs

    src = joint_inputs(path, chunks, generator, device, step)
    intrinsics = wan_fixed_intrinsics_like(src.intrinsics[0, 1:].cpu().numpy()).copy()
    poses = np.linalg.inv(src.views[0, 1:].cpu().numpy().astype(np.float64))
    k = torch.from_numpy(intrinsics).float()
    return OnlineMemoryInputs(src.prompt, src.tags, src.anchor, src.views,
                              torch.cat((k[:1], k))[None].to(device),
                              memory=OnlineMemory(poses, intrinsics, sink_latents=3))
