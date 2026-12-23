"""Fold only the main blocks, leaving the two one-shot refiner blocks unchanged."""

import torch


@torch.no_grad()
def merge(base):
    layers = []
    if len(base.transformer_blocks) != 50:
        raise ValueError("Requires H3-33B")
    for block in base.transformer_blocks:
        for path in (
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out.0",
            "ff.net.0.proj",
            "ff.net.2",
        ):
            parent, name = path.rsplit(".", 1)
            target = block.get_submodule(path)
            if (
                target.training
                or target.merged
                or target.disable_adapters
                or list(target.active_adapters) != ["default"]
                or target.scaling["default"] != 1
            ):
                raise ValueError(f"Unexpected LoRA state: {path}")
            w = target.base_layer.weight
            a = target.lora_A["default"].weight
            b = target.lora_B["default"].weight
            if (
                a.shape != (384, w.size(1))
                or b.shape != (w.size(0), 384)
                or not all(x.dtype == torch.bfloat16 and x.device == w.device for x in (w, a, b))
            ):
                raise ValueError(f"Unexpected LoRA layout: {path}")
            layers.append((block.get_submodule(parent), name, target, w, a, b))
    if len({w.data_ptr() for _, _, _, w, _, _ in layers}) != 300:
        raise ValueError("Shared layer weights")
    policy = torch.backends.cuda.matmul.fp32_precision
    try:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        for parent, name, target, w, a, b in layers:
            a32 = a.float()
            for off in range(0, len(w), 512):
                part = slice(off, off + 512)
                w[part].copy_(torch.addmm(w[part].float(), b[part].float(), a32))
            setattr(parent, name, target.base_layer)
    finally:
        torch.backends.cuda.matmul.fp32_precision = policy
    return len(layers)
