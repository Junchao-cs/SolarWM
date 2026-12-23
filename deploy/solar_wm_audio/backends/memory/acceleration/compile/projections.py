"""Preserve the native two-stage rounding of the joint Memory adapter."""

import torch

from solar.backends.minimax_h3.fused_ops import qk_norm

from ....standard.acceleration.compile.projections import Projections


def check_adapters(base):
    if len(base.transformer_blocks) != 50:
        raise ValueError("Expected H3-33B")
    for block in base.transformer_blocks:
        for key in (
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out.0",
            "ff.net.0.proj",
            "ff.net.2",
        ):
            module = block.get_submodule(key)
            if (
                module.training
                or module.merged
                or module.disable_adapters
                or list(module.active_adapters) != ["default"]
                or module.scaling["default"] != 1
                or not isinstance(module.lora_dropout["default"], torch.nn.Identity)
            ):
                raise ValueError(f"Expected one active unit-scale Memory adapter: {key}")
            w = module.base_layer.weight
            a, b = module.lora_A["default"], module.lora_B["default"]
            if (
                a.bias is not None
                or b.bias is not None
                or a.weight.shape != (384, w.size(1))
                or b.weight.shape != (w.size(0), 384)
                or not all(
                    t.dtype == torch.bfloat16 and t.device == w.device
                    for t in (w, a.weight, b.weight)
                )
            ):
                raise ValueError(f"Unexpected Memory adapter layout: {key}")


def add_delta(layer, x, value):
    # Match the active PEFT LoRA addmm epilogue. Do not quantize W + B @ A.
    down = layer.lora_A["default"](x)
    return torch.addmm(
        value.flatten(0, 1), down.flatten(0, 1), layer.lora_B["default"].weight.t()
    ).view_as(value)


class MemoryProjections(Projections):
    def __call__(self, attn, x):
        if self.enabled:
            torch._dynamo.mark_dynamic(x, 1)
        layers = (attn.to_q, attn.to_k, attn.to_v)
        values = self.project(
            x, *(m.base_layer.weight for m in layers), *(m.base_layer.bias for m in layers)
        )
        q, k, v = (
            add_delta(m, x, y).unflatten(-1, (56, 128)) for m, y in zip(layers, values, strict=True)
        )
        q = qk_norm(attn.norm_q, q)
        k = qk_norm(attn.norm_k, k)
        if self.enabled:
            for tensor in (q, k, v):
                torch._dynamo.mark_dynamic(tensor, 1)
        return self.pack(q, k, v)
