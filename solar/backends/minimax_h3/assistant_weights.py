"""Validate and translate the published Ostris H3 v3 assistant without loading it.

Only the 416 BF16 rank-32 factors of the ordinary FL2VA v3 release are accepted.
Return 312 pairs relative to an unwrapped Diffusers/Solar transformer, with owned,
detached tensors. Neither source tensors nor model modules are modified.

Mapping evidence: ostris/ai-toolkit@e9c72b762748e4d31837fbeb3b87d01a5b143321,
extensions_built_in/diffusion_models/minimax_h3/src/transformer.py,
MiniMaxH3Attention.forward and MiniMaxH3Mlp.forward: contiguous Q/K/V and
[gate; up]. Diffusers 0.40.0 models/activations.py::SwiGLU.forward consumes
[up; gate]. Both main and token-refiner blocks use these same projections.

Convrot requires NO transform of these LoRA factors: at that Toolkit commit,
toolkit/network_mixins.py::ToolkitModuleMixin.forward passes the original input to
_call_forward, separately from org_forward. toolkit/util/convrot_quant.py::
ConvRotInt8Quantizer.forward rotates only the base branch input. Do not apply
the raw base-checkpoint per-head QKV reorder to an in-memory-layout adapter.

The source assistant loader (minimax_h3.py::load_training_adapter) sets
alpha=rank=32 and multiplier=1: these factors represent delta=B@A without
additional scaling. Caller owns artifact identity, model provenance and toggles;
shape validation cannot prove FL2VA versus Ref2VA identity or base equivalence.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from solar.errors import BackendContractError

from .lora import H3_LORA_SUFFIXES

_SOURCE_SHAPES = {
    "attn.qkv_proj": ((32, 5376), (21504, 32)),
    "attn.out_proj": ((32, 7168), (5376, 32)),
    "mlp.fc1": ((32, 5376), (28672, 32)),
    "mlp.fc2": ((32, 14336), (5376, 32)),
}
_TARGET_SHAPES = {
    "attn.to_q": (5376, 7168),
    "attn.to_k": (5376, 7168),
    "attn.to_v": (5376, 7168),
    "attn.to_out.0": (7168, 5376),
    "ff.net.0.proj": (5376, 28672),
    "ff.net.2": (14336, 5376),
}
_BLOCKS = tuple(
    (f"diffusion_model.{source}.{i}", f"{target}.{i}")
    for source, target, count in (
        ("blocks", "transformer_blocks", 50),
        ("token_refiner.blocks", "token_refiner.refiner_blocks", 2),
    )
    for i in range(count)
)


def _validate_source(*, state: Mapping[str, Any]) -> None:
    import torch

    expected = {
        f"{block}.{suffix}.lora_{side}.weight": shape
        for block, _ in _BLOCKS
        for suffix, shapes in _SOURCE_SHAPES.items()
        for side, shape in zip("AB", shapes, strict=True)
    }
    if not isinstance(state, Mapping) or set(state) != set(expected):
        observed = set(state) if isinstance(state, Mapping) else set()
        missing = sorted(set(expected) - observed)[:4]
        extra = sorted(map(str, observed - set(expected)))[:4]
        raise BackendContractError(
            f"Ostris v3 requires exactly 416 source tensors; missing={missing}, extra={extra}"
        )
    for name, shape in expected.items():
        value = state[name]
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.bfloat16
            or tuple(value.shape) != shape
            or value.layout != torch.strided
            or value.device.type == "meta"
        ):
            raise BackendContractError(
                f"Ostris v3 source {name} requires a materialized BF16 rank-32 "
                f"factor of shape {shape}"
            )
        if not bool(torch.isfinite(value).all()):
            raise BackendContractError(f"Ostris v3 source {name} contains non-finite values")


def _validate_targets(*, model: Any) -> None:
    if not callable(getattr(model, "named_modules", None)):
        raise BackendContractError("Ostris v3 target must be an unwrapped H3 model")
    modules = dict(model.named_modules())
    expected_blocks = {target for _, target in _BLOCKS}
    blocks = {
        name
        for name in modules
        if re.fullmatch(r"(?:transformer_blocks|token_refiner\.refiner_blocks)\.\d+", name)
    }
    if blocks != expected_blocks:
        raise BackendContractError("Ostris v3 target requires exactly 50 main and 2 refiner blocks")
    expected_targets = {
        f"{block}.{suffix}" for block in expected_blocks for suffix in H3_LORA_SUFFIXES
    }
    observed_targets = {
        name for name in modules if any(name.endswith(f".{s}") for s in H3_LORA_SUFFIXES)
    }
    if observed_targets != expected_targets:
        raise BackendContractError("Ostris v3 target requires exactly 312 QKVO/FFN projections")
    for block in sorted(expected_blocks):
        attn = modules.get(f"{block}.attn")
        if getattr(attn, "fused_projections", None) is not False:
            raise BackendContractError(f"Ostris v3 requires unfused Q/K/V at {block}")
        for suffix, shape in _TARGET_SHAPES.items():
            name = f"{block}.{suffix}"
            module = modules[name]
            # PEFT leaves expose these dimensions; reading weight may dequantize
            # a base or materialize a sharded tensor, so it is deliberately avoided.
            dimensions = (
                getattr(module, "in_features", None),
                getattr(module, "out_features", None),
            )
            if dimensions != shape:
                raise BackendContractError(
                    f"Ostris v3 target {name} requires in/out dimensions {shape}, got {dimensions}"
                )


def _map_block(*, pairs: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Map one validated block; dimension-independent for numerical CPU tests."""
    import torch

    result = {}

    def owned(suffix: str, down: Any, up: Any) -> None:
        result[suffix] = {"A": down.detach().clone(), "B": up.detach().clone()}

    qkv = pairs["attn.qkv_proj"]
    for suffix, up in zip(
        ("attn.to_q", "attn.to_k", "attn.to_v"), qkv["B"].chunk(3, 0), strict=True
    ):
        owned(suffix, qkv["A"], up)
    out = pairs["attn.out_proj"]
    owned("attn.to_out.0", out["A"], out["B"])
    fc1 = pairs["mlp.fc1"]
    gate, up = fc1["B"].chunk(2, 0)
    owned("ff.net.0.proj", fc1["A"], torch.cat((up, gate), 0))
    fc2 = pairs["mlp.fc2"]
    owned("ff.net.2", fc2["A"], fc2["B"])
    return result


def convert_ostris_v3(*, state: Mapping[str, Any], model: Any) -> dict[str, dict[str, Any]]:
    """Return owned, unscaled A/B factors after validating the complete contract.

    Pass tensor entries only, without safetensors metadata, and the unwrapped
    transformer (individual projection leaves may already be PEFT wrapped).
    All validation precedes conversion; this function never loads or merges.
    """
    _validate_source(state=state)
    _validate_targets(model=model)
    result = {}
    for source, target in _BLOCKS:
        pairs = {
            suffix: {side: state[f"{source}.{suffix}.lora_{side}.weight"] for side in "AB"}
            for suffix in _SOURCE_SHAPES
        }
        for suffix, pair in _map_block(pairs=pairs).items():
            result[f"{target}.{suffix}"] = pair
    return result
