"""PEFT LoRA discovery, injection, canonical state-dict serialization, and fast addmm forward."""

from __future__ import annotations

import os
import re
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from solar.errors import BackendContractError

LORA_SUFFIXES = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
)
DEFAULT_MAIN_BLOCKS = 50
DEFAULT_REFINER_BLOCKS = 2

_SPEEDUP_ON = os.environ.get("SOLAR_VIDEO_SPEEDUP", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
_FAST_ENABLED = _SPEEDUP_ON and os.environ.get(
    "SOLAR_VIDEO_LORA_FAST", "1"
).strip().lower() not in {"0", "false", "no", "off"}
_ADDMM = _FAST_ENABLED and os.environ.get("SOLAR_VIDEO_LORA_ADDMM", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
FAST_LORA_COUNTERS: dict[str, int] = {"fast": 0, "addmm": 0, "peft": 0}


def canonical_lora_key(key: str) -> str:
    """Strip FSDP/checkpoint/PEFT-adapter-name wrappers into canonical PEFT LoRA keys."""

    parts = [
        part
        for part in key.split(".")
        if part not in {"_fsdp_wrapped_module", "_checkpoint_wrapped_module"}
    ]
    normalized = (
        ".".join(parts)
        .replace(".lora_A.default.weight", ".lora_A.weight")
        .replace(".lora_B.default.weight", ".lora_B.weight")
    )
    if not normalized.startswith("base_model.model."):
        normalized = f"base_model.model.{normalized}"
    return normalized


def _discover_indexed_blocks(
    modules: Mapping[str, Any],
    pattern: str,
    expected_count: int | None,
    label: str,
) -> tuple[str, ...]:
    expr = re.compile(pattern)
    found: dict[int, str] = {}
    for name in modules:
        match = expr.fullmatch(name)
        if match:
            idx = int(match.group(1))
            if idx in found:
                raise BackendContractError(f"duplicate {label} index {idx}")
            found[idx] = name
    if not found:
        raise BackendContractError(f"no {label} blocks discovered in transformer")
    count = len(found) if expected_count is None else int(expected_count)
    required = set(range(count))
    if set(found) != required:
        raise BackendContractError(
            f"{label} topology mismatch: missing={sorted(required - set(found))}, "
            f"extra={sorted(set(found) - required)}"
        )
    return tuple(found[i] for i in range(count))


def discover_lora_targets(
    model: Any,
    *,
    expected_main_blocks: int | None = None,
    expected_refiner_blocks: int | None = None,
) -> tuple[str, ...]:
    """Discover all main + token-refiner block QKVO/FFN ``nn.Linear`` LoRA targets."""

    import torch

    modules = dict(model.named_modules())
    main = _discover_indexed_blocks(
        modules,
        r"(?:.*\.)?transformer_blocks\.(\d+)",
        expected_main_blocks,
        "MiniMax-H3 transformer_blocks",
    )
    refiner = _discover_indexed_blocks(
        modules,
        r"(?:.*\.)?token_refiner\.refiner_blocks\.(\d+)",
        expected_refiner_blocks,
        "MiniMax-H3 token_refiner.refiner_blocks",
    )
    blocks = main + refiner
    for block in blocks:
        attn = modules.get(f"{block}.attn")
        if attn is None or getattr(attn, "fused_projections", False) is not False:
            raise BackendContractError(f"LoRA requires split Q/K/V projections at {block!r}")

    targets = tuple(sorted(f"{block}.{suffix}" for block in blocks for suffix in LORA_SUFFIXES))
    invalid = [
        name
        for name in targets
        if name not in modules or not isinstance(modules[name], torch.nn.Linear)
    ]
    if invalid:
        raise BackendContractError(f"LoRA expected nn.Linear modules; invalid={invalid[:6]}")
    return targets


@dataclass
class LoRARuntime:
    """Handle owning trainable BF16 PEFT LoRA parameters and deterministic I/O."""

    model: Any
    targets: tuple[str, ...]
    parameter_by_key: OrderedDict[str, Any]
    rank: int
    alpha: int

    @property
    def parameters(self) -> tuple[Any, ...]:
        return tuple(self.parameter_by_key.values())

    @property
    def parameter_count(self) -> int:
        return sum(int(p.numel()) for p in self.parameters)

    def state_dict(self) -> OrderedDict[str, Any]:
        return OrderedDict(
            (key, param.detach().cpu()) for key, param in self.parameter_by_key.items()
        )

    def load_state_dict(self, values: Mapping[str, Any], *, broadcast: bool = True) -> None:
        import torch
        import torch.distributed as dist

        remapped = {canonical_lora_key(k): v for k, v in values.items()}
        if set(remapped) != set(self.parameter_by_key):
            missing = sorted(set(self.parameter_by_key) - set(remapped))[:6]
            extra = sorted(set(remapped) - set(self.parameter_by_key))[:6]
            raise BackendContractError(
                f"LoRA checkpoint keys mismatch: missing={missing}, extra={extra}"
            )
        with torch.no_grad():
            for key, param in self.parameter_by_key.items():
                src = remapped[key]
                if tuple(src.shape) != tuple(param.shape):
                    raise BackendContractError(
                        f"LoRA shape mismatch for {key}: {tuple(src.shape)} vs {tuple(param.shape)}"
                    )
                param.copy_(src.to(device=param.device, dtype=param.dtype))
                if broadcast and dist.is_available() and dist.is_initialized():
                    dist.broadcast(param, src=0)

    def metadata(self) -> dict[str, Any]:
        return {
            "schema": "solar_video.lora.v1",
            "rank": self.rank,
            "alpha": self.alpha,
            "target_count": len(self.targets),
            "trainable_parameters": self.parameter_count,
        }


def inject_lora(
    model: Any,
    adapter_cfg: Mapping[str, Any],
) -> tuple[Any, LoRARuntime]:
    """Inject BF16 PEFT LoRA onto ``model`` and verify target/parameter counts."""

    import peft
    import torch

    rank = int(adapter_cfg["rank"])
    alpha = int(adapter_cfg["alpha"])
    if rank < 1 or alpha != rank:
        raise BackendContractError(
            f"LoRA requires positive rank == alpha, got rank={rank}, alpha={alpha}"
        )

    expected_targets = adapter_cfg.get("expected_target_linear_modules")
    expected_main = DEFAULT_MAIN_BLOCKS if expected_targets == 312 else None
    expected_ref = DEFAULT_REFINER_BLOCKS if expected_targets == 312 else None
    targets = discover_lora_targets(
        model,
        expected_main_blocks=expected_main,
        expected_refiner_blocks=expected_ref,
    )
    if expected_targets is not None and len(targets) != int(expected_targets):
        raise BackendContractError(
            f"discovered {len(targets)} LoRA targets, expected {expected_targets}"
        )

    lora_config = peft.LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=float(adapter_cfg.get("dropout", 0.0)),
        target_modules=list(targets),
        bias="none",
        init_lora_weights=True,
    )
    wrapped = peft.get_peft_model(
        model,
        lora_config,
        adapter_name="default",
        autocast_adapter_dtype=False,
    )
    install_fast_lora_forward(wrapped)
    wrapped.peft_config["default"].target_modules = set(targets)
    for param in wrapped.parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.bfloat16)

    keep_vars = wrapped.state_dict(keep_vars=True)
    peft_state = peft.get_peft_model_state_dict(
        wrapped,
        state_dict=keep_vars,
        adapter_name="default",
        save_embedding_layers=False,
    )
    parameter_by_key: OrderedDict[str, Any] = OrderedDict()
    for key in sorted(peft_state):
        val = peft_state[key]
        if not isinstance(val, torch.nn.Parameter):
            raise BackendContractError(f"PEFT entry {key!r} is not an nn.Parameter")
        parameter_by_key[canonical_lora_key(key)] = val

    trainable = tuple(p for p in wrapped.parameters() if p.requires_grad)
    if {id(p) for p in trainable} != {id(p) for p in parameter_by_key.values()}:
        raise BackendContractError("trainable parameters differ from injected LoRA A/B pairs")

    runtime = LoRARuntime(
        model=wrapped,
        targets=targets,
        parameter_by_key=parameter_by_key,
        rank=rank,
        alpha=alpha,
    )
    expected_params = adapter_cfg.get("expected_trainable_parameters")
    if expected_params is not None and runtime.parameter_count != int(expected_params):
        raise BackendContractError(
            f"LoRA trainable parameters={runtime.parameter_count:,}, "
            f"expected={int(expected_params):,}"
        )
    return wrapped, runtime


def install_fast_lora_forward(model: Any) -> None:
    """Install fast ``torch.addmm`` LoRA forward bypassing identity scaling/casting kernels.

    Preserves ``self.base_layer(x)`` invocation so any forward hooks attached to
    ``base_layer`` (such as ``AuxiliaryLoRAController``) execute identically.
    """

    import torch
    from peft.tuners.lora import layer as lora_layer

    linear_cls = lora_layer.Linear
    orig_forward = linear_cls.forward

    def _fast_forward(self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            not _FAST_ENABLED
            or args
            or kwargs
            or self.disable_adapters
            or self.merged
            or len(self.active_adapters) != 1
        ):
            FAST_LORA_COUNTERS["peft"] += 1
            return orig_forward(self, x, *args, **kwargs)
        name = self.active_adapters[0]
        lora_variant = getattr(self, "lora_variant", {})
        use_dora = getattr(self, "use_dora", {})
        if (
            name not in self.lora_A
            or name in lora_variant
            or use_dora.get(name, False)
            or not isinstance(self.lora_dropout[name], torch.nn.Identity)
            or self.scaling[name] != 1.0
        ):
            FAST_LORA_COUNTERS["peft"] += 1
            return orig_forward(self, x, *args, **kwargs)
        lora_a = self.lora_A[name]
        if x.dtype != lora_a.weight.dtype:
            FAST_LORA_COUNTERS["peft"] += 1
            return orig_forward(self, x, *args, **kwargs)
        base_out = self.base_layer(x)
        if base_out.dtype != x.dtype:
            FAST_LORA_COUNTERS["peft"] += 1
            return orig_forward(self, x, *args, **kwargs)

        FAST_LORA_COUNTERS["fast"] += 1
        lora_b = self.lora_B[name]
        if (
            _ADDMM
            and lora_b.bias is None
            and base_out.ndim >= 2
            and base_out.dtype == lora_b.weight.dtype
        ):
            FAST_LORA_COUNTERS["addmm"] += 1
            down = lora_a(x)
            out_features = base_out.shape[-1]
            fused = torch.addmm(
                base_out.reshape(-1, out_features),
                down.reshape(-1, down.shape[-1]),
                lora_b.weight.t(),
            )
            return fused.reshape(base_out.shape)
        return base_out + lora_b(lora_a(x))

    # Bind only our adapters. Other backends may use PEFT in the same process.
    for module in model.modules():
        if type(module) is linear_cls:
            module.forward = _fast_forward.__get__(module, linear_cls)


def configure_fast_lora(*, fast_lora: bool, lora_addmm: bool) -> None:
    """Configure fast PEFT LoRA evaluation and GEMM-epilogue ``torch.addmm`` fusion."""

    global _FAST_ENABLED, _ADDMM
    _FAST_ENABLED = bool(fast_lora)
    _ADDMM = bool(fast_lora and lora_addmm)


__all__ = [
    "DEFAULT_MAIN_BLOCKS",
    "DEFAULT_REFINER_BLOCKS",
    "FAST_LORA_COUNTERS",
    "LORA_SUFFIXES",
    "LoRARuntime",
    "canonical_lora_key",
    "configure_fast_lora",
    "discover_lora_targets",
    "inject_lora",
    "install_fast_lora_forward",
]
