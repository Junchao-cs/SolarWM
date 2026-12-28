"""Frozen auxiliary CFG training adapter LoRA support.

During training with a CFG-distilled base model, attaching a frozen CFG training
adapter (``training_assistant``) absorbs distilled guidance without doubling forward
passes; during validation/inference, the auxiliary adapter is disabled or omitted
so only the task LoRA runs.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from solar.errors import BackendContractError

from .lora import LORA_SUFFIXES

_AUX_BRANCH_ATTR = "_auxiliary_cfg_lora"


class AuxiliaryLoRAController:
    """Toggle or detach an auxiliary frozen LoRA without mutating base or PEFT weights."""

    def __init__(self) -> None:
        self.enabled: bool = True
        self._handles: list[Any] = []
        self._targets: list[Any] = []

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for target in self._targets:
            if hasattr(target, _AUX_BRANCH_ATTR):
                delattr(target, _AUX_BRANCH_ATTR)
        self._targets.clear()


def attach_auxiliary_lora(
    *,
    model: Any,
    pairs: Mapping[str, Mapping[str, Any]],
    scale: float = 1.0,
) -> AuxiliaryLoRAController:
    """Attach frozen ``scale * (x @ A^T @ B^T)`` forward hooks to named linear layers."""

    import torch
    import torch.nn.functional as F

    if not math.isfinite(float(scale)):
        raise ValueError(f"auxiliary LoRA scale must be finite, got {scale}")
    if not pairs:
        raise ValueError("auxiliary LoRA pairs mapping must not be empty")

    modules = dict(model.named_modules())
    validated: list[tuple[Any, Any, Any]] = []
    for name, pair in pairs.items():
        raw_mod = modules.get(name)
        target = getattr(raw_mod, "base_layer", raw_mod)
        if target is None or not isinstance(target, torch.nn.Linear):
            raise BackendContractError(f"auxiliary LoRA target {name!r} is not an nn.Linear module")
        if hasattr(target, _AUX_BRANCH_ATTR):
            raise BackendContractError(f"auxiliary LoRA already attached at {name!r}")
        if set(pair) != {"A", "B"}:
            raise BackendContractError(f"auxiliary LoRA {name!r} requires keys 'A' and 'B'")
        a, b = pair["A"], pair["B"]
        rank = int(a.shape[0])
        if (
            a.ndim != 2
            or b.ndim != 2
            or rank < 1
            or tuple(a.shape) != (rank, target.in_features)
            or tuple(b.shape) != (target.out_features, rank)
        ):
            raise BackendContractError(
                f"auxiliary LoRA shape mismatch at {name!r}: "
                f"A={tuple(a.shape)}, B={tuple(b.shape)}, weight={tuple(target.weight.shape)}"
            )
        if not (bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())):
            raise BackendContractError(f"auxiliary LoRA at {name!r} contains non-finite weights")
        validated.append((target, a.detach().clone(), b.detach().clone()))

    controller = AuxiliaryLoRAController()
    factor = float(scale)

    class _AuxBranch(torch.nn.Module):
        def __init__(self, down: torch.Tensor, up: torch.Tensor) -> None:
            super().__init__()
            self.register_buffer("A", down, persistent=False)
            self.register_buffer("B", up, persistent=False)

    def _hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> Any:
        if not controller.enabled:
            return output
        x = args[0] if args else kwargs.get("input")
        branch = getattr(module, _AUX_BRANCH_ATTR, None)
        if branch is None or x is None:
            return output
        a = branch.A.to(device=x.device, dtype=x.dtype)
        b = branch.B.to(device=x.device, dtype=x.dtype)
        delta = F.linear(F.linear(x, a), b)
        if factor != 1.0:
            delta = delta * factor
        return output + delta.to(output.dtype)

    for target, a, b in validated:
        branch = _AuxBranch(a.to(device=target.weight.device), b.to(device=target.weight.device))
        target.add_module(_AUX_BRANCH_ATTR, branch)
        controller._targets.append(target)
        controller._handles.append(target.register_forward_hook(_hook, with_kwargs=True))

    return controller


def convert_auxiliary_lora_weights(
    *,
    state: Mapping[str, Any],
    model: Any,
    adapter_format: str = "auto",
) -> dict[str, dict[str, Any]]:
    """Translate auxiliary CFG training adapter LoRA tensors to split Diffusers modules.

    Handles both:
    1. Split Diffusers LoRA keys (``transformer_blocks.{i}.attn.to_q``, etc.) via
       ``adapter_format='diffusers_lora'`` or ``'auto'``, and
    2. Fused QKV & ``[gate; up]`` MLP LoRA keys (``diffusion_model.blocks.{i}.attn.qkv_proj``,
       ``attn.out_proj``, ``mlp.fc1`` ``[gate; up]`` -> SwiGLU ``[up; gate]``, ``mlp.fc2``) via
       ``adapter_format='fused_qkv_mlp_lora'`` or ``'auto'``.
    """

    fmt = str(adapter_format).strip().lower()
    if fmt not in {"auto", "diffusers_lora", "fused_qkv_mlp_lora"}:
        raise BackendContractError(f"unsupported auxiliary LoRA format {adapter_format!r}")
    modules = dict(model.named_modules())

    direct_matches = [k for k in state if any(f".{suffix}.lora_" in k for suffix in LORA_SUFFIXES)]
    if fmt == "diffusers_lora" or (
        fmt == "auto" and direct_matches and len(direct_matches) == len(state)
    ):
        if len(direct_matches) != len(state) or not direct_matches:
            raise BackendContractError("diffusers_lora adapter contains non-Diffusers LoRA keys")
        pairs: dict[str, dict[str, Any]] = {}
        for key, tensor in state.items():
            clean = key.removeprefix("base_model.model.")
            match = re.fullmatch(r"(.+)\.lora_([AB])\.weight", clean)
            if match is None:
                raise BackendContractError(f"unexpected direct adapter key {key!r}")
            pairs.setdefault(match.group(1), {})[match.group(2)] = tensor.detach().clone()
        return pairs

    # Fused QKV & [gate; up] MLP LoRA layout:
    main_count = sum(1 for name in modules if re.fullmatch(r"transformer_blocks\.\d+", name))
    ref_count = sum(
        1 for name in modules if re.fullmatch(r"token_refiner\.refiner_blocks\.\d+", name)
    )
    block_pairs = [
        *((f"diffusion_model.blocks.{i}", f"transformer_blocks.{i}") for i in range(main_count)),
        *(
            (f"diffusion_model.token_refiner.blocks.{i}", f"token_refiner.refiner_blocks.{i}")
            for i in range(ref_count)
        ),
    ]

    converted: dict[str, dict[str, Any]] = {}
    expected_key_count = len(block_pairs) * 8
    if len(state) != expected_key_count:
        raise BackendContractError(
            f"fused_qkv_mlp_lora adapter expected {expected_key_count} tensors for "
            f"{main_count}+{ref_count} blocks, got {len(state)}"
        )

    for src_prefix, dst_prefix in block_pairs:
        qkv_a = state[f"{src_prefix}.attn.qkv_proj.lora_A.weight"]
        qkv_b = state[f"{src_prefix}.attn.qkv_proj.lora_B.weight"]
        if qkv_b.shape[0] % 3 != 0:
            raise BackendContractError(f"{src_prefix}.attn.qkv_proj B rows must be divisible by 3")
        q_b, k_b, v_b = qkv_b.chunk(3, dim=0)
        for dst_suffix, up_slice in (("attn.to_q", q_b), ("attn.to_k", k_b), ("attn.to_v", v_b)):
            converted[f"{dst_prefix}.{dst_suffix}"] = {
                "A": qkv_a.detach().clone(),
                "B": up_slice.detach().clone(),
            }

        out_a = state[f"{src_prefix}.attn.out_proj.lora_A.weight"]
        out_b = state[f"{src_prefix}.attn.out_proj.lora_B.weight"]
        converted[f"{dst_prefix}.attn.to_out.0"] = {
            "A": out_a.detach().clone(),
            "B": out_b.detach().clone(),
        }

        fc1_a = state[f"{src_prefix}.mlp.fc1.lora_A.weight"]
        fc1_b = state[f"{src_prefix}.mlp.fc1.lora_B.weight"]
        if fc1_b.shape[0] % 2 != 0:
            raise BackendContractError(f"{src_prefix}.mlp.fc1 B rows must be divisible by 2")
        gate_b, up_b = fc1_b.chunk(2, dim=0)
        # Fused MLP orders [gate; up], whereas Diffusers SwiGLU orders [up; gate].
        import torch

        converted[f"{dst_prefix}.ff.net.0.proj"] = {
            "A": fc1_a.detach().clone(),
            "B": torch.cat((up_b, gate_b), dim=0).detach().clone(),
        }

        fc2_a = state[f"{src_prefix}.mlp.fc2.lora_A.weight"]
        fc2_b = state[f"{src_prefix}.mlp.fc2.lora_B.weight"]
        converted[f"{dst_prefix}.ff.net.2"] = {
            "A": fc2_a.detach().clone(),
            "B": fc2_b.detach().clone(),
        }

    return converted


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_cfg_adapter_file(spec: Mapping[str, Any] | None) -> Path | None:
    """Validate existence and optional SHA-256 pin of a CFG training adapter."""

    if spec is None:
        return None
    adapter_path = Path(str(spec["path"]))
    if not adapter_path.is_file():
        raise BackendContractError(f"CFG training adapter file does not exist: {adapter_path}")
    expected_sha = spec.get("sha256")
    if expected_sha is not None:
        observed_sha = _sha256_file(adapter_path)
        if observed_sha != expected_sha:
            raise BackendContractError(
                f"CFG training adapter SHA-256 mismatch for {adapter_path}: "
                f"got {observed_sha}, expected {expected_sha}"
            )
    return adapter_path


def attach_cfg_training_adapter(
    *,
    model: Any,
    spec: Mapping[str, Any] | None,
) -> AuxiliaryLoRAController | None:
    """Load and attach a frozen CFG training adapter onto the unwrapped base transformer."""

    adapter_path = verify_cfg_adapter_file(spec)
    if adapter_path is None:
        return None
    from safetensors.torch import load_file

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    raw_state = load_file(str(adapter_path), device="cpu")
    fmt = str(spec.get("format", "auto")) if isinstance(spec, Mapping) else "auto"
    pairs = convert_auxiliary_lora_weights(state=raw_state, model=base, adapter_format=fmt)
    scale = float(spec.get("multiplier", 1.0)) if isinstance(spec, Mapping) else 1.0
    return attach_auxiliary_lora(model=base, pairs=pairs, scale=scale)


__all__ = [
    "AuxiliaryLoRAController",
    "attach_auxiliary_lora",
    "attach_cfg_training_adapter",
    "convert_auxiliary_lora_weights",
    "verify_cfg_adapter_file",
]
