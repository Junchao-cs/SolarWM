"""Frozen auxiliary LoRA branches on existing linear targets, without renaming base state.

Call attach_auxiliary_lora after constructing any trainable adapters and BEFORE
FSDP wrapping. The target owns all auxiliary parameters as a registered child;
the forward hook resolves that child on every call and captures no tensors.
FSDP must support mixed frozen/trainable parameters (e.g. use_orig_params=True
for FSDP1). Disabling this branch never toggles an existing adapter.

The caller supplies exact named_modules paths and already mapped A/B tensors.
The residual is scale * linear(linear(x, A), B), following LoRA (Hu et al.,
arXiv:2106.09685, section 4.1), without dropout or implicit alpha/rank scaling.
Imports remain torch-free until attachment. Disable contexts must cover any
activation-checkpoint recomputation as well as the original forward.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from numbers import Real
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module

_BRANCH_NAME = "_auxiliary_lora"


class AuxiliaryLoRAController:
    """Control only the auxiliary branches attached by one call.

    State is local to this attachment and shared by its branches. Contexts are
    nestable but must not overlap across concurrent forwards on the same model.
    """

    def __init__(self) -> None:
        self._enabled = True

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, *, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise ValueError(f"enabled must be a bool, got {enabled!r}")
        self._enabled = enabled

    @contextmanager
    def disabled(self) -> Iterator[None]:
        """Disable auxiliary contributions, restoring prior state even on error."""
        previous = self._enabled
        self._enabled = False
        try:
            yield
        finally:
            self._enabled = previous


def _forward_hook(
    module: Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Tensor
) -> Tensor:
    branch = getattr(module, _BRANCH_NAME)
    if not branch.controller.enabled:
        return output
    # nn.Linear accepts input=; PEFT Linear accepts x=.
    x = args[0] if args else kwargs.get("x", kwargs.get("input"))
    if x is None:
        raise ValueError("auxiliary LoRA target requires a positional input, x=, or input=")
    return output + branch(x).to(dtype=output.dtype)


def _make_branch(*, a: Tensor, b: Tensor, target: Module, scale: float, controller: Any) -> Module:
    from torch import nn
    from torch.nn import functional

    class FrozenAuxiliaryLoRA(nn.Module):
        def __init__(
            self, *, a: Tensor, b: Tensor, scale: float, controller: AuxiliaryLoRAController
        ) -> None:
            super().__init__()
            # Copy checkpoint storage so caller mutations cannot change the model.
            self.A = nn.Parameter(a, requires_grad=False)
            self.B = nn.Parameter(b, requires_grad=False)
            self.scale = scale
            self.controller = controller

        def forward(self, x: Tensor) -> Tensor:
            # Never use no_grad: frozen weights still contribute to input gradients.
            hidden = functional.linear(x.to(dtype=self.A.dtype), self.A)
            return functional.linear(hidden.to(dtype=self.B.dtype), self.B) * self.scale

    branch = FrozenAuxiliaryLoRA(
        a=a.detach().to(device=target.weight.device).clone(),
        b=b.detach().to(device=target.weight.device).clone(),
        scale=scale,
        controller=controller,
    )
    branch.train(target.training)
    return branch


def _validated_targets(*, model: Module, pairs: Mapping[str, Mapping[str, Tensor]]) -> list:
    import torch

    if not isinstance(model, torch.nn.Module):
        raise ValueError("model must be a torch.nn.Module")
    if not isinstance(pairs, Mapping) or not pairs:
        raise ValueError("pairs must be a nonempty mapping of module names to A/B tensors")
    inventory = dict(model.named_modules(remove_duplicate=False))
    if any(hasattr(module, "_fsdp_wrapped_module") for module in inventory.values()):
        raise ValueError("auxiliary LoRA must be attached before FSDP wrapping")
    targets = []
    seen = set()
    for name, pair in pairs.items():
        if not isinstance(name, str) or name not in inventory:
            raise ValueError(f"auxiliary LoRA target {name!r} is absent from model.named_modules()")
        target = inventory[name]
        if id(target) in seen:
            raise ValueError(f"auxiliary LoRA target {name!r} aliases an already selected module")
        seen.add(id(target))
        if hasattr(target, _BRANCH_NAME):
            raise ValueError(f"auxiliary LoRA target {name!r} already has {_BRANCH_NAME}")
        dimensions = (getattr(target, "in_features", None), getattr(target, "out_features", None))
        if any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in dimensions):
            raise ValueError(
                f"target {name!r} requires positive linear in/out features, got {dimensions}"
            )
        weight = getattr(target, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.is_meta:
            raise ValueError(f"target {name!r} requires a materialized linear weight")
        if tuple(weight.shape) != (dimensions[1], dimensions[0]):
            raise ValueError(
                f"target {name!r} has incompatible linear weight shape {tuple(weight.shape)}"
            )
        if not isinstance(pair, Mapping) or set(pair) != {"A", "B"}:
            raise ValueError(f"target {name!r} pair must contain exactly A and B")
        a, b = pair["A"], pair["B"]
        for label, tensor in (("A", a), ("B", b)):
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.ndim != 2
                or not tensor.is_floating_point()
                or tensor.layout != torch.strided
                or tensor.is_meta
            ):
                raise ValueError(
                    f"target {name!r} {label} must be a materialized floating 2D tensor"
                )
            if not torch.isfinite(tensor).all().item():
                raise ValueError(f"target {name!r} {label} must contain only finite values")
        rank = a.shape[0]
        if (
            rank <= 0
            or tuple(a.shape) != (rank, dimensions[0])
            or tuple(b.shape) != (dimensions[1], rank)
        ):
            raise ValueError(
                f"target {name!r} requires rank > 0, A [rank, {dimensions[0]}], "
                f"B [{dimensions[1]}, rank]; got A {tuple(a.shape)}, B {tuple(b.shape)}"
            )
        targets.append((target, a, b))
    return targets


def attach_auxiliary_lora(
    *, model: Module, pairs: Mapping[str, Mapping[str, Tensor]], scale: float
) -> AuxiliaryLoRAController:
    """Attach scale * B(A(x)) to each named linear target and return its controller.

    A has shape [rank, in_features], B [out_features, rank], with rank > 0.
    All pairs, targets and the finite scalar scale are validated before mutation.
    Frozen copies retain their supplied floating dtypes on the target's device;
    branch outputs are cast back to the target output dtype, including BF16.
    Existing parameters, adapters and state names are preserved. New state names
    end in _auxiliary_lora.A / .B. Empty mappings and duplicate attachments fail.
    """
    if isinstance(scale, bool) or not isinstance(scale, Real) or not math.isfinite(scale):
        raise ValueError(f"auxiliary LoRA scale must be a finite real number, got {scale!r}")
    targets = _validated_targets(model=model, pairs=pairs)
    controller = AuxiliaryLoRAController()
    # Finish allocations before touching the model, too.
    prepared = [
        (target, _make_branch(a=a, b=b, target=target, scale=float(scale), controller=controller))
        for target, a, b in targets
    ]
    attached = []
    handles = []
    try:
        for target, branch in prepared:
            target.add_module(_BRANCH_NAME, branch)
            attached.append(target)
            handles.append(target.register_forward_hook(_forward_hook, with_kwargs=True))
    except Exception:
        for handle in handles:
            handle.remove()
        for target in attached:
            delattr(target, _BRANCH_NAME)
        raise
    return controller


__all__ = ["AuxiliaryLoRAController", "attach_auxiliary_lora"]
