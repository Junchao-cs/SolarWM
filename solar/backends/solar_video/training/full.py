"""Local trainable shards of the full H3 transformer, without PEFT adapters."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from typing import Any

import torch

from solar.errors import CheckpointError


def model_signature(model: Any) -> str:
    """Record the original tensor layout before FSDP replaces it with local views."""
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        digest.update(f"{name}:{tuple(p.shape)}:{p.dtype}\n".encode())
    return digest.hexdigest()


class FullWeights:
    """Use original parameter views only at quiescent, resharded step boundaries."""

    def __init__(self, model: Any, *, signature: str, sharded: bool, count: int):
        self.model = model
        self.signature = signature
        self.sharded = sharded
        self.parameter_count = count
        self.parameter_by_key = OrderedDict(model.named_parameters())
        if not self.parameter_by_key or any(not p.requires_grad for p in self.parameters):
            raise ValueError(
                "Full H3 training requires every transformer parameter to be trainable"
            )

    @property
    def parameters(self) -> tuple[torch.nn.Parameter, ...]:
        return tuple(self.parameter_by_key.values())

    def metadata(self) -> dict[str, Any]:
        return dict(
            schema="solar_video.full.v1",
            layout=self.signature,
            sharded=self.sharded,
            trainable_parameters=self.parameter_count,
            torch=str(torch.__version__),
        )

    def state_dict(self) -> dict[str, torch.Tensor]:
        # Never serialize an underlying FlatParameter storage via a small tensor view.
        return {k: v.detach().to("cpu", copy=True) for k, v in self.parameter_by_key.items()}

    @torch.no_grad()
    def load_state_dict(self, values: dict[str, torch.Tensor]) -> None:
        if values.keys() != self.parameter_by_key.keys():
            raise CheckpointError("Full transformer parameter names changed")
        for name, p in self.parameter_by_key.items():
            if p.shape != values[name].shape:
                raise CheckpointError(f"Full transformer shard shape changed for {name}")
            p.copy_(values[name])
