"""Lazy MiniMax-H3 backend boundary."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from solar.errors import BackendContractError

from .config import validate_h3_config
from .memory_config import memory_enabled
from .speedup import apply_speedup_environment


@dataclass(frozen=True)
class MiniMaxH3Backend:
    """Public plugin; heavy H3 dependencies load only after an action starts."""

    family: str = "minimax_h3"

    def validate_config(self, config: Mapping[str, Any]) -> None:
        validate_h3_config(config)
        if config.get("inference", {}).get("memory") is not None:
            from .memory_inference import validate_memory_inference

            validate_memory_inference(config)

    def train(self, config: Mapping[str, Any]) -> int:
        self.validate_config(config)
        if memory_enabled(config):
            # Mixed Memory/AV token counts fragment the CUDA allocator. Set this
            # before runtime imports torch, while preserving launcher overrides.
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        apply_speedup_environment(config)
        from .runtime import run_training

        return int(run_training(config))

    def infer(self, config: Mapping[str, Any]) -> int:
        self.validate_config(config)
        apply_speedup_environment(config)
        from .runtime import run_inference

        return int(run_inference(config))

    def preencode(self, config: Mapping[str, Any]) -> int:
        self.validate_config(config)
        from .preencode_runner import run_preencode

        return int(run_preencode(config))


def create_backend(*, family: str = "minimax_h3") -> MiniMaxH3Backend:
    """Factory used by the global lazy backend registry."""

    if family != "minimax_h3":
        raise BackendContractError(f"MiniMax-H3 backend cannot serve family {family!r}")
    return MiniMaxH3Backend(family=family)


__all__ = ["MiniMaxH3Backend", "create_backend"]
