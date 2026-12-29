"""Camera-free training on packed video and audio samples."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from solar.errors import BackendContractError

from .config import validate_config


class SolarVideoBackend:
    family = "solar_video"

    def validate_config(self, config: Mapping[str, Any]) -> None:
        if config.get("model", {}).get("architecture") == "magi2":
            from .magi2_ar.config import validate

            validate(config)
            return
        validate_config(config)

    def train(self, config: Mapping[str, Any]) -> int:
        if config.get("model", {}).get("architecture") == "magi2":
            from .magi2_ar.trainer import run_training
        else:
            from .training import run_training

        run_training(config)
        return 0

    def infer(self, config: Mapping[str, Any]) -> int:
        raise BackendContractError("solar_video supports training only")

    def preencode(self, config: Mapping[str, Any]) -> int:
        raise BackendContractError("solar_video requires preencoded inputs")


def create_backend(*, family: str) -> SolarVideoBackend:
    if family != SolarVideoBackend.family:
        raise BackendContractError(f"unsupported backend family {family!r}")
    return SolarVideoBackend()
