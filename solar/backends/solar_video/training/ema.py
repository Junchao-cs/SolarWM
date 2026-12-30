"""FP32 exponential moving average (EMA) tracker over trainable parameters."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from typing import Any

import torch


class ShardedEMA:
    """FP32 EMA shadow weights for trainable parameters with reversible shadow evaluation."""

    def __init__(
        self,
        parameter_by_key: Mapping[str, torch.nn.Parameter],
        *,
        decay: float = 0.995,
        start_step: int = 0,
        update_every_steps: int = 1,
    ) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay must lie in (0, 1), got {decay}")
        self._params = OrderedDict(parameter_by_key)
        self.decay = float(decay)
        self.start_step = int(start_step)
        self.update_every_steps = max(1, int(update_every_steps))
        self.num_updates = 0
        self.shadow: OrderedDict[str, torch.Tensor] = OrderedDict(
            (key, param.detach().float().clone()) for key, param in self._params.items()
        )

    @torch.no_grad()
    def update(self, step: int) -> bool:
        if step < self.start_step or (step - self.start_step) % self.update_every_steps != 0:
            return False
        if self.num_updates == 0 and step == self.start_step and self.start_step > 0:
            for key, param in self._params.items():
                self.shadow[key].copy_(param.detach().float())
            self.num_updates = 1
            return True
        one_minus = 1.0 - self.decay
        for key, param in self._params.items():
            self.shadow[key].mul_(self.decay).add_(param.detach().float(), alpha=one_minus)
        self.num_updates += 1
        return True

    @contextmanager
    def apply_shadow(self) -> Any:
        """Temporarily swap EMA weights into the live trainable parameters for validation/export."""

        backup = OrderedDict((key, param.detach().clone()) for key, param in self._params.items())
        try:
            with torch.no_grad():
                for key, param in self._params.items():
                    param.copy_(self.shadow[key].to(device=param.device, dtype=param.dtype))
            yield
        finally:
            with torch.no_grad():
                for key, param in self._params.items():
                    param.copy_(backup[key])

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema": "solar_video.ema.v1",
            "decay": self.decay,
            "start_step": self.start_step,
            "update_every_steps": self.update_every_steps,
            "num_updates": self.num_updates,
            "shadow": OrderedDict((k, v.detach().cpu()) for k, v in self.shadow.items()),
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        if payload.get("schema") != "solar_video.ema.v1":
            raise ValueError(f"unsupported EMA checkpoint schema: {payload.get('schema')!r}")
        shadow_in = payload["shadow"]
        if set(shadow_in) != set(self.shadow):
            raise ValueError("EMA shadow parameter keys differ from live parameters")
        with torch.no_grad():
            for key, target in self.shadow.items():
                target.copy_(shadow_in[key].to(device=target.device, dtype=torch.float32))
        self.num_updates = int(payload.get("num_updates", 1))


__all__ = ["ShardedEMA"]
