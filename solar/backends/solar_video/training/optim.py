"""FP32-master AdamW optimizer and cosine/warmup learning-rate schedule for BF16 LoRA."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch.optim import Optimizer

_SPEEDUP_ON = os.environ.get("SOLAR_VIDEO_SPEEDUP", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
_FOREACH_ADAMW = _SPEEDUP_ON and os.environ.get(
    "SOLAR_VIDEO_FOREACH_ADAMW", "1"
).strip().lower() not in {"0", "false", "no", "off"}

FOREACH_COUNTERS: dict[str, int] = {
    "foreach_buckets": 0,
    "foreach_tensors": 0,
    "single_tensors": 0,
}


def configure_foreach_adamw(*, enabled: bool) -> None:
    """Enable or disable grouped ``torch._foreach_*`` multi-tensor updates in-process."""

    global _FOREACH_ADAMW
    _FOREACH_ADAMW = bool(enabled)


def _step_single_tensor(
    param: torch.nn.Parameter,
    grad_raw: torch.Tensor,
    master: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    *,
    step_t: int,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    wd: float,
) -> None:
    grad = grad_raw.float()
    if wd != 0.0:
        master.mul_(1.0 - lr * wd)

    exp_avg.lerp_(grad, 1.0 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

    bias_correction1 = 1.0 - beta1**step_t
    bias_correction2 = 1.0 - beta2**step_t
    step_size = lr / bias_correction1
    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)

    master.addcdiv_(exp_avg, denom, value=-step_size)
    param.copy_(master.to(dtype=param.dtype))


class FP32MasterAdamW(Optimizer):
    """AdamW maintaining FP32 master weights and moments over BF16 trainable parameters."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        *,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        foreach: bool | None = None,
    ) -> None:
        if lr < 0.0 or eps <= 0.0 or weight_decay < 0.0:
            raise ValueError("invalid FP32MasterAdamW hyperparameters")
        self._explicit_foreach = foreach
        defaults = {
            "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
        }
        super().__init__(list(params), defaults)

    def _use_foreach(self) -> bool:
        if self._explicit_foreach is not None:
            return bool(self._explicit_foreach)
        return bool(_FOREACH_ADAMW)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        use_foreach = self._use_foreach()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])

            buckets: dict[
                tuple[torch.device, torch.dtype, torch.dtype, int],
                list[
                    tuple[
                        torch.nn.Parameter,
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor,
                    ]
                ],
            ] = {}

            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.is_sparse:
                    raise RuntimeError("FP32MasterAdamW does not support sparse gradients")
                grad_raw = param.grad.detach()
                state = self.state[param]
                if len(state) == 0:
                    state["step"] = 0
                    state["master"] = param.detach().float().clone()
                    state["exp_avg"] = torch.zeros_like(state["master"])
                    state["exp_avg_sq"] = torch.zeros_like(state["master"])

                state["step"] = int(state["step"]) + 1
                step_t = int(state["step"])
                master: torch.Tensor = state["master"]
                exp_avg: torch.Tensor = state["exp_avg"]
                exp_avg_sq: torch.Tensor = state["exp_avg_sq"]

                if not use_foreach:
                    FOREACH_COUNTERS["single_tensors"] += 1
                    _step_single_tensor(
                        param,
                        grad_raw,
                        master,
                        exp_avg,
                        exp_avg_sq,
                        step_t=step_t,
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        wd=wd,
                    )
                else:
                    bucket_key = (param.device, param.dtype, grad_raw.dtype, step_t)
                    buckets.setdefault(bucket_key, []).append(
                        (param, grad_raw, master, exp_avg, exp_avg_sq)
                    )

            if not use_foreach:
                continue

            for (_dev, _p_dt, g_dt, step_t), entries in buckets.items():
                if len(entries) <= 1 or any(
                    m.device != p.device
                    or m.dtype != torch.float32
                    or ea.dtype != torch.float32
                    or eas.dtype != torch.float32
                    for p, _g, m, ea, eas in entries
                ):
                    for p, g_raw, m, ea, eas in entries:
                        FOREACH_COUNTERS["single_tensors"] += 1
                        _step_single_tensor(
                            p,
                            g_raw,
                            m,
                            ea,
                            eas,
                            step_t=step_t,
                            lr=lr,
                            beta1=beta1,
                            beta2=beta2,
                            eps=eps,
                            wd=wd,
                        )
                    continue

                params_b = [e[0] for e in entries]
                grads_b = [e[1] for e in entries]
                masters_b = [e[2] for e in entries]
                exp_avgs_b = [e[3] for e in entries]
                exp_avg_sqs_b = [e[4] for e in entries]

                if g_dt == torch.float32:
                    grads_fp32 = grads_b
                else:
                    grads_fp32 = [torch.empty_like(m) for m in masters_b]
                    torch._foreach_copy_(grads_fp32, grads_b)

                if wd != 0.0:
                    torch._foreach_mul_(masters_b, 1.0 - lr * wd)

                torch._foreach_lerp_(exp_avgs_b, grads_fp32, 1.0 - beta1)
                torch._foreach_mul_(exp_avg_sqs_b, beta2)
                torch._foreach_addcmul_(exp_avg_sqs_b, grads_fp32, grads_fp32, value=1.0 - beta2)

                bias_correction1 = 1.0 - beta1**step_t
                bias_correction2 = 1.0 - beta2**step_t
                step_size = lr / bias_correction1

                denoms = torch._foreach_sqrt(exp_avg_sqs_b)
                torch._foreach_div_(denoms, math.sqrt(bias_correction2))
                torch._foreach_add_(denoms, eps)

                torch._foreach_addcdiv_(masters_b, exp_avgs_b, denoms, value=-step_size)
                torch._foreach_copy_(params_b, masters_b)

                FOREACH_COUNTERS["foreach_buckets"] += 1
                FOREACH_COUNTERS["foreach_tensors"] += len(entries)

        return loss

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        raw_state = state_dict.get("state", {})
        saved_groups = state_dict.get("param_groups", [])
        saved_ids = [pid for g in saved_groups for pid in g.get("params", [])]
        live_params = [p for g in self.param_groups for p in g["params"]]
        fp32_snapshots: dict[torch.nn.Parameter, dict[str, torch.Tensor]] = {}
        if isinstance(raw_state, Mapping) and len(saved_ids) == len(live_params):
            for pid, param in zip(saved_ids, live_params, strict=True):
                entry = raw_state.get(pid) if pid in raw_state else raw_state.get(str(pid))
                if isinstance(entry, Mapping):
                    fp32_snapshots[param] = {
                        key: (
                            entry[key].detach().to(device=param.device, dtype=torch.float32).clone()
                        )
                        for key in ("master", "exp_avg", "exp_avg_sq")
                        if key in entry and torch.is_tensor(entry[key])
                    }
        super().load_state_dict(dict(state_dict))
        for group in self.param_groups:
            for param in group["params"]:
                state = self.state.get(param)
                if not state:
                    continue
                snap = fp32_snapshots.get(param, {})
                for key in ("master", "exp_avg", "exp_avg_sq"):
                    if key in snap:
                        state[key] = snap[key]
                    elif key in state and torch.is_tensor(state[key]):
                        state[key] = state[key].to(device=param.device, dtype=torch.float32)


def build_optimizer_and_scheduler(
    parameters: Iterable[torch.nn.Parameter],
    opt_cfg: Mapping[str, Any],
    *,
    max_steps: int,
) -> tuple[FP32MasterAdamW, torch.optim.lr_scheduler.LambdaLR]:
    """Build ``FP32MasterAdamW`` and linear-warmup + cosine decay LR scheduler."""

    lr = float(opt_cfg["learning_rate"])
    betas_raw = opt_cfg.get("betas", [0.9, 0.95])
    betas = (float(betas_raw[0]), float(betas_raw[1]))
    eps = float(opt_cfg.get("epsilon", 1e-8))
    wd = float(opt_cfg.get("weight_decay", 0.01))
    warmup_steps = int(opt_cfg.get("warmup_steps", 0))
    min_lr_ratio = float(opt_cfg.get("min_lr_ratio", 0.1))

    optimizer = FP32MasterAdamW(
        parameters,
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=wd,
    )

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-8, float(step + 1) / float(warmup_steps))
        if max_steps <= warmup_steps or min_lr_ratio >= 1.0:
            return 1.0
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(max_steps - warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    return optimizer, scheduler


__all__ = [
    "FOREACH_COUNTERS",
    "FP32MasterAdamW",
    "build_optimizer_and_scheduler",
    "configure_foreach_adamw",
]
