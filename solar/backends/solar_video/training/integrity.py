"""Checkpoint integrity, coordinated failures and per-process random state."""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from solar.errors import CheckpointError


def rank_world() -> tuple[int, int]:
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def coordinated(fn: Callable[[], Any], phase: str) -> list[Any]:
    """Exchange only small receipts. No rank enters the next collective on local failure."""
    rank, world = rank_world()
    try:
        local = (None, fn())
    except Exception as exc:
        if world == 1:
            raise
        local = (f"rank {rank} {type(exc).__name__}: {exc}", None)
    if world == 1:
        return [local[1]]
    replies: list[Any] = [None] * world
    dist.all_gather_object(replies, local)
    for error, _ in replies:
        if error:
            raise RuntimeError(f"{phase} failed on {error}")
    return [value for _, value in replies]


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def atomic_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


def training_contract(config: Mapping[str, Any]) -> dict[str, Any]:
    """Exclude only output, validation, initialization and save cadence from training identity."""
    train = dict(config["train"])
    horizon = train.pop("max_steps")
    identity = dict(
        model=config["model"],
        data=config["data"],
        distributed=config["distributed"],
        train=train,
        ema=config["checkpoint"]["ema"],
    )
    return {
        "max_steps": horizon,
        "sha256": hashlib.sha256(
            json.dumps(identity, sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
    }


def capture_rng() -> dict[str, Any]:
    algorithm, keys, pos, gaussian, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(algorithm, keys.tolist(), pos, gaussian, cached),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    )


def restore_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    algorithm, keys, pos, gaussian, cached = state["numpy"]
    np.random.set_state((algorithm, np.array(keys, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state["torch"])
    if (state["cuda"] is not None) != torch.cuda.is_available():
        raise CheckpointError("RNG device type changed on resume")
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def verify_optimizer(payload: Mapping[str, Any], step: int, *, require_scheduler: bool) -> None:
    if payload.get("step") != step:
        raise CheckpointError("Optimizer checkpoint step mismatch")
    if require_scheduler and payload.get("scheduler", {}).get("last_epoch") != step:
        raise CheckpointError("Scheduler step mismatch")
    opt = payload["optimizer"]
    states = opt["state"]
    ids = [pid for group in opt["param_groups"] for pid in group["params"]]
    if not ids or len(ids) != len(set(ids)) or not set(states).issubset(ids):
        raise CheckpointError("Invalid optimizer parameter groups")
    if not states and payload.get("local_numel", 1):
        raise CheckpointError("Optimizer state is empty")
    if require_scheduler and payload["scheduler"].get("_last_lr") != [
        group["lr"] for group in opt["param_groups"]
    ]:
        raise CheckpointError("Optimizer and scheduler learning rates disagree")
    for state in states.values():
        if not 0 < int(state["step"]) <= step:
            raise CheckpointError("Optimizer parameter step outside the checkpoint range")
        if "master" in state:
            for name in ("master", "exp_avg", "exp_avg_sq"):
                if state[name].dtype != torch.float32 or state[name].shape != state["master"].shape:
                    raise CheckpointError("Invalid FP32 AdamW state")
