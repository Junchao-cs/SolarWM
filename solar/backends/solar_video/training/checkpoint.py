"""Transactional H3 training checkpoints and explicit weight-only initialization."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from solar.backends.solar_video.modeling.lora import LoRARuntime, canonical_lora_key
from solar.errors import CheckpointError

from .full import FullWeights
from .integrity import (
    atomic_bytes,
    capture_rng,
    coordinated,
    digest,
    rank_world,
    restore_rng,
    verify_optimizer,
)

MANIFEST_FILE = "checkpoint-manifest.json"
COMPLETE_FILE = "COMPLETE.json"
Weights = LoRARuntime | FullWeights


def _json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def _name(component: str, full: bool, rank: int) -> str:
    return f"{component}-rank{rank:05d}.pt" if full else f"{component}.pt"


def save_checkpoint(
    output_dir: str | Path,
    *,
    step: int,
    stage: str,
    causal_mode: str,
    objective: str,
    lora: Weights,
    ema: Any | None = None,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    stream_state: Mapping[str, Any] | None = None,
    extra_state: Mapping[str, Any] | None = None,
    save_optimizer: bool = True,
    contract: Mapping[str, Any] | None = None,
    sp_size: int = 1,
) -> Path:
    """All ranks participate. Publish one immutable directory after all writers finish."""
    from safetensors.torch import save_file

    rank, world = rank_world()
    full = isinstance(lora, FullWeights)
    if step <= 0 or sp_size < 1 or world % sp_size:
        raise CheckpointError("Invalid checkpoint step or parallel topology")
    final = Path(output_dir) / "checkpoints" / f"step-{step:07d}"

    def prepare():
        if rank:
            return None
        final.parent.mkdir(parents=True, exist_ok=True)
        if final.exists():
            # The low-level stream API permits callers to pre-stage DP cursors.
            if contract is not None or any(
                not f.match("stream_state_dp*.json") for f in final.iterdir()
            ):
                raise CheckpointError(f"Refusing to replace checkpoint {final}")
            return str(final)
        return tempfile.mkdtemp(dir=final.parent, prefix=f".{final.name}.")

    folder = Path(coordinated(prepare, "checkpoint prepare")[0])

    def write():
        names = []

        def save(name, obj):
            torch.save(obj, folder / name)
            names.append(name)

        save(f"rng-rank{rank:05d}.pt", capture_rng())
        if stream_state is not None and rank % sp_size == 0:
            data = _json(dict(stream_state))
            if contract is not None:
                name = f"stream_state_dp{rank // sp_size:02d}.json"
                atomic_bytes(folder / name, data)
                names.append(name)
            if not rank:
                atomic_bytes(folder / "stream_state.json", data)
                names.append("stream_state.json")
                if contract is None:
                    names.extend(p.name for p in folder.glob("stream_state_dp*.json"))
        if full:
            save(_name("model", True, rank), lora.state_dict())
        elif rank == 0:
            state = lora.state_dict()
            save("adapter.pt", {"schema": "solar_video.adapter.v1", "student_lora": state})
            save_file(dict(state), str(folder / "adapter_model.safetensors"))
            names.append("adapter_model.safetensors")
        if full or rank == 0:
            if ema is not None:
                payload = ema.state_dict()
                save(_name("ema", full, rank), payload)
                if not full:
                    weights = {k: v.to(torch.bfloat16) for k, v in payload["shadow"].items()}
                    save_file(weights, str(folder / "ema_adapter_model.safetensors"))
                    names.append("ema_adapter_model.safetensors")
            if save_optimizer and optimizer is not None:
                state = {
                    "step": step,
                    "optimizer": optimizer.state_dict(),
                    "local_numel": sum(p.numel() for p in lora.parameters),
                }
                if scheduler is not None:
                    state["scheduler"] = scheduler.state_dict()
                verify_optimizer(state, step, require_scheduler=scheduler is not None)
                save(_name("optimizer", full, rank), state)
        return {
            n: {"bytes": (folder / n).stat().st_size, "sha256": digest(folder / n)} for n in names
        }

    files = {k: v for receipt in coordinated(write, "checkpoint write") for k, v in receipt.items()}

    def publish():
        if rank:
            return
        manifest = dict(
            schema="solar_video.checkpoint.v2",
            step=step,
            contract=dict(
                family="solar_video",
                stage=stage,
                causal_mode=causal_mode,
                objective=objective,
                weights=lora.metadata(),
                world_size=world,
                sp_size=sp_size,
                training=contract,
            ),
            components=sorted(files),
            files=files,
            extra_state=dict(extra_state or {}),
        )
        for name, entry in files.items():
            if (folder / name).stat().st_size != entry["bytes"]:
                raise CheckpointError(f"Incomplete checkpoint component {name}")
        data = _json(manifest)
        atomic_bytes(folder / MANIFEST_FILE, data)
        atomic_bytes(
            folder / COMPLETE_FILE,
            _json(dict(step=step, manifest_sha256=hashlib.sha256(data).hexdigest())),
        )
        if folder != final:
            folder.rename(final)

    coordinated(publish, "checkpoint publish")
    return final


def _verify(
    folder: Path,
    *,
    weights: Weights,
    contract: Mapping[str, Any] | None = None,
    init_stage: str | None = None,
) -> dict[str, Any]:
    rank, world = rank_world()
    try:
        data = (folder / MANIFEST_FILE).read_bytes()
        marker = json.loads((folder / COMPLETE_FILE).read_bytes())
        meta = json.loads(data)
        if meta["schema"] != "solar_video.checkpoint.v2":
            raise CheckpointError(
                "Strict resume requires v2. Use initialization for legacy weights"
            )
        if marker["manifest_sha256"] != hashlib.sha256(data).hexdigest():
            raise CheckpointError("Checkpoint manifest digest mismatch")
        step = meta["step"]
        if (
            type(step) is not int
            or step < 1
            or marker["step"] != step
            or folder.name != f"step-{step:07d}"
        ):
            raise CheckpointError("Checkpoint step disagrees with marker or directory")
        saved = meta["contract"]
        if saved["world_size"] != world or saved["weights"] != weights.metadata():
            raise CheckpointError("Checkpoint topology or model layout mismatch")
        if init_stage is not None and init_stage != saved["stage"]:
            raise CheckpointError("Full weight initialization stage mismatch")
        if contract is not None:
            old = saved["training"]
            if not old or old["sha256"] != contract["sha256"]:
                raise CheckpointError("Training contract changed on resume")
            if old["max_steps"] != contract["max_steps"] and not (
                step == old["max_steps"] and step < contract["max_steps"]
            ):
                raise CheckpointError("Cannot change an unfinished learning-rate schedule")
        if sorted(meta["files"]) != meta["components"]:
            raise CheckpointError("Checkpoint inventory mismatch")
        for i, name in enumerate(meta["components"]):
            if Path(name).name != name:
                raise CheckpointError("Invalid checkpoint component name")
            f = folder / name
            entry = meta["files"][name]
            if not f.is_file() or f.stat().st_size != entry["bytes"]:
                raise CheckpointError(f"Missing or truncated checkpoint component {name}")
            if i % world == rank and digest(f) != entry["sha256"]:
                raise CheckpointError(f"Digest mismatch for checkpoint component {name}")
        return meta
    except (OSError, TypeError, ValueError, KeyError) as error:
        raise CheckpointError(f"Invalid checkpoint in {folder}: {error}") from error


def _load(folder: Path, meta: Mapping[str, Any], name: str) -> Any:
    if name not in meta["files"]:
        raise CheckpointError(f"Checkpoint does not contain required {name}")
    return torch.load(folder / name, map_location="cpu", weights_only=True)


def initialize_full(spec: Mapping[str, Any], weights: FullWeights, ema: Any = None) -> None:
    """Import a local full-model shard, leaving optimizer, cursor and RNG fresh."""
    rank, _ = rank_world()

    def read():
        folder = resolve_checkpoint_dir(spec["path"])
        meta = _verify(folder, weights=weights, init_stage=spec["stage"])
        shadow = spec["weight_source"] == "ema"
        state = _load(folder, meta, _name("ema" if shadow else "model", True, rank))
        tensors = state["shadow"] if shadow else state
        if ema is None:
            weights.load_state_dict(tensors)
        else:
            ema.load_state_dict(dict(schema="solar_video.ema.v1", shadow=tensors, num_updates=1))

    coordinated(read, "initialize full weights")


def resolve_checkpoint_dir(path: str | Path) -> Path:
    """Resolve a step directory or the most recent completed checkpoint in a run."""

    root = Path(path)
    if root.is_file():
        return root
    if (root / COMPLETE_FILE).is_file():
        return root
    ckpt_parent = root / "checkpoints" if (root / "checkpoints").is_dir() else root
    if ckpt_parent.is_dir():
        candidates = sorted(
            (p for p in ckpt_parent.glob("step-*") if p.is_dir() and (p / COMPLETE_FILE).is_file()),
            key=lambda p: p.name,
        )
        if candidates:
            return candidates[-1]
    raise CheckpointError(f"no completed checkpoint found at {root}")


def load_lora_weights_from_path(
    path: str | Path,
    *,
    weight_source: str = "ema",
    expected_stage: str | None = None,
    role: str = "student",
) -> dict[str, torch.Tensor]:
    """Load LoRA tensors (`live` or `ema`) from a checkpoint dir or `.safetensors`/`.pt` file."""

    resolved = resolve_checkpoint_dir(path)
    if resolved.is_file():
        if resolved.suffix == ".safetensors":
            from safetensors.torch import load_file

            return {
                canonical_lora_key(k): v for k, v in load_file(str(resolved), device="cpu").items()
            }
        payload = torch.load(resolved, map_location="cpu", weights_only=True)
        raw = payload.get("student_lora", payload.get("shadow", payload))
        return {canonical_lora_key(k): v for k, v in raw.items()}

    manifest_path = resolved / MANIFEST_FILE
    if expected_stage is not None and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        observed_stage = manifest.get("contract", {}).get("stage")
        if observed_stage != expected_stage:
            raise CheckpointError(
                f"checkpoint {resolved} has stage={observed_stage!r}, expected {expected_stage!r}"
            )

    if weight_source == "ema":
        if (resolved / "ema.pt").is_file():
            payload = torch.load(resolved / "ema.pt", map_location="cpu", weights_only=True)
            return {canonical_lora_key(k): v for k, v in payload["shadow"].items()}
        if (resolved / "ema_adapter_model.safetensors").is_file():
            from safetensors.torch import load_file

            return {
                canonical_lora_key(k): v
                for k, v in load_file(
                    str(resolved / "ema_adapter_model.safetensors"), device="cpu"
                ).items()
            }
        raise CheckpointError(f"checkpoint {resolved} has no EMA weights for weight_source='ema'")

    if (resolved / "adapter.pt").is_file():
        payload = torch.load(resolved / "adapter.pt", map_location="cpu", weights_only=True)
        return {canonical_lora_key(k): v for k, v in payload["student_lora"].items()}
    if (resolved / "adapter_model.safetensors").is_file():
        from safetensors.torch import load_file

        return {
            canonical_lora_key(k): v
            for k, v in load_file(str(resolved / "adapter_model.safetensors"), device="cpu").items()
        }
    raise CheckpointError(f"checkpoint {resolved} has no live adapter weights")


def initialize_role_from_spec(
    spec: Mapping[str, Any],
    lora: LoRARuntime,
    *,
    role: str = "student",
) -> Path:
    """Initialize ``lora`` weights from ``checkpoint.initialization.<role>``."""

    weights = load_lora_weights_from_path(
        spec["path"],
        weight_source=str(spec.get("weight_source", "ema")),
        expected_stage=spec.get("stage"),
        role=role,
    )
    lora.load_state_dict(weights)
    return resolve_checkpoint_dir(spec["path"])


def resume_full_checkpoint(
    path: str | Path,
    *,
    lora: Weights,
    ema: Any = None,
    optimizer: Any = None,
    scheduler: Any = None,
    stream: Any = None,
    dp_rank: int | None = None,
    contract: Mapping[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Restore only a verified same-layout checkpoint. Never fall back to another DP cursor."""
    rank, _ = rank_world()
    full = isinstance(lora, FullWeights)
    folder = Path(
        coordinated(
            lambda: str(resolve_checkpoint_dir(path)) if not rank else None, "resolve checkpoint"
        )[0]
    )
    # Do not broadcast the potentially large inventory or optimizer payloads.
    meta: dict[str, Any] = {}

    def verify():
        meta.update(_verify(folder, weights=lora, contract=contract))
        required = [f"rng-rank{rank:05d}.pt", _name("model", True, rank) if full else "adapter.pt"]
        if optimizer is not None:
            required.append(_name("optimizer", full, rank))
        if ema is not None:
            required.append(_name("ema", full, rank))
        if stream is not None:
            required.append(
                f"stream_state_dp{dp_rank:02d}.json" if dp_rank is not None else "stream_state.json"
            )
        missing = set(required) - meta["files"].keys()
        if missing:
            raise CheckpointError(f"Missing required components {sorted(missing)}")

    coordinated(verify, "checkpoint preflight")
    step = meta["step"]

    def restore():
        if full:
            lora.load_state_dict(_load(folder, meta, _name("model", True, rank)))
        else:
            lora.load_state_dict(_load(folder, meta, "adapter.pt")["student_lora"], broadcast=False)
        if ema is not None:
            ema.load_state_dict(_load(folder, meta, _name("ema", full, rank)))
        if optimizer is not None:
            payload = _load(folder, meta, _name("optimizer", full, rank))
            verify_optimizer(payload, step, require_scheduler=scheduler is not None)
            if payload["local_numel"] != sum(p.numel() for p in lora.parameters):
                raise CheckpointError("Optimizer shard layout changed")
            optimizer.load_state_dict(payload["optimizer"])
            if scheduler is not None:
                scheduler.load_state_dict(payload["scheduler"])
        if stream is not None:
            name = (
                f"stream_state_dp{dp_rank:02d}.json" if dp_rank is not None else "stream_state.json"
            )
            if name not in meta["files"]:
                raise CheckpointError(f"Missing required data cursor {name}")
            state = json.loads((folder / name).read_bytes())
            if dp_rank is not None and state.get("dp_rank", dp_rank) != dp_rank:
                raise CheckpointError("Data cursor belongs to another DP replica")
            stream.load_state_dict(state)
        restore_rng(_load(folder, meta, f"rng-rank{rank:05d}.pt"))

    coordinated(restore, "checkpoint restore")
    return step, dict(meta.get("extra_state") or {})


__all__ = [
    "COMPLETE_FILE",
    "MANIFEST_FILE",
    "initialize_role_from_spec",
    "load_lora_weights_from_path",
    "resolve_checkpoint_dir",
    "resume_full_checkpoint",
    "save_checkpoint",
]
