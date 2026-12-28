"""Atomic transactional checkpoints, stage-to-stage LoRA initialization, and exact resume."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from solar.backends.solar_video.modeling.lora import LoRARuntime, canonical_lora_key
from solar.errors import CheckpointError

MANIFEST_FILE = "checkpoint-manifest.json"
COMPLETE_FILE = "COMPLETE.json"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def save_checkpoint(
    output_dir: str | Path,
    *,
    step: int,
    stage: str,
    causal_mode: str,
    objective: str,
    lora: LoRARuntime,
    ema: Any | None = None,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    stream_state: Mapping[str, Any] | None = None,
    extra_state: Mapping[str, Any] | None = None,
    save_optimizer: bool = True,
) -> Path:
    """Atomically commit a step checkpoint with manifest and `.safetensors` LoRA export."""

    from safetensors.torch import save_file

    ckpt_dir = Path(output_dir) / "checkpoints" / f"step-{step:07d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    components: list[str] = []
    live_state = lora.state_dict()
    torch.save(
        {"schema": "solar_video.adapter.v1", "student_lora": live_state}, ckpt_dir / "adapter.pt"
    )
    components.append("adapter.pt")

    # Also export portable safetensors adapter weights for direct diffusers/PEFT loading:
    save_file(dict(live_state), str(ckpt_dir / "adapter_model.safetensors"))
    components.append("adapter_model.safetensors")

    if ema is not None:
        ema_payload = ema.state_dict()
        torch.save(ema_payload, ckpt_dir / "ema.pt")
        components.append("ema.pt")
        ema_bf16 = {k: v.to(torch.bfloat16) for k, v in ema_payload["shadow"].items()}
        save_file(ema_bf16, str(ckpt_dir / "ema_adapter_model.safetensors"))
        components.append("ema_adapter_model.safetensors")

    if save_optimizer and optimizer is not None:
        opt_payload: dict[str, Any] = {"optimizer": optimizer.state_dict()}
        if scheduler is not None:
            opt_payload["scheduler"] = scheduler.state_dict()
        torch.save(opt_payload, ckpt_dir / "optimizer.pt")
        components.append("optimizer.pt")

    if stream_state is not None:
        _atomic_write_bytes(
            ckpt_dir / "stream_state.json",
            (json.dumps(dict(stream_state), indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
        components.append("stream_state.json")
    for dp_sf in sorted(ckpt_dir.glob("stream_state_dp*.json")):
        if dp_sf.name not in components:
            components.append(dp_sf.name)

    manifest = {
        "schema": "solar_video.checkpoint.v1",
        "step": int(step),
        "contract": {
            "family": "solar_video",
            "stage": stage,
            "causal_mode": causal_mode,
            "objective": objective,
            "lora": lora.metadata(),
        },
        "components": sorted(components),
        "extra_state": dict(extra_state or {}),
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(ckpt_dir / MANIFEST_FILE, manifest_bytes)
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    complete = {"step": int(step), "manifest_sha256": digest}
    _atomic_write_bytes(
        ckpt_dir / COMPLETE_FILE,
        (json.dumps(complete, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return ckpt_dir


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
            (p for p in ckpt_parent.iterdir() if p.is_dir() and (p / COMPLETE_FILE).is_file()),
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
    lora: LoRARuntime,
    ema: Any | None = None,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    stream: Any | None = None,
    dp_rank: int | None = None,
) -> tuple[int, dict[str, Any]]:
    """Restore full training state (step, live/EMA LoRA, optimizer, scheduler, stream)."""

    ckpt_dir = resolve_checkpoint_dir(path)
    manifest = json.loads((ckpt_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    step = int(manifest["step"])

    lora.load_state_dict(load_lora_weights_from_path(ckpt_dir, weight_source="live"))
    if ema is not None and (ckpt_dir / "ema.pt").is_file():
        ema.load_state_dict(torch.load(ckpt_dir / "ema.pt", map_location="cpu", weights_only=True))
    if optimizer is not None and (ckpt_dir / "optimizer.pt").is_file():
        opt_state = torch.load(ckpt_dir / "optimizer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(opt_state["optimizer"])
        if scheduler is not None and "scheduler" in opt_state:
            scheduler.load_state_dict(opt_state["scheduler"])
    if stream is not None:
        dp_sf = (
            ckpt_dir / f"stream_state_dp{int(dp_rank):02d}.json" if dp_rank is not None else None
        )
        if dp_sf is not None and dp_sf.is_file():
            stream.load_state_dict(json.loads(dp_sf.read_text(encoding="utf-8")))
        elif (ckpt_dir / "stream_state.json").is_file():
            stream.load_state_dict(
                json.loads((ckpt_dir / "stream_state.json").read_text(encoding="utf-8"))
            )
    return step, dict(manifest.get("extra_state") or {})


__all__ = [
    "COMPLETE_FILE",
    "MANIFEST_FILE",
    "initialize_role_from_spec",
    "load_lora_weights_from_path",
    "resolve_checkpoint_dir",
    "resume_full_checkpoint",
    "save_checkpoint",
]
