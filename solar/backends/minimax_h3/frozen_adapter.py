"""Freeze a verified Stage1 LoRA before a fresh Event or Memory LoRA.

Merge B @ A * alpha/rank as in PEFT LoraLayer.merge. The optional training
assistant remains a separate frozen branch and is disabled during sampling.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from solar.checkpoint.store import verify_checkpoint_component
from solar.errors import BackendContractError, ConfigurationError


def frozen_adapter_profile(model: Mapping[str, Any]) -> dict[str, Any] | None:
    spec = model.get("frozen_adapter")
    return (
        None
        if spec is None
        else {k: spec[k] for k in ("stage", "weight_source", "manifest_digest")}
    )


def validate_frozen_adapter_config(config: Mapping[str, Any]) -> None:
    spec = config["model"].get("frozen_adapter")
    if spec is None:
        return
    from .event_config import event_enabled
    from .memory_config import memory_enabled

    if (
        not isinstance(spec, Mapping)
        or set(spec) != {"path", "stage", "weight_source", "manifest_digest"}
        or not isinstance(spec.get("path"), str)
        or not spec["path"].strip()
        or spec.get("stage") != "stage1"
        or spec.get("weight_source") not in {"live", "ema"}
        or re.fullmatch(r"[0-9a-f]{64}", str(spec.get("manifest_digest", ""))) is None
        or not (event_enabled(config) or memory_enabled(config))
        or config.get("checkpoint", {}).get("initialization") is not None
    ):
        raise ConfigurationError(
            "frozen_adapter requires a pinned Stage1 source for fresh Event/Memory LoRA, "
            "without checkpoint.initialization"
        )


def _source_values(*, config: Mapping[str, Any]) -> Mapping[str, Any]:
    import torch

    from .artifacts import _encoder_profile, h3_encoder_contract
    from .audio import (
        CAMERA_AUDIO_VERSION,
        audio_checkpoint_config,
        audio_enabled,
        require_audio_profile,
    )
    from .runtime import _base_model_profile
    from .weights import canonical_lora_key

    spec = config["model"]["frozen_adapter"]
    component = "ema.pt" if spec["weight_source"] == "ema" else "adapter.pt"
    saved = verify_checkpoint_component(spec["path"], component)
    if saved.manifest_digest != spec["manifest_digest"]:
        raise BackendContractError("frozen Stage1 manifest differs from its configured pin")
    c = saved.contract
    extra = c.extras
    audio = audio_enabled(config)
    # Merging LoRA weights does not transfer the parent's attention mask.
    source_windows = (6, 9) if audio and c.objective == "flow_matching" else (6,)
    if (
        c.family != "minimax_h3"
        or c.stage != "stage1"
        or c.causal_mode != "teacher_forcing"
        or c.objective not in {"flow_matching", "anyflow_forward_map"}
        or c.objective_variant
        != ("v1_5" if c.objective == "anyflow_forward_map" else "data_ward_velocity")
        or c.data_generation != (CAMERA_AUDIO_VERSION if audio else "h3.158f.v1")
        or c.camera_translation_transform
        != str(config["model"].get("camera_translation_transform", "logd4"))
        or c.parameterization != "peft-lora-r384-alpha384"
        or extra.get("event") is not None
        or extra.get("memory") is not None
        or extra.get("window_chunks") not in source_windows
        or any(
            extra.get(k) != v
            for k, v in {
                "chunk_latents": 5,
                "target_latents": 45,
                "rollout_latents": 50,
                "student_rope_mode": "native_absolute",
            }.items()
        )
    ):
        raise BackendContractError(
            "frozen source must be a compatible Stage1 checkpoint without Event or Memory"
        )
    if audio:
        require_audio_profile(extra.get("encoder_profile", {}))
        source_config = {**config, "train": {**config["train"], "objective": c.objective}}
        if extra.get("audio") != audio_checkpoint_config(source_config):
            raise BackendContractError("frozen source audio objective differs")
    elif (
        c.objective != "anyflow_forward_map"
        or extra.get("audio") is not None
        or extra.get("encoder_profile")
        not in [
            _encoder_profile(h3_encoder_contract(encoder_identity=identity).as_dict())
            for identity in ("official-minimax-h3", "official-minimax-h3-codec")
        ]
    ):
        raise BackendContractError(
            "frozen video source requires the v1 TF-AnyFlow encoder contract"
        )
    expected = _base_model_profile(
        {k: v for k, v in config["model"].items() if k != "frozen_adapter"}
    )
    actual = extra.get("base_model", {}).get("profile")
    if actual is None and not audio:
        # Released v1 weights predate base receipts and use the official H3 transformer.
        actual = _base_model_profile({})
    actual = actual or {}
    # The assistant is training-only; its presence never changes the saved task LoRA's base.
    if {k: v for k, v in actual.items() if k != "training_assistant"} != {
        k: v for k, v in expected.items() if k != "training_assistant"
    }:
        raise BackendContractError("frozen source base model identity differs")
    payload = torch.load(saved.path / component, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(payload, Mapping):
        raise BackendContractError("frozen source has no adapter state")
    if spec["weight_source"] == "ema" and payload.get("schema") != "solarwm.minimax-h3-ema.v1":
        raise BackendContractError("frozen source has no compatible EMA")
    values = payload.get("shadow" if spec["weight_source"] == "ema" else "state")
    if not isinstance(values, Mapping):
        raise BackendContractError("frozen source has no adapter tensors")
    normalized = {canonical_lora_key(k): v for k, v in values.items()}
    if len(normalized) != len(values):
        raise BackendContractError("frozen source has duplicate normalized LoRA keys")
    return normalized


def merge_frozen_adapter(*, model: Any, config: Mapping[str, Any]) -> None:
    if config["model"].get("frozen_adapter") is None:
        return
    import torch

    from .lora import discover_h3_lora_targets

    if getattr(model, "_frozen_stage1_merged", False):
        raise BackendContractError("Stage1 adapter is already merged")
    values = _source_values(config=config)
    targets = discover_h3_lora_targets(model)
    expected = {f"base_model.model.{name}.lora_{side}.weight" for name in targets for side in "AB"}
    if set(values) != expected:
        raise BackendContractError("frozen source must contain exactly the Stage1 LoRA pairs")
    modules = dict(model.named_modules())
    pairs = []
    for name in targets:
        target = modules[name]
        a, b = (values[f"base_model.model.{name}.lora_{side}.weight"] for side in "AB")
        if (
            not all(torch.is_tensor(v) for v in (a, b))
            or a.shape != (384, target.in_features)
            or b.shape != (target.out_features, 384)
            or any(
                v.dtype not in {torch.float32, torch.bfloat16} or not bool(torch.isfinite(v).all())
                for v in (a, b)
            )
        ):
            raise BackendContractError(f"frozen source tensor shape/dtype/value differs: {name}")
        pairs.append((target.weight, a, b))
    with torch.no_grad():
        for weight, a, b in pairs:
            # alpha == rank == 384; compute the update in FP32 before the base cast.
            update = b.to(device=weight.device, dtype=torch.float32) @ a.to(
                device=weight.device, dtype=torch.float32
            )
            merged = (weight.float() + update).to(weight.dtype)
            if not bool(torch.isfinite(merged).all()):
                raise BackendContractError("frozen Stage1 merge produced nonfinite weights")
            weight.copy_(merged)
    model.requires_grad_(False)
    model._frozen_stage1_merged = True
