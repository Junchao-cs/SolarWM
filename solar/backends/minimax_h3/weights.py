"""Weights-only transitions between published H3 stages.

Supports SolarWM checkpoints and PEFT safetensors sidecars with a model.pt
configuration. Only wrapper/named-adapter prefixes are translated; optimizer,
RNG, scheduler, step and EMA history are never inherited here.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from solar.errors import BackendContractError

from .camera import is_valid_h3_camera_translation_transform


def canonical_lora_key(key: str) -> str:
    parts = (
        part
        for part in key.split(".")
        if part
        not in {
            "_fsdp_wrapped_module",
            "_checkpoint_wrapped_module",
        }
    )
    return (
        ".".join(parts)
        .replace(".lora_A.default.weight", ".lora_A.weight")
        .replace(".lora_B.default.weight", ".lora_B.weight")
    )


def load_initial_weights(
    spec: Mapping[str, Any],
    lora: Any,
    *,
    expected_camera_translation_transform: str = "logd4",
) -> str:
    """Validate the stage/camera/geometry contract before copying any tensor."""
    import torch

    root = Path(str(spec["path"]))
    if root.is_file():
        root = root.parent
    stage = str(spec["stage"])
    source = str(spec["weight_source"])
    allow_transform_change = bool(spec.get("allow_camera_translation_transform_change", False))
    if stage not in {"stage0p5", "stage1", "stage1p5", "stage2"} or source not in {"live", "ema"}:
        raise BackendContractError("unsupported H3 initialization stage or weight source")
    if not (root / "COMPLETE.json").is_file():
        raise BackendContractError(f"H3 initialization checkpoint is incomplete: {root}")
    manifest_path = root / "checkpoint-manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        contract = manifest.get("contract", {})
        required = {
            "family": "minimax_h3",
            "stage": stage,
            "parameterization": "peft-lora-r384-alpha384",
        }
        if not allow_transform_change:
            required["camera_translation_transform"] = expected_camera_translation_transform
        elif not is_valid_h3_camera_translation_transform(
            contract.get("camera_translation_transform")
        ):
            raise BackendContractError("H3 initialization camera_translation_transform is invalid")
        profile = contract.get("extras", {}).get("encoder_profile", {})
        if any(contract.get(key) != value for key, value in required.items()) or (
            profile.get("pixel_frames"),
            profile.get("height"),
            profile.get("width"),
        ) != (158, 768, 1344):
            raise BackendContractError("H3 initialization stage/camera/encoder contract differs")
        if stage in {"stage1", "stage1p5", "stage2"}:
            actual_window = contract.get("extras", {}).get("window_chunks")
            allowed_windows = {6, 9} if stage in {"stage1", "stage1p5"} else {6}
            expected = {
                "chunk_latents": 5,
                "target_latents": 45 if stage in {"stage1", "stage1p5"} else 47,
                "rollout_latents": 50,
                "student_rope_mode": (
                    "native_absolute" if stage in {"stage1", "stage1p5"} else "sliding_local"
                ),
            }
            if actual_window not in allowed_windows or any(
                contract.get("extras", {}).get(key) != value for key, value in expected.items()
            ):
                raise BackendContractError("H3 initialization causal window/RoPE contract differs")
        if bool(spec.get("require_audio", False)) and stage == "stage2":
            profile = contract.get("extras", {}).get("training_profile", {})
            if profile.get("student_sink_video_latents", 0) != spec.get(
                "student_sink_video_latents", 0
            ):
                raise BackendContractError("H3 inference student sink differs from checkpoint")
            if profile.get("local_window_camera", False) != spec.get("local_window_camera", False):
                raise BackendContractError(
                    "H3 inference local_window_camera differs from checkpoint"
                )
            audio_meta = contract.get("extras", {}).get("audio")
            if (
                not isinstance(audio_meta, Mapping)
                or audio_meta.get("sampler") != "joint-sgf-raw-kv-sliding-local.v1"
            ):
                raise BackendContractError(
                    "H3 joint audio inference requires an audio Stage2 checkpoint"
                )
        component = "ema.pt" if source == "ema" else "adapter.pt"
        payload = torch.load(root / component, map_location="cpu", mmap=True, weights_only=True)
        if source == "ema":
            if payload is None or payload.get("schema") != "solarwm.minimax-h3-ema.v1":
                raise BackendContractError("H3 source checkpoint has no compatible EMA")
            values = payload["shadow"]
        else:
            values = payload["state"]
        step = int(manifest["step"])
    else:
        if spec.get("student_sink_video_latents", 0):
            raise BackendContractError("The W6 video sink requires a native Stage2 checkpoint")
        # PEFT sidecars use model.pt for the configuration contract.
        payload = torch.load(root / "model.pt", map_location="cpu", mmap=True, weights_only=True)
        contract = payload.get("config", {}).get("h3_runtime_contract", {})
        expected_stage = {
            "stage0p5": "stage0p5",
            "stage1": "stage1_tf",
            "stage1p5": "stage1p5_rf",
            "stage2": "stage2_sgf",
        }[stage]
        required = {
            "model_family": "minimax_h3",
            "stage": expected_stage,
            "pixel_frames": 158,
            "encoded_latents": 47,
            "target_latents": 45 if stage in {"stage1", "stage1p5"} else 47,
            "target_height": 768,
            "target_width": 1344,
            "video_timestep_shift": 12.0,
            "audio_timestep_shift": 3.0,
            "keyframe_noise_aug": 0.999,
        }
        if any(contract.get(key) != value for key, value in required.items()):
            raise BackendContractError("H3 PEFT checkpoint contract differs")
        camera = contract.get("camera_prope", {})
        ckpt_transform = camera.get("relative_translation_transform")
        if not is_valid_h3_camera_translation_transform(ckpt_transform) or (
            not allow_transform_change and ckpt_transform != expected_camera_translation_transform
        ):
            raise BackendContractError(
                "H3 PEFT checkpoint camera conditioning differs: "
                f"expected {expected_camera_translation_transform!r}, got {ckpt_transform!r}"
            )
        if stage == "stage1" and any(
            contract.get(key) != value
            for key, value in {
                "chunk_latents": 5,
                "window_chunks": 6,
                "flow_objective": "anyflow_forward_map",
            }.items()
        ):
            raise BackendContractError("H3 Stage1 initialization requires AnyFlow W6")
        step = int(payload.get("global_step", payload.get("step", -1)))
        del payload
        from safetensors.torch import load_file

        component = (
            "adapter_model_ema.safetensors" if source == "ema" else "adapter_model.safetensors"
        )
        values = load_file(str(root / component), device="cpu")
    translated = {canonical_lora_key(key): value for key, value in values.items()}
    expected = lora.parameter_by_key
    if len(translated) != len(values) or set(translated) != set(expected):
        raise BackendContractError("H3 initialization LoRA tensor keys differ")
    for key, parameter in expected.items():
        value = translated[key]
        if value.shape != parameter.shape or value.dtype not in {torch.float32, torch.bfloat16}:
            raise BackendContractError(f"H3 initialization tensor descriptor differs: {key}")
    with torch.no_grad():
        for key, parameter in expected.items():
            parameter.copy_(translated[key].to(device=parameter.device, dtype=parameter.dtype))
    return f"{stage}:{source}:step={step}"
