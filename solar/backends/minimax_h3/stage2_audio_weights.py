"""Verified task-LoRA transitions into joint Stage2, without a CFG assistant."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from solar.checkpoint import verify_checkpoint
from solar.errors import BackendContractError

from .audio import CAMERA_AUDIO_VERSION, audio_checkpoint_config, require_audio_profile
from .weights import load_initial_weights


def _numpy_safe_globals() -> list[Any]:
    import numpy as np

    reconstruct = getattr(getattr(np, "_core", np.core).multiarray, "_reconstruct", None)
    allow: list[Any] = [np.ndarray, np.dtype]
    if reconstruct is not None:
        allow.append(reconstruct)
    for scalar in (np.uint8, np.uint32, np.int32, np.int64, np.float32, np.float64):
        allow.append(type(np.dtype(scalar)))
    return allow


def _load_peft_joint_sgf_weights(
    *, config: Mapping[str, Any], role: str, spec: Mapping[str, Any], root: Path, lora: Any
) -> str:
    import torch

    from .weights import canonical_lora_key

    stage = str(spec["stage"])
    if config["train"].get("student_sink_video_latents", 0):
        raise BackendContractError("Use native Stage2 checkpoints for the W6 video sink")
    if stage != "stage2" or role not in {"student", "critic", "ema"}:
        raise BackendContractError(
            f"Stage2 PEFT initialization requires stage2 student/critic/ema, got {role}/{stage}"
        )
    if not (root / "COMPLETE.json").is_file() or not (root / "model.pt").is_file():
        raise BackendContractError(f"Stage2 {role} PEFT checkpoint is incomplete: {root}")
    complete = json.loads((root / "COMPLETE.json").read_text(encoding="utf-8"))
    if complete.get("status") not in {None, "complete"}:
        raise BackendContractError(f"Stage2 {role} PEFT checkpoint status is not complete: {root}")

    payload = torch.load(root / "model.pt", map_location="cpu", mmap=True, weights_only=True)
    contract = payload.get("config", {}).get("h3_runtime_contract", {})
    required = {
        "model_family": "minimax_h3",
        "stage": "stage2_sgf",
        "pixel_frames": 158,
        "encoded_latents": 47,
        "target_latents": 47,
        "target_height": 768,
        "target_width": 1344,
        "video_timestep_shift": 12.0,
        "audio_timestep_shift": 3.0,
        "keyframe_noise_aug": 0.999,
    }
    if any(contract.get(k) != v for k, v in required.items()):
        raise BackendContractError(f"Stage2 {role} PEFT runtime contract differs")
    expected_transform = str(config["model"].get("camera_translation_transform", "logd4"))
    if contract.get("camera_prope", {}).get("relative_translation_transform") != expected_transform:
        raise BackendContractError(
            f"Stage2 {role} PEFT checkpoint requires {expected_transform} camera conditioning"
        )
    unified_audio = contract.get("unified_audio", {})
    if (
        not isinstance(unified_audio, Mapping)
        or unified_audio.get("schema") != "h3.unified-audio-sgf.v1"
    ):
        raise BackendContractError(
            f"Stage2 {role} PEFT checkpoint lacks unified joint-audio contract"
        )
    step = int(payload.get("global_step", payload.get("step", complete.get("step", -1))))
    digest = str(complete.get("manifest_digest") or f"peft-step-{step}")
    del payload

    if role == "critic":
        critic_path = root / "critic.pt"
        if not critic_path.is_file():
            raise BackendContractError("Stage2 PEFT critic source has no critic.pt")
        with torch.serialization.safe_globals(_numpy_safe_globals()):
            critic_payload = torch.load(
                critic_path, map_location="cpu", mmap=True, weights_only=True
            )
        if critic_payload.get("schema") != "solarwm.h3-sgf-critic.v1":
            raise BackendContractError("Stage2 PEFT critic schema differs")
        translated = {canonical_lora_key(k): v for k, v in critic_payload["adapter"].items()}
        expected_map = lora.parameter_by_key
        if len(translated) != len(critic_payload["adapter"]) or set(translated) != set(
            expected_map
        ):
            raise BackendContractError("Stage2 PEFT critic initialization LoRA keys differ")
        with torch.no_grad():
            for k, param in expected_map.items():
                val = translated[k]
                if val.shape != param.shape:
                    raise BackendContractError(f"Stage2 PEFT critic shape differs: {k}")
                param.copy_(val.to(device=param.device, dtype=param.dtype))
        return f"stage2:critic_live:step={step}:manifest={digest}"

    init_kwargs = (
        {"expected_camera_translation_transform": expected_transform}
        if expected_transform != "logd4"
        else {}
    )
    return f"{load_initial_weights(spec, lora, **init_kwargs)}:manifest={digest}"


def load_joint_sgf_weights(*, config: Mapping[str, Any], role: str, lora: Any) -> str:
    from .artifacts import read_encoder_contract
    from .audio import audio_vae_identity
    from .long_stage2 import long_stage2_enabled
    from .runtime import _base_model_profile
    from .weights import canonical_lora_key

    long_on = long_stage2_enabled(config)
    allow_cond = bool(config.get("data", {}).get("long", {}).get("allow_condition_only", False))
    spec = config["checkpoint"]["initialization"][role]
    raw_root = Path(str(spec["path"]))
    if raw_root.is_file():
        raw_root = raw_root.parent
    if (
        long_on
        and (raw_root / "COMPLETE.json").is_file()
        and not (raw_root / "checkpoint-manifest.json").is_file()
    ):
        return _load_peft_joint_sgf_weights(
            config=config, role=role, spec=spec, root=raw_root, lora=lora
        )

    saved = verify_checkpoint(spec["path"])
    contract, extras = saved.contract, saved.contract.extras
    allowed_stages = (
        (
            {"stage1", "stage1p5", "stage2"}
            if role in {"student", "ema"}
            else {"stage0p5", "stage2"}
            if role == "critic"
            else {"stage0p5"}
        )
        if long_on
        else ({"stage1", "stage1p5"} if role == "student" else {"stage0p5"})
    )
    stage = str(spec["stage"])
    if stage == "stage2":
        saved_sink = extras.get("training_profile", {}).get("student_sink_video_latents", 0)
        if saved_sink != config["train"].get("student_sink_video_latents", 0):
            raise BackendContractError(f"Stage2 {role} student sink differs")
    objective = contract.objective
    expected_causal = {
        "stage0p5": "bidirectional",
        "stage1": "teacher_forcing",
        "stage1p5": "resampling_forcing",
        "stage2": "self_forcing",
    }.get(stage)
    allowed_objectives = {
        "stage0p5": {"flow_matching"},
        "stage1": {"flow_matching", "anyflow_forward_map"},
        "stage1p5": {"flow_matching"},
        "stage2": {"self_gradient_forcing"},
    }.get(stage, set())
    expected_variant = (
        "v1_5"
        if objective == "anyflow_forward_map"
        else "dmd_kl"
        if objective == "self_gradient_forcing"
        else "data_ward_velocity"
    )
    # Native H3 runtime._checkpoint_contract stores the actual configuration
    # route. Also keep the legacy self_forcing / self_gradient_forcing tuple.
    if stage == "stage2" and objective == "flow_matching":
        profile = extras.get("training_profile", {})
        if (
            profile.get("stage") != "stage2"
            or profile.get("causal_mode") != "self_gradient_forcing"
            or profile.get("objective") != "flow_matching"
            or profile.get("num_denoising_steps") != 4
            or extras.get("window_chunks") != 6
            or extras.get("student_rope_mode") != "sliding_local"
        ):
            raise BackendContractError("Incompatible native H3 Stage2 training profile")
        expected_causal = "self_gradient_forcing"
        allowed_objectives = {"flow_matching"}
        expected_variant = "data_ward_velocity"
    if (
        stage not in allowed_stages
        or contract.family != "minimax_h3"
        or contract.stage != stage
        or contract.data_generation != CAMERA_AUDIO_VERSION
        or contract.camera_translation_transform
        != str(config["model"].get("camera_translation_transform", "logd4"))
        or contract.parameterization != "peft-lora-r384-alpha384"
        or contract.causal_mode != expected_causal
        or objective not in allowed_objectives
        or contract.objective_variant != expected_variant
        or extras.get("event") is not None
    ):
        raise BackendContractError(
            f"Stage2 {role} requires a compatible non-Event "
            f"{sorted(allowed_stages)} audio checkpoint"
        )
    require_audio_profile(extras.get("encoder_profile", {}))
    if long_on and allow_cond:
        if extras["encoder_profile"]["extras"]["audio_vae"] != audio_vae_identity(config["model"]):
            raise BackendContractError(f"Stage2 {role} AudioVAE identity differs")
    else:
        _, target_profile = read_encoder_contract(config["data"]["encoder_contract_path"])
        if extras["encoder_profile"] != target_profile:
            raise BackendContractError(f"Stage2 {role} encoder/AudioVAE identity differs")
    source_config = {**config, "train": {**config["train"], "stage": stage, "objective": objective}}
    expected_audio = audio_checkpoint_config(source_config) or {}
    actual_audio = extras.get("audio")
    source_weight = actual_audio.get("loss_weight") if isinstance(actual_audio, Mapping) else None
    allowed_audio_objectives = (
        {"supervised-sample-mean.v1"}
        if stage == "stage2"
        else {"supervised-sample-mean.v1", "sample-mean-skip-missing.v1"}
    )
    if (
        not isinstance(actual_audio, Mapping)
        or type(source_weight) not in (int, float)
        or not math.isfinite(source_weight)
        or source_weight <= 0
        or actual_audio.get("objective") not in allowed_audio_objectives
        or {k: v for k, v in actual_audio.items() if k not in {"loss_weight", "objective"}}
        != {k: v for k, v in expected_audio.items() if k not in {"loss_weight", "objective"}}
    ):
        raise BackendContractError(f"Stage2 {role} audio objective differs")
    actual = extras.get("base_model", {}).get("profile", {})
    expected = _base_model_profile(config["model"])
    if {k: v for k, v in actual.items() if k != "training_assistant"} != expected:
        raise BackendContractError(f"Stage2 {role} base model differs")
    if role == "critic" and stage == "stage2":
        import torch

        if "critic.pt" not in {f.path for f in saved.files}:
            raise BackendContractError("Stage2 critic source has no committed critic.pt")
        payload = torch.load(saved.path / "critic.pt", map_location="cpu", weights_only=True)
        translated = {canonical_lora_key(k): v for k, v in payload["adapter"].items()}
        expected_map = lora.parameter_by_key
        if set(translated) != set(expected_map):
            raise BackendContractError("Stage2 critic initialization LoRA keys differ")
        with torch.no_grad():
            for k, param in expected_map.items():
                param.copy_(translated[k].to(device=param.device, dtype=param.dtype))
        return f"stage2:critic_live:step={saved.step}:manifest={saved.manifest_digest}"
    component = "ema.pt" if spec["weight_source"] == "ema" else "adapter.pt"
    if component not in {f.path for f in saved.files}:
        raise BackendContractError(f"Stage2 {role} source has no committed {component}")
    expected_transform = str(config["model"].get("camera_translation_transform", "logd4"))
    init_kwargs = (
        {"expected_camera_translation_transform": expected_transform}
        if expected_transform != "logd4"
        else {}
    )
    return f"{load_initial_weights(spec, lora, **init_kwargs)}:manifest={saved.manifest_digest}"
