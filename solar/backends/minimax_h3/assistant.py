"""Pinned, training-only H3 assistant; inference exports own only the task LoRA.

Follows AI Toolkit e9c72b762748e4d31837fbeb3b87d01a5b143321,
MiniMaxH3.load_assistant_lora: separate frozen update, multiplier one,
removed for sampling. Solar uses the split BF16 diffusers representation.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from solar.errors import BackendContractError, ConfigurationError

V3_REVISION = "a7203c31a0016c73d1e8f8df7cc119a880015621"
V3_SHA256 = "f624cd38b5540d4b1164bbf2d06ac3bb508594dd1a08229981180c45ec8ca3b1"
V3_FILENAME = "minimax_h3_training_adapter_v3.safetensors"
V3_FORMAT = "ostris-h3-v3-convrot-to-diffusers.v1"
_FIELDS = frozenset({"path", "revision", "sha256", "base_manifest_sha256", "format"})


def assistant_profile(
    *, model: Mapping[str, Any], key: str = "training_assistant"
) -> dict[str, Any] | None:
    """Portable identity, including the model used when the assistant is absent."""
    spec = model.get(key)
    if spec is None:
        return None
    return {
        **{key: spec[key] for key in sorted(_FIELDS - {"path"})},
        "rank": 32,
        "alpha": 32,
        "multiplier": 1.0,
        "training_enabled": True,
        "sampling_enabled": False,
        "guidance_loss": False,
    }


def _validate_source(spec: Any, *, key: str) -> None:
    if (
        not isinstance(spec, Mapping)
        or set(spec) != _FIELDS
        or not isinstance(spec.get("path"), str)
        or not spec["path"].strip()
        or spec.get("revision") != V3_REVISION
        or spec.get("sha256") != V3_SHA256
        or spec.get("format") != V3_FORMAT
        or not isinstance(spec.get("base_manifest_sha256"), str)
        or re.fullmatch(r"[0-9a-f]{64}", spec["base_manifest_sha256"]) is None
    ):
        raise ConfigurationError(f"{key} requires the pinned H3 v3 file and base manifest")


def validate_assistant_config(*, config: Mapping[str, Any]) -> None:
    """Reject unverified sources and routes before allocating a model."""
    model = config["model"]
    critic = model.get("critic_training_assistant")
    if critic is not None:
        from .audio import audio_enabled

        _validate_source(critic, key="critic_training_assistant")
        train = config.get("train", {})
        if (
            config.get("action") not in {"train", "infer"}
            or not audio_enabled(config)
            or (train.get("stage"), train.get("causal_mode"), train.get("objective"))
            != ("stage2", "self_gradient_forcing", "flow_matching")
            or model.get("training_assistant") is not None
            or model.get("task", "fl2va_camera") != "fl2va_camera"
            or model.get("transformer_subfolder", "transformer") != "transformer"
            or model.get("training_mode") != "lora"
            or model.get("frozen_adapter") is not None
            or model.get("event_adapter_initialization") is not None
            or train.get("do_guidance_loss", False) is not False
            or "guidance_loss_target" in train
        ):
            raise ConfigurationError(
                "critic_training_assistant requires joint audio Stage2 with "
                "student/teacher training_assistant disabled"
            )
    spec = model.get("training_assistant")
    if spec is None:
        return
    _validate_source(spec, key="training_assistant")
    train = config.get("train", {})
    checkpoint = config.get("checkpoint", {})
    from .event_config import event_enabled
    from .memory_config import memory_enabled

    frozen_stage1_route = (
        (event_enabled(config) or memory_enabled(config))
        and train.get("stage") == "stage1"
        and model.get("frozen_adapter") is not None
    )
    if (
        config.get("action") not in {"train", "infer"}
        or model.get("task", "fl2va_camera") != "fl2va_camera"
        or model.get("transformer_subfolder", "transformer") != "transformer"
        or model.get("training_mode") != "lora"
        or (train.get("stage"), train.get("causal_mode"), train.get("objective"))
        not in {
            ("stage0p5", "bidirectional", "flow_matching"),
            ("stage1", "teacher_forcing", "flow_matching"),
            ("stage1", "teacher_forcing", "anyflow_forward_map"),
            ("stage1p5", "resampling_forcing", "flow_matching"),
        }
        or (
            (event_enabled(config) or model.get("frozen_adapter") is not None)
            and not frozen_stage1_route
        )
        or model.get("event_adapter_initialization") is not None
        or (train.get("stage") == "stage0p5" and checkpoint.get("initialization"))
        or train.get("do_guidance_loss", False) is not False
        or "guidance_loss_target" in train
        or (
            isinstance(train.get("inverse_cfg"), Mapping)
            and bool(train["inverse_cfg"].get("enabled", False))
        )
    ):
        raise ConfigurationError(
            "training_assistant supports fresh Stage0.5 or Stage1 camera LoRA; "
            "or Event/Memory over frozen Stage1 audio; no Stage0.5 initialization, "
            "guidance loss, or inverse_cfg"
        )


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_assistant_assets(*, config: Mapping[str, Any], key: str = "training_assistant") -> None:
    """Inference checks base identity but never opens/downloads the assistant."""
    model = config["model"]
    spec = model.get(key)
    if spec is None:
        return
    manifest = Path(model["checkpoint_path"]) / "assets-manifest.json"
    if not manifest.is_file() or _digest(manifest) != spec["base_manifest_sha256"]:
        raise BackendContractError("training assistant base assets manifest differs from pin")
    if config["action"] == "train":
        path = Path(spec["path"])
        if not path.is_file() or _digest(path) != spec["sha256"]:
            raise BackendContractError("H3 v3 training assistant file differs from SHA256 pin")


def attach_training_assistant(
    *, model: Any, config: Mapping[str, Any], key: str = "training_assistant"
) -> Any:
    """Attach frozen branches after task PEFT injection and before FSDP wrapping."""
    spec = config["model"].get(key)
    if spec is None or config["action"] != "train":
        return None
    from safetensors.torch import load_file

    from solar.runtime.auxiliary_lora import attach_auxiliary_lora

    from .assistant_weights import convert_ostris_v3

    # Verify immediately before reading as well as in the pre-allocation preflight.
    verify_assistant_assets(config=config, key=key)
    base = model.get_base_model()
    pairs = convert_ostris_v3(state=load_file(spec["path"], device="cpu"), model=base)
    return attach_auxiliary_lora(model=base, pairs=pairs, scale=1.0)
