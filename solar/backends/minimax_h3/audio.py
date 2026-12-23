"""Opt-in native 24-fps audio for camera-conditioned H3 Stage0.5.

Stereo audio uses 263 latent steps at 32 kHz / hop 800 (210400 samples).
AudioVAE posterior-mode latents retain their native timing and normalization.
Missing recordings use explicit zero placeholders and receive no audio loss.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from solar.errors import ConfigurationError, DataContractError

CAMERA_AUDIO_VERSION = "h3.158f.audio.v1"
AUDIO_PROFILE = "native24_158f_v1"
AUDIO_LATENTS = 263
AUDIO_SAMPLES = 210400
AUDIO_RATE = 32000
AUDIO_HOP = 800


def audio_profile() -> dict[str, Any]:
    return {
        "profile": AUDIO_PROFILE,
        "sample_rate": AUDIO_RATE,
        "samples_per_channel": AUDIO_SAMPLES,
        "channels": 2,
        "latent_channels": 32,
        "latent_steps": AUDIO_LATENTS,
        "hop_length": AUDIO_HOP,
        "posterior": "mode",
        "normalization": "official-latents-mean-std",
        "time_alignment": "native",
        "missing_audio": "explicit-false-zero-tensors",
    }


@dataclass(frozen=True)
class H3JointLatents:
    video: Any
    audio_rows: Any


def audio_rows(latents: Any) -> Any:
    """Pack stereo ``[2,32,263]`` as channel-major ``[1,526,32]``."""
    if tuple(latents.shape) != (2, 32, AUDIO_LATENTS):
        raise DataContractError("audio latents must be [2,32,263]")
    return latents.permute(0, 2, 1).reshape(1, 2 * AUDIO_LATENTS, 32).contiguous()


def read_audio_tensors(values: Mapping[str, Any]) -> tuple[bool, Any, Any]:
    """Validate an AV member, including explicit missing-audio placeholders."""
    import torch

    names = {"has_audio", "audio_latents", "audio_valid_fraction"}
    if not names <= values.keys():
        raise DataContractError("audio-enabled member lacks explicit audio tensors")
    flag, audio, valid = (values[k] for k in ("has_audio", "audio_latents", "audio_valid_fraction"))
    if flag.shape != (1,) or flag.dtype != torch.bool:
        raise DataContractError("has_audio must be BOOL [1]")
    if audio.shape != (2, 32, AUDIO_LATENTS) or audio.dtype != torch.bfloat16:
        raise DataContractError("audio_latents must be BF16 [2,32,263]")
    if valid.shape != (AUDIO_LATENTS,) or valid.dtype != torch.float32:
        raise DataContractError("audio_valid_fraction must be FP32 [263]")
    if not bool(torch.isfinite(audio).all()) or not bool(torch.isfinite(valid).all()):
        raise DataContractError("audio tensors must be finite")
    if bool(((valid < 0) | (valid > 1)).any()):
        raise DataContractError("audio validity must be in [0,1]")
    present = bool(flag.item())
    if present and not bool(valid.sum() > 0):
        raise DataContractError("supervised audio has no valid samples")
    if not present and (bool(audio.any()) or bool(valid.any())):
        raise DataContractError("missing audio must use zero placeholders and zero validity")
    return present, audio.contiguous() if present else None, valid.contiguous() if present else None


def audio_vae_identity(model: Mapping[str, Any]) -> dict[str, Any]:
    """Content identity of the AudioVAE config and weights, independent of mount paths."""
    root = Path(str(model["checkpoint_path"])) / "audio_vae"
    names = sorted(p for p in root.glob("*.safetensors") if p.is_file())
    if not names or not (root / "config.json").is_file():
        raise DataContractError("AudioVAE requires config.json and safetensors weights")
    names = [root / "config.json", *names, *sorted(root.glob("*.safetensors.index.json"))]
    result = {}
    for path in names:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        result[path.name] = digest.hexdigest()
    return {"schema": "solar.h3-audio-vae.v1", "files": result}


def validate_audio_vae_identity(identity: Any) -> None:
    import re

    if not isinstance(identity, Mapping) or identity.get("schema") != "solar.h3-audio-vae.v1":
        raise DataContractError("audio encoder contract lacks AudioVAE identity")
    files = identity.get("files", {})
    if (
        not isinstance(files, Mapping)
        or "config.json" not in files
        or not any(n.endswith(".safetensors") for n in files)
    ):
        raise DataContractError("AudioVAE identity lacks config or weights")
    for name, digest in files.items():
        if Path(name).name != name or not re.fullmatch(r"[0-9a-f]{64}", str(digest)):
            raise DataContractError("invalid AudioVAE file identity")


def audio_window_for_frames(pixel_frames: int) -> tuple[int, int]:
    if isinstance(pixel_frames, bool) or not isinstance(pixel_frames, int) or pixel_frames < 22:
        raise ValueError("H3 audio window requires at least 22 pixel frames")
    steps = (pixel_frames * 5) // 3
    return steps, steps * AUDIO_HOP


def decode_audio(*, audio_vae: Any, rows: Any, device: Any, pixel_frames: int = 158) -> Any:
    import torch

    steps, samples = audio_window_for_frames(pixel_frames)
    if rows.shape != (1, 2 * steps, 32):
        raise DataContractError(f"generated audio rows must be [1,{2 * steps},32]")
    latent = rows[0].reshape(2, steps, 32).permute(0, 2, 1).to(device, torch.float32)
    audio_vae.to(dtype=torch.float32)
    audio_vae.set_attention_backend("native")
    mean = torch.as_tensor(audio_vae.config.latents_mean, device=device).view(1, -1, 1)
    std = torch.as_tensor(audio_vae.config.latents_std, device=device).view(1, -1, 1)
    with torch.no_grad():
        decoded = audio_vae.decode(latent * std + mean, return_dict=False)[0].float()
    if decoded.ndim != 3 or tuple(decoded.shape[:2]) != (2, 1) or decoded.shape[-1] < samples:
        raise DataContractError("AudioVAE output does not cover the native audio window")
    waveform = decoded[:, 0, :samples]
    if not bool(torch.isfinite(waveform).all()):
        raise DataContractError("decoded audio contains non-finite samples")
    return waveform.clamp(-1, 1).cpu().contiguous()


def audio_enabled(config: Mapping[str, Any]) -> bool:
    av = config.get("data", {}).get("av")
    return isinstance(av, Mapping) and av.get("enabled") is True


def inference_audio_enabled(config: Mapping[str, Any]) -> bool:
    inference = config.get("inference", {})
    if isinstance(inference, Mapping) and inference.get("audio") is not None:
        return inference["audio"] is True
    return audio_enabled(config)


def validate_audio_config(config: Mapping[str, Any]) -> bool:
    av = config.get("data", {}).get("av")
    if av is None:
        return False
    if (
        not isinstance(av, Mapping)
        or set(av) != {"profile", "enabled"}
        or av.get("profile") != AUDIO_PROFILE
        or type(av.get("enabled")) is not bool
    ):
        raise ConfigurationError("data.av requires native24_158f_v1 and an explicit enabled bool")
    if not av["enabled"]:
        return False
    train = config.get("train", {})
    if (
        config.get("action") not in {"train", "infer"}
        or train.get("stage") not in {"stage0p5", "stage1", "stage1p5", "stage2"}
        or config.get("model", {}).get("task", "fl2va_camera") != "fl2va_camera"
        or config.get("validation", {}).get("prepared_plan") is not None
        or (
            config.get("data", {}).get("event", {}).get("enabled", False)
            and train.get("stage") != "stage1"
        )
    ):
        raise ConfigurationError(
            "audio is supported only by indexed camera Stage0.5/Stage1/Stage1.5/Stage2"
        )
    import math

    weight = train.get("audio_loss_weight")
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
        raise ConfigurationError("audio_loss_weight must be positive and finite for audio training")
    return True


def audio_checkpoint_config(config: Mapping[str, Any]) -> dict[str, Any] | None:
    if not audio_enabled(config):
        return None
    if config["train"]["stage"] == "stage2":
        return {
            "profile": AUDIO_PROFILE,
            "loss_weight": float(config["train"]["audio_loss_weight"]),
            "objective": "supervised-sample-mean.v1",
            "sampler": "joint-sgf-raw-kv-sliding-local.v1",
            "rollout_audio_latents": 283,
            "score_audio_latents": 263,
        }
    norm = str(config["train"].get("audio_loss_normalization", "supervised_mean"))
    objective = (
        "sample-mean-skip-missing.v1"
        if norm == "sample_mean"
        else "supervised-sample-mean.v1"
    )
    return {
        "profile": AUDIO_PROFILE,
        "loss_weight": float(config["train"]["audio_loss_weight"]),
        "objective": objective,
        "sampler": (
            "joint-stage1-fm.v1"
            if config["train"]["objective"] == "flow_matching"
            else "joint-stage1-anyflow.v1"
        )
        if config["train"]["stage"] in {"stage1", "stage1p5"}
        else "joint-euler-native.v1",
    }


def require_audio_profile(profile: Mapping[str, Any]) -> None:
    from .artifacts import h3_encoder_contract

    expected = h3_encoder_contract(audio_enabled=True).as_dict()
    core = {k: v for k, v in profile.items() if k != "extras"}
    expected_core = {k: v for k, v in expected.items() if k != "extras"}
    extras = profile.get("extras", {})
    if (
        core != json.loads(json.dumps(expected_core))
        or extras.get("reference") is not None
        or extras.get("audio") != audio_profile()
    ):
        raise DataContractError("H3 camera audio encoder profile differs")
    validate_audio_vae_identity(extras.get("audio_vae"))


def verify_audio_assets(config: Mapping[str, Any]) -> bool:
    from .artifacts import read_encoder_contract

    profile = read_encoder_contract(config["data"]["encoder_contract_path"])[1]
    require_audio_profile(profile)
    if audio_vae_identity(config["model"]) != profile["extras"]["audio_vae"]:
        raise DataContractError("AudioVAE differs from the audio corpus encoder")
    return True
