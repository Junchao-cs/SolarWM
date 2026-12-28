"""Lazy training exports for variable-length video and audio."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "initialize_role_from_spec": (".checkpoint", "initialize_role_from_spec"),
    "load_lora_weights_from_path": (".checkpoint", "load_lora_weights_from_path"),
    "resolve_checkpoint_dir": (".checkpoint", "resolve_checkpoint_dir"),
    "resume_full_checkpoint": (".checkpoint", "resume_full_checkpoint"),
    "save_checkpoint": (".checkpoint", "save_checkpoint"),
    "ShardedEMA": (".ema", "ShardedEMA"),
    "inverse_cfg_velocity": (".objectives", "inverse_cfg_velocity"),
    "joint_flow_matching_loss": (".objectives", "joint_flow_matching_loss"),
    "masked_feature_mse": (".objectives", "masked_feature_mse"),
    "slice_image_only_prompt": (".objectives", "slice_image_only_prompt"),
    "supervised_mean_scale": (".objectives", "supervised_mean_scale"),
    "FP32MasterAdamW": (".optim", "FP32MasterAdamW"),
    "build_optimizer_and_scheduler": (".optim", "build_optimizer_and_scheduler"),
    "ResamplingDocBank": (".resampling_forcing", "ResamplingDocBank"),
    "ResamplingForcingConfig": (".resampling_forcing", "ResamplingForcingConfig"),
    "parse_resampling_forcing_config": (".resampling_forcing", "parse_resampling_forcing_config"),
    "resample_joint_history": (".resampling_forcing", "resample_joint_history"),
    "resample_packed_joint_histories": (".resampling_forcing", "resample_packed_joint_histories"),
    "GeneratedLatents": (".stage0p5", "GeneratedLatents"),
    "Stage0p5Core": (".stage0p5", "Stage0p5Core"),
    "CausalJointInputs": (".stage1", "CausalJointInputs"),
    "Stage1Core": (".stage1", "Stage1Core"),
    "run_training": (".trainer", "run_training"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
