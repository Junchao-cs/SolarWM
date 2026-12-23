"""Config-driven Hopper training speedups for MiniMax-H3."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, MutableMapping
from typing import Any

SPEEDUP_ENVIRONMENT_DEFAULTS: dict[str, str] = {
    "SOLARWM_H3_ATTENTION": "cudnn",
    "SOLARWM_H3_CUDNN_STAGES": "stage0p5,stage1,stage1p5",
    "SOLARWM_H3_SGF_CRITIC_CUDNN": "1",
    "SOLARWM_H3_SGF_ROLLOUT_CUDNN": "1",
    "SOLARWM_H3_W6": "segments",
    "SOLARWM_H3_STAGE1_PREFIX_REUSE": "1",
    "SOLARWM_H3_SGF_PLAN": "1",
    "SOLARWM_H3_SGF_PREFIX_REUSE": "1",
    "SOLARWM_H3_SGF_KV_WINDOW": "1",
    "SOLARWM_H3_SGF_PIECES": "1",
    "SOLARWM_H3_DEFER_FINITE": "1",
    "SOLARWM_H3_FUSED": "1",
    "SOLARWM_H3_SWIGLU_FUSED": "1",
    "SOLARWM_H3_PROPE_PLAN": "1",
    "SOLARWM_H3_PROPE_FUSED": "1",
    "SOLARWM_H3_PROPE_V2": "1",
    "SOLARWM_H3_LORA_FAST": "1",
    "SOLARWM_H3_LORA_ADDMM": "1",
    "SOLARWM_H3_A2A_FAST": "1",
    "SOLARWM_H3_A2A_COPY": "1",
    "SOLARWM_H3_SAVED_ATTENTION_BLOCKS": "stage0p5=50,critic=16",
    "SOLARWM_H3_NO_AC_BLOCKS": "stage0p5=3",
}


def speedup_enabled(config: Mapping[str, Any]) -> bool:
    return bool(config.get("train", {}).get("speedup", False))


def apply_speedup_environment(
    config: Mapping[str, Any], *, environ: MutableMapping[str, str] | None = None
) -> dict[str, str]:
    """Populate verified speedup environment defaults while preserving explicit overrides."""

    if not speedup_enabled(config):
        return {}
    target = os.environ if environ is None else environ
    applied: dict[str, str] = {}
    stage = str(config.get("train", {}).get("stage", ""))
    if stage in {"stage0p5", "stage1p5", "stage2"} and "PYTORCH_CUDA_ALLOC_CONF" not in target:
        target["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        applied["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    for key, value in SPEEDUP_ENVIRONMENT_DEFAULTS.items():
        if key not in target:
            target[key] = value
            applied[key] = value
    return applied


def activate_speedup_modules(config: Mapping[str, Any]) -> None:
    """Synchronize already-imported H3 CUDA speedup switches when runtime starts in-process."""

    if not speedup_enabled(config):
        return
    apply_speedup_environment(config)
    pkg = __package__

    def _mod(name: str) -> Any:
        return sys.modules.get(f"{pkg}.{name}")

    stage_scope = _mod("stage_scope")
    if stage_scope is not None:
        raw = os.environ.get("SOLARWM_H3_CUDNN_STAGES", "").strip()
        stage_scope._RAW = raw
        stage_scope._CUDNN_STAGES = (
            frozenset(s.strip() for s in raw.split(",") if s.strip()) if raw else None
        )

    fast_attention = _mod("fast_attention")
    if fast_attention is not None:
        backend = os.environ.get("SOLARWM_H3_ATTENTION", "flash").strip().lower()
        if backend in {"flash", "cudnn"}:
            fast_attention._BACKEND = backend

    w6 = _mod("w6_attention")
    if w6 is not None:
        mode = os.environ.get("SOLARWM_H3_W6", "flex").strip().lower()
        if mode in {"flex", "segments"}:
            w6._MODE = mode
        w6._PREFIX_REUSE = os.environ.get("SOLARWM_H3_STAGE1_PREFIX_REUSE", "0") == "1"

    seg = _mod("segmented_attention")
    if seg is not None:
        seg._PREFIX_REUSE = os.environ.get("SOLARWM_H3_STAGE1_PREFIX_REUSE", "0") == "1"

    sgf_attn = _mod("sgf_attention")
    if sgf_attn is not None:
        sgf_attn._PLAN_ENABLED = os.environ.get("SOLARWM_H3_SGF_PLAN", "0") == "1"
        sgf_attn._PREFIX_REUSE = os.environ.get("SOLARWM_H3_SGF_PREFIX_REUSE", "0") == "1"
        sgf_attn._KV_WINDOW = os.environ.get("SOLARWM_H3_SGF_KV_WINDOW", "0") == "1"
        sgf_attn._PIECES = os.environ.get("SOLARWM_H3_SGF_PIECES", "0") == "1"

    sgf_rollout = _mod("sgf_rollout")
    if sgf_rollout is not None:
        sgf_rollout._DEFER_FINITE_CHECK = os.environ.get("SOLARWM_H3_DEFER_FINITE", "0") == "1"

    stage2_rt = _mod("stage2_runtime")
    if stage2_rt is not None:
        stage2_rt._CRITIC_CUDNN = os.environ.get("SOLARWM_H3_SGF_CRITIC_CUDNN", "0") == "1"
        stage2_rt._ROLLOUT_CUDNN = os.environ.get("SOLARWM_H3_SGF_ROLLOUT_CUDNN", "0") == "1"

    joint_sgf = _mod("stage2_audio_attention")
    if joint_sgf is not None:
        joint_sgf._PLAN_ENABLED = os.environ.get("SOLARWM_H3_SGF_PLAN", "0") == "1"
        joint_sgf._KV_WINDOW = os.environ.get("SOLARWM_H3_SGF_KV_WINDOW", "0") == "1"
        joint_sgf._PIECES = os.environ.get("SOLARWM_H3_SGF_PIECES", "0") == "1"

    dist_mod = _mod("distributed")
    if dist_mod is not None:
        dist_mod._A2A_FAST = os.environ.get("SOLARWM_H3_A2A_FAST", "0") == "1"
        dist_mod._A2A_COPY = os.environ.get("SOLARWM_H3_A2A_COPY", "0") == "1"

    fused_prope = _mod("fused_prope")
    if fused_prope is not None:
        fused_prope._ENABLED = os.environ.get("SOLARWM_H3_PROPE_FUSED", "0") == "1"
        fused_prope._V2 = os.environ.get("SOLARWM_H3_PROPE_V2", "0") == "1"

    fused_ops = _mod("fused_ops")
    if fused_ops is not None:
        fused_ops._ENABLED = os.environ.get("SOLARWM_H3_FUSED", "0") == "1"
        swiglu_on = os.environ.get("SOLARWM_H3_SWIGLU_FUSED", "0") == "1"
        fused_ops._SWIGLU = swiglu_on
        if swiglu_on:
            from diffusers.models.activations import SwiGLU as _DiffusersSwiGLU

            _DiffusersSwiGLU.forward = fused_ops._fused_swiglu_forward

    model_mod = _mod("model")
    if model_mod is not None:
        fused_on = os.environ.get("SOLARWM_H3_FUSED", "0") == "1"
        model_mod._FUSED = fused_on
        if fused_on:
            model_mod.MiniMaxH3TransformerBlock.forward = model_mod._fused_block_forward
        model_mod._PROPE_PLAN = os.environ.get("SOLARWM_H3_PROPE_PLAN", "0") == "1"
        if os.environ.get("SOLARWM_H3_SWIGLU_FUSED", "0") == "1":
            from diffusers.models.activations import SwiGLU as _DiffusersSwiGLU

            from . import fused_ops as _loaded_fused_ops

            _loaded_fused_ops._SWIGLU = True
            _DiffusersSwiGLU.forward = _loaded_fused_ops._fused_swiglu_forward

    lora_mod = _mod("lora")
    if lora_mod is not None:
        lora_mod._ADDMM = os.environ.get("SOLARWM_H3_LORA_ADDMM", "0") == "1"
        if os.environ.get("SOLARWM_H3_LORA_FAST", "0") == "1":
            lora_mod.install_fast_lora_forward()


__all__ = [
    "SPEEDUP_ENVIRONMENT_DEFAULTS",
    "activate_speedup_modules",
    "apply_speedup_environment",
    "speedup_enabled",
]
