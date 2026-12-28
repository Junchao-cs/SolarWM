"""Configuration and environment coordination for MiniMax-H3 training speedups.

Remains completely torch-free at module import time so CLI inspection commands
can import configuration helpers without loading PyTorch or CUDA libraries.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from typing import Any

from solar.errors import ConfigurationError

DEFAULT_SAVED_ATTENTION_BLOCKS = "stage0p5=50,stage1=50,stage1p5=50"
DEFAULT_NO_AC_BLOCKS = "stage0p5=3,stage1=3,stage1p5=3"

SPEEDUP_ENVIRONMENT_DEFAULTS: dict[str, str] = {
    "SOLAR_VIDEO_ATTENTION": "cudnn",
    "SOLAR_VIDEO_SAVED_ATTENTION_BLOCKS": DEFAULT_SAVED_ATTENTION_BLOCKS,
    "SOLAR_VIDEO_NO_AC_BLOCKS": DEFAULT_NO_AC_BLOCKS,
    "SOLAR_VIDEO_FUSED": "1",
    "SOLAR_VIDEO_SWIGLU_FUSED": "1",
    "SOLAR_VIDEO_LORA_FAST": "1",
    "SOLAR_VIDEO_LORA_ADDMM": "1",
    "SOLAR_VIDEO_A2A_FAST": "1",
    "SOLAR_VIDEO_A2A_COPY": "1",
    "SOLAR_VIDEO_STAGE1_PREFIX_REUSE": "1",
    "SOLAR_VIDEO_FOREACH_ADAMW": "1",
}

_TRUE_TOKENS = frozenset({"1", "true", "yes", "on"})
_FALSE_TOKENS = frozenset({"0", "false", "no", "off"})


def _parse_bool_env(name: str, raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    token = raw.strip().lower()
    if not token:
        return default
    if token in _TRUE_TOKENS:
        return True
    if token in _FALSE_TOKENS:
        return False
    raise ConfigurationError(
        f"environment variable {name} must be a boolean flag (1/0/true/false), got {raw!r}"
    )


def _parse_bool_cfg(
    field_name: str,
    value: Any,
    default: bool,
    *,
    allow_positive_int_or_mode: bool = False,
) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value in (0, 1):
            return bool(value)
        if allow_positive_int_or_mode and value >= 0:
            return value > 0
    if isinstance(value, str):
        token = value.strip().lower()
        if token in _TRUE_TOKENS:
            return True
        if token in _FALSE_TOKENS or token in {"none", "disabled"}:
            return False
        if allow_positive_int_or_mode and token:
            return True
    raise ConfigurationError(f"train.speedup.{field_name} must be a boolean, got {value!r}")


@dataclass(frozen=True)
class SpeedupSettings:
    """Resolved execution switches across all 6 training speedup mechanisms."""

    enabled: bool = True
    attention_backend: str = "cudnn"
    saved_attention_blocks: str | int | Mapping[str, Any] = DEFAULT_SAVED_ATTENTION_BLOCKS
    no_ac_blocks: str | int | Mapping[str, Any] = DEFAULT_NO_AC_BLOCKS
    fused_block: bool = True
    fused_swiglu: bool = True
    fast_lora: bool = True
    lora_addmm: bool = True
    fast_a2a: bool = True
    a2a_copy: bool = True
    stage1_prefix_reuse: bool = True
    foreach_adamw: bool = True


def speedup_enabled(
    config: Mapping[str, Any] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Return True when training speedups are active (enabled by default)."""

    env = os.environ if environ is None else environ
    if not _parse_bool_env("SOLAR_VIDEO_SPEEDUP", env.get("SOLAR_VIDEO_SPEEDUP"), True):
        return False
    if config is None:
        return True
    train_cfg = config.get("train")
    if not isinstance(train_cfg, Mapping) or "speedup" not in train_cfg:
        return True
    raw = train_cfg["speedup"]
    if raw is None:
        return True
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, Mapping):
        return _parse_bool_cfg("enabled", raw.get("enabled"), True)
    raise ConfigurationError(
        f"train.speedup must be a boolean or mapping, got {type(raw).__name__}"
    )


def parse_stage_block_count(
    spec: Any,
    *,
    stage: str,
    role: str = "student",
    default: int = 0,
) -> int:
    """Resolve per-stage / per-role block counts from an int, mapping, or ``k=v,...`` string."""

    if spec is None:
        return int(default)
    if isinstance(spec, bool):
        return 50 if spec else 0
    if isinstance(spec, int):
        if spec < 0:
            raise ConfigurationError(f"block count must be >= 0, got {spec}")
        return int(spec)
    if isinstance(spec, (list, tuple)):
        indices: set[int] = set()
        for item in spec:
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise ConfigurationError(
                    f"block index list must contain non-negative ints, got {item!r}"
                )
            indices.add(int(item))
        return len(indices)
    if isinstance(spec, Mapping):
        lookup_key = stage
        if lookup_key in spec:
            val = spec[lookup_key]
        elif "default" in spec:
            val = spec["default"]
        else:
            return int(default)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ConfigurationError(f"block count for {lookup_key!r} must be a non-negative int")
        return int(val)
    if isinstance(spec, str):
        raw = spec.strip()
        if not raw:
            return int(default)
        if "=" not in raw:
            try:
                parsed = int(raw)
            except ValueError as exc:
                raise ConfigurationError(f"invalid integer block count {spec!r}") from exc
            if parsed < 0:
                raise ConfigurationError(f"block count must be >= 0, got {parsed}")
            return parsed
        entries: dict[str, int] = {}
        for item in raw.split(","):
            part = item.strip()
            if not part:
                continue
            if "=" not in part:
                raise ConfigurationError(f"malformed stage block entry {part!r} in {spec!r}")
            k, v = part.split("=", 1)
            key = k.strip().lower()
            try:
                count = int(v.strip())
            except ValueError as exc:
                raise ConfigurationError(
                    f"non-integer block count {v!r} for {key!r} in {spec!r}"
                ) from exc
            if count < 0:
                raise ConfigurationError(f"block count for {key!r} must be >= 0, got {count}")
            entries[key] = count
        lookup = stage.strip().lower()
        return int(entries.get(lookup, entries.get("default", default)))
    raise ConfigurationError(f"unsupported block count specification {spec!r}")


def resolve_speedup_settings(
    config: Mapping[str, Any] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> SpeedupSettings:
    """Combine config ``train.speedup`` and ``SOLAR_VIDEO_*`` environment overrides."""

    env = os.environ if environ is None else environ
    if not speedup_enabled(config, environ=env):
        return SpeedupSettings(
            enabled=False,
            attention_backend="flash",
            saved_attention_blocks=0,
            no_ac_blocks=0,
            fused_block=False,
            fused_swiglu=False,
            fast_lora=False,
            lora_addmm=False,
            fast_a2a=False,
            a2a_copy=False,
            stage1_prefix_reuse=False,
            foreach_adamw=False,
        )

    train_cfg = config.get("train") if isinstance(config, Mapping) else None
    raw_spec = train_cfg.get("speedup") if isinstance(train_cfg, Mapping) else None
    spec: Mapping[str, Any] = raw_spec if isinstance(raw_spec, Mapping) else {}
    fsdp_cfg = train_cfg.get("fsdp") if isinstance(train_cfg, Mapping) else None
    fsdp_map: Mapping[str, Any] = fsdp_cfg if isinstance(fsdp_cfg, Mapping) else {}

    attn_raw = env.get("SOLAR_VIDEO_ATTENTION")
    if attn_raw is None or not attn_raw.strip():
        attn_backend = str(spec.get("attention_backend", "cudnn")).strip().lower()
    else:
        attn_backend = attn_raw.strip().lower()
    if attn_backend not in {"cudnn", "flash"}:
        raise ConfigurationError(
            f"attention backend must be 'cudnn' or 'flash', got {attn_backend!r}"
        )

    if (
        "SOLAR_VIDEO_SAVED_ATTENTION_BLOCKS" in env
        and env["SOLAR_VIDEO_SAVED_ATTENTION_BLOCKS"].strip()
    ):
        saved_spec: Any = env["SOLAR_VIDEO_SAVED_ATTENTION_BLOCKS"].strip()
    elif "saved_attention_blocks" in spec and spec["saved_attention_blocks"] is not None:
        saved_spec = spec["saved_attention_blocks"]
    elif "saved_attention_blocks" in fsdp_map and fsdp_map["saved_attention_blocks"] is not None:
        saved_spec = fsdp_map["saved_attention_blocks"]
    else:
        saved_spec = DEFAULT_SAVED_ATTENTION_BLOCKS

    if "SOLAR_VIDEO_NO_AC_BLOCKS" in env and env["SOLAR_VIDEO_NO_AC_BLOCKS"].strip():
        no_ac_spec: Any = env["SOLAR_VIDEO_NO_AC_BLOCKS"].strip()
    elif "no_ac_blocks" in spec and spec["no_ac_blocks"] is not None:
        no_ac_spec = spec["no_ac_blocks"]
    elif "no_ac_blocks" in fsdp_map and fsdp_map["no_ac_blocks"] is not None:
        no_ac_spec = fsdp_map["no_ac_blocks"]
    else:
        no_ac_spec = DEFAULT_NO_AC_BLOCKS

    def _flag(
        cfg_key: str,
        env_key: str,
        default: bool = True,
        *,
        flexible: bool = False,
    ) -> bool:
        cfg_val = _parse_bool_cfg(
            cfg_key,
            spec.get(cfg_key),
            default,
            allow_positive_int_or_mode=flexible,
        )
        return _parse_bool_env(env_key, env.get(env_key), cfg_val)

    fused_block = _flag("fused_block", "SOLAR_VIDEO_FUSED", True)
    fused_swiglu = _flag("fused_swiglu", "SOLAR_VIDEO_SWIGLU_FUSED", True)
    fast_lora = _flag("fast_lora", "SOLAR_VIDEO_LORA_FAST", True)
    lora_addmm = _flag("lora_addmm", "SOLAR_VIDEO_LORA_ADDMM", fast_lora)
    fast_a2a = _flag("fast_a2a", "SOLAR_VIDEO_A2A_FAST", True)
    a2a_copy = _flag("a2a_copy", "SOLAR_VIDEO_A2A_COPY", fast_a2a)
    stage1_prefix_reuse = _flag("stage1_prefix_reuse", "SOLAR_VIDEO_STAGE1_PREFIX_REUSE", True)
    foreach_adamw = _flag("foreach_adamw", "SOLAR_VIDEO_FOREACH_ADAMW", True)

    return SpeedupSettings(
        enabled=True,
        attention_backend=attn_backend,
        saved_attention_blocks=saved_spec,
        no_ac_blocks=no_ac_spec,
        fused_block=fused_block,
        fused_swiglu=fused_swiglu,
        fast_lora=fast_lora,
        lora_addmm=lora_addmm,
        fast_a2a=fast_a2a,
        a2a_copy=a2a_copy,
        stage1_prefix_reuse=stage1_prefix_reuse,
        foreach_adamw=foreach_adamw,
    )


def resolve_ac_block_counts(
    config: Mapping[str, Any] | None = None,
    *,
    stage: str,
    role: str = "student",
    trainable: bool = True,
    environ: Mapping[str, str] | None = None,
) -> tuple[int, int]:
    """Return ``(saved_attention_blocks, no_ac_blocks)`` for one model role."""

    if not trainable:
        return 0, 0
    settings = resolve_speedup_settings(config, environ=environ)
    if not settings.enabled:
        train_cfg = config.get("train") if isinstance(config, Mapping) else None
        fsdp_cfg = train_cfg.get("fsdp") if isinstance(train_cfg, Mapping) else None
        if isinstance(fsdp_cfg, Mapping):
            saved = parse_stage_block_count(
                fsdp_cfg.get("saved_attention_blocks"), stage=stage, role=role, default=0
            )
            no_ac = parse_stage_block_count(
                fsdp_cfg.get("no_ac_blocks"), stage=stage, role=role, default=0
            )
            return saved, no_ac
        return 0, 0

    saved = parse_stage_block_count(
        settings.saved_attention_blocks, stage=stage, role=role, default=0
    )
    no_ac = parse_stage_block_count(settings.no_ac_blocks, stage=stage, role=role, default=0)
    return saved, no_ac


def apply_speedup_environment(
    config: Mapping[str, Any] | None = None,
    *,
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Populate verified speedup environment defaults without overwriting user overrides."""

    target = os.environ if environ is None else environ
    settings = resolve_speedup_settings(config, environ=target)
    if not settings.enabled:
        return {}

    applied: dict[str, str] = {}
    train_cfg = config.get("train") if isinstance(config, Mapping) else None
    stage = str(train_cfg.get("stage", "")) if isinstance(train_cfg, Mapping) else ""
    if stage in {"stage0p5", "stage1", "stage1p5"} and ("PYTORCH_CUDA_ALLOC_CONF" not in target):
        target["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        applied["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    resolved_env = {
        "SOLAR_VIDEO_ATTENTION": settings.attention_backend,
        "SOLAR_VIDEO_SAVED_ATTENTION_BLOCKS": str(settings.saved_attention_blocks),
        "SOLAR_VIDEO_NO_AC_BLOCKS": str(settings.no_ac_blocks),
        "SOLAR_VIDEO_FUSED": "1" if settings.fused_block else "0",
        "SOLAR_VIDEO_SWIGLU_FUSED": "1" if settings.fused_swiglu else "0",
        "SOLAR_VIDEO_LORA_FAST": "1" if settings.fast_lora else "0",
        "SOLAR_VIDEO_LORA_ADDMM": "1" if settings.lora_addmm else "0",
        "SOLAR_VIDEO_A2A_FAST": "1" if settings.fast_a2a else "0",
        "SOLAR_VIDEO_A2A_COPY": "1" if settings.a2a_copy else "0",
        "SOLAR_VIDEO_STAGE1_PREFIX_REUSE": "1" if settings.stage1_prefix_reuse else "0",
        "SOLAR_VIDEO_FOREACH_ADAMW": "1" if settings.foreach_adamw else "0",
    }
    for key, val in resolved_env.items():
        if key not in target:
            target[key] = val
            applied[key] = val
    return applied


def activate_speedup_modules(
    config: Mapping[str, Any] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> SpeedupSettings:
    """Synchronize all runtime speedup switches in-process without polluting os.environ."""

    settings = resolve_speedup_settings(config, environ=environ)
    if settings.enabled and environ is None and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        train_cfg = config.get("train") if isinstance(config, Mapping) else None
        stage = str(train_cfg.get("stage", "")) if isinstance(train_cfg, Mapping) else ""
        if stage in {"stage0p5", "stage1", "stage1p5"}:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    from solar.backends.solar_video.distributed import sp as sp_mod

    from . import fused_ops, lora, segmented_attention, transformer

    fused_ops.configure_fused_ops(
        fused_block=settings.fused_block,
        fused_swiglu=settings.fused_swiglu,
    )
    transformer.configure_transformer_speedups(
        fused_block=settings.fused_block,
        fused_swiglu=settings.fused_swiglu,
    )
    lora.configure_fast_lora(
        fast_lora=settings.fast_lora,
        lora_addmm=settings.lora_addmm,
    )
    sp_mod.configure_fast_all_to_all(
        fast_a2a=settings.fast_a2a,
        a2a_copy=settings.a2a_copy,
    )
    segmented_attention.configure_segmented_attention(
        prefix_reuse=settings.stage1_prefix_reuse,
        attention_backend=settings.attention_backend,
    )

    if sys.modules.get("torch") is not None:
        from solar.backends.solar_video.training import optim

        optim.configure_foreach_adamw(enabled=settings.foreach_adamw)
    else:
        optim_mod = sys.modules.get("solar.backends.solar_video.training.optim")
        if optim_mod is not None:
            optim_mod.configure_foreach_adamw(enabled=settings.foreach_adamw)

    return settings


__all__ = [
    "DEFAULT_NO_AC_BLOCKS",
    "DEFAULT_SAVED_ATTENTION_BLOCKS",
    "SPEEDUP_ENVIRONMENT_DEFAULTS",
    "SpeedupSettings",
    "activate_speedup_modules",
    "apply_speedup_environment",
    "parse_stage_block_count",
    "resolve_ac_block_counts",
    "resolve_speedup_settings",
    "speedup_enabled",
]
