"""Validation for camera-free, variable-length video and audio training."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from solar.errors import ConfigurationError

_SECRET_PATTERN = re.compile(
    r"(?:ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})"
)
_CREDENTIAL_KEY_NAMES = frozenset(
    {
        "token",
        "secret",
        "password",
        "api_key",
        "access_token",
        "private_key",
        "secret_key",
        "auth_token",
    }
)


def _reject_inline_secrets(value: Any, *, path: str = "root") -> None:
    if isinstance(value, str):
        if _SECRET_PATTERN.search(value):
            raise ConfigurationError(f"inline secret token rejected at {path}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_norm = str(key).strip().lower()
            if key_norm in _CREDENTIAL_KEY_NAMES:
                raise ConfigurationError(f"inline credential key {key!r} rejected at {path}.{key}")
            _reject_inline_secrets(item, path=f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for idx, item in enumerate(value):
            _reject_inline_secrets(item, path=f"{path}[{idx}]")


SUPPORTED_SCHEMAS = frozenset({"solarwm.run.v1"})
SUPPORTED_ACTIONS = frozenset({"train"})
SUPPORTED_STAGES = frozenset({"stage0p5", "stage1", "stage1p5"})
SUPPORTED_STAGE1_FORCING_MODES = frozenset({"upgraded_df", "single_chunk_tf", "parallel_tf"})
SUPPORTED_CAUSAL_TRAINING_HISTORIES = frozenset({"windowed", "full"})
SUPPORTED_PACKING_STRATEGIES = frozenset({"best_fit", "first_fit"})
SUPPORTED_OVERSIZE_POLICIES = frozenset({"error", "allow_single", "skip", "crop_chunks"})
SUPPORTED_SHUFFLE_MODES = frozenset({"global", "shard_window"})
SUPPORTED_SPEEDUP_KEYS = frozenset(
    {
        "enabled",
        "attention_backend",
        "saved_attention_blocks",
        "no_ac_blocks",
        "fused_block",
        "fused_swiglu",
        "fast_lora",
        "fast_a2a",
        "stage1_prefix_reuse",
        "foreach_adamw",
    }
)
AUDIO_PROFILE = "native24_158f_v1"

FORBIDDEN_LEGACY_KEYS = frozenset(
    {
        "camera_attention_mode",
        "camera_prope_head_dim_start",
        "camera_prope_head_dim_end",
        "camera_translation_transform",
        "camera_intrinsics_mode",
        "max_relative_translation",
        "max_camera_absolute_value",
        "camera_frames",
        "local_window_camera",
        "tail_camera_policy",
        "domain_camera_max_magnitude",
        "palindrome",
        "event",
        "event_adapter_initialization",
        "memory",
        "frozen_adapter",
    }
)


@dataclass(frozen=True)
class SequencePackingContract:
    """Validated Stage 0.5 / Stage 1 / Stage 1.5 sequence packing configuration."""

    enabled: bool
    max_tokens_per_rank: int
    max_sequence_tokens: int
    pad_to_max_tokens: bool
    packing_buffer_size: int
    max_samples_per_pack: int
    oversize_policy: str
    loss_reduction: str
    strategy: str = "best_fit"


@dataclass(frozen=True)
class RunContract:
    """Validated summary of one solar_video run configuration."""

    action: str
    stage: str
    causal_mode: str
    objective: str
    pixel_frames: int
    encoded_latents: int
    train_target_latents: int
    sequence_parallel_size: int
    adapter_rank: int
    audio_enabled: bool
    variable_length_data: bool
    sequence_packing: SequencePackingContract | None = None
    forcing_mode: str | None = None


def _mapping(parent: Mapping[str, Any], key: str, prefix: str = "") -> Mapping[str, Any]:
    qualified = f"{prefix}.{key}" if prefix else key
    val = parent.get(key)
    if not isinstance(val, Mapping):
        raise ConfigurationError(f"{qualified} must be a mapping")
    return val


def _nonempty_str(parent: Mapping[str, Any], key: str, prefix: str = "") -> str:
    qualified = f"{prefix}.{key}" if prefix else key
    val = parent.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ConfigurationError(f"{qualified} must be a non-empty string")
    return val.strip()


def _pos_int(parent: Mapping[str, Any], key: str, prefix: str = "") -> int:
    qualified = f"{prefix}.{key}" if prefix else key
    val = parent.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ConfigurationError(f"{qualified} must be a positive integer")
    return val


def _nonneg_int(parent: Mapping[str, Any], key: str, prefix: str = "") -> int:
    qualified = f"{prefix}.{key}" if prefix else key
    val = parent.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ConfigurationError(f"{qualified} must be a non-negative integer")
    return val


def _finite_float(parent: Mapping[str, Any], key: str, prefix: str = "") -> float:
    qualified = f"{prefix}.{key}" if prefix else key
    val = parent.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ConfigurationError(f"{qualified} must be a finite number")
    return float(val)


def _reject_forbidden_keys(node: Any, *, path: str = "config") -> None:
    if isinstance(node, Mapping):
        for key, value in node.items():
            if key in FORBIDDEN_LEGACY_KEYS:
                raise ConfigurationError(
                    f"forbidden legacy world-model/camera/event/memory key {key!r} at {path}; "
                    "solar_video is pure video/audio-video generation"
                )
            _reject_forbidden_keys(value, path=f"{path}.{key}")
    elif isinstance(node, (list, tuple)):
        for idx, item in enumerate(node):
            _reject_forbidden_keys(item, path=f"{path}[{idx}]")


SUPPORTED_ASSISTANT_FORMATS = frozenset({"auto", "diffusers_lora", "fused_qkv_mlp_lora"})


def _validate_assistant_spec(spec: Any, *, field_name: str) -> None:
    if spec is None:
        return
    if not isinstance(spec, Mapping):
        raise ConfigurationError(f"model.{field_name} must be null or a mapping")
    _nonempty_str(spec, "path", f"model.{field_name}")
    fmt = str(spec.get("format", "auto")).strip().lower()
    if fmt not in SUPPORTED_ASSISTANT_FORMATS:
        raise ConfigurationError(
            f"model.{field_name}.format must be one of {sorted(SUPPORTED_ASSISTANT_FORMATS)}"
        )
    for digest_key in ("sha256", "base_manifest_sha256"):
        digest = spec.get(digest_key)
        if digest is not None and (
            not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        ):
            raise ConfigurationError(
                f"model.{field_name}.{digest_key} must be a 64-char hex sha256"
            )


def _validate_inverse_cfg(inv_cfg: Any, *, stage: str, objective: str) -> bool:
    if inv_cfg is None:
        return False
    if not isinstance(inv_cfg, Mapping):
        raise ConfigurationError("train.inverse_cfg must be a mapping")
    if inv_cfg.get("schedule", "constant") not in ("constant", "sigma"):
        raise ConfigurationError("train.inverse_cfg.schedule must be 'constant' or 'sigma'")
    enabled = inv_cfg.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ConfigurationError("train.inverse_cfg.enabled must be a boolean")
    if not enabled:
        return False
    if stage not in {"stage0p5", "stage1", "stage1p5"} or objective != "flow_matching":
        raise ConfigurationError(
            "train.inverse_cfg is supported only on flow_matching Stage0.5, Stage1, and Stage1.5"
        )
    scale = _finite_float(inv_cfg, "scale", "train.inverse_cfg")
    if scale <= 1.0:
        raise ConfigurationError("train.inverse_cfg.scale must be > 1.0 when enabled")
    audio_scale = (
        scale
        if inv_cfg.get("audio_scale") is None
        else _finite_float(inv_cfg, "audio_scale", "train.inverse_cfg")
    )
    if audio_scale < 1.0:
        raise ConfigurationError("train.inverse_cfg.audio_scale must be finite and >= 1.0")
    sigma_min = (
        _finite_float(inv_cfg, "sigma_min", "train.inverse_cfg") if "sigma_min" in inv_cfg else 0.15
    )
    if not (0.0 <= sigma_min < 1.0):
        raise ConfigurationError("train.inverse_cfg.sigma_min must lie in [0, 1)")
    drop_prob = (
        _finite_float(inv_cfg, "drop_text_prob", "train.inverse_cfg")
        if "drop_text_prob" in inv_cfg
        else 0.0
    )
    if not (0.0 <= drop_prob < 1.0):
        raise ConfigurationError("train.inverse_cfg.drop_text_prob must lie in [0, 1)")
    mode = str(inv_cfg.get("uncond_mode", "image_only")).strip().lower()
    if mode not in {"image_only", "cached_empty"}:
        raise ConfigurationError(
            "train.inverse_cfg.uncond_mode must be 'image_only' or 'cached_empty'"
        )
    if inv_cfg.get("uncond_cache_path") is not None:
        _nonempty_str(inv_cfg, "uncond_cache_path", "train.inverse_cfg")
    return True


def _validate_latent_frame_bound(val: Any, *, qualified: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 2 or (val - 2) % 5 != 0:
        raise ConfigurationError(f"{qualified} must be an integer >= 2 of form 5n+2, got {val!r}")
    return int(val)


def _validate_sequence_packing(
    pack_cfg: Any,
    *,
    action: str,
    stage: str,
    sp_size: int,
    micro_batch_size: int,
) -> SequencePackingContract | None:
    if pack_cfg is None:
        return None
    if not isinstance(pack_cfg, Mapping):
        raise ConfigurationError("train.sequence_packing must be a mapping")
    enabled = pack_cfg.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ConfigurationError("train.sequence_packing.enabled must be a boolean")
    if not enabled:
        return None
    if action != "train" or stage not in {"stage0p5", "stage1", "stage1p5"}:
        raise ConfigurationError(
            "train.sequence_packing is currently supported only on action='train' "
            "for stage='stage0p5', stage='stage1', or stage='stage1p5'"
        )
    if micro_batch_size != 1:
        raise ConfigurationError(
            "train.micro_batch_size must be 1 when train.sequence_packing.enabled=true"
        )
    strategy_raw = pack_cfg.get("strategy", "best_fit")
    if not isinstance(strategy_raw, str):
        raise ConfigurationError(
            "train.sequence_packing.strategy must be 'best_fit' or 'first_fit'"
        )
    strategy = strategy_raw.strip().lower()
    if strategy not in SUPPORTED_PACKING_STRATEGIES:
        raise ConfigurationError(
            "train.sequence_packing.strategy must be 'best_fit' or 'first_fit', "
            f"got {strategy_raw!r}"
        )
    max_tokens_per_rank = _pos_int(pack_cfg, "max_tokens_per_rank", "train.sequence_packing")
    if max_tokens_per_rank < 16:
        raise ConfigurationError("train.sequence_packing.max_tokens_per_rank must be >= 16")
    pad_to_max = pack_cfg.get("pad_to_max_tokens", False)
    if not isinstance(pad_to_max, bool):
        raise ConfigurationError("train.sequence_packing.pad_to_max_tokens must be a boolean")
    raw_buffer = pack_cfg.get("packing_buffer_size", 128)
    if isinstance(raw_buffer, bool) or not isinstance(raw_buffer, int) or raw_buffer < 1:
        raise ConfigurationError(
            "train.sequence_packing.packing_buffer_size must be a positive integer"
        )
    buffer_size = int(raw_buffer)
    raw_max_samples = pack_cfg.get("max_samples_per_pack", 32)
    if (
        isinstance(raw_max_samples, bool)
        or not isinstance(raw_max_samples, int)
        or raw_max_samples < 1
    ):
        raise ConfigurationError(
            "train.sequence_packing.max_samples_per_pack must be a positive integer"
        )
    max_samples = int(raw_max_samples)
    oversize = str(pack_cfg.get("oversize_policy", "error")).strip().lower()
    if oversize not in SUPPORTED_OVERSIZE_POLICIES:
        raise ConfigurationError(
            "train.sequence_packing.oversize_policy must be "
            "'error', 'allow_single', 'skip', or 'crop_chunks'"
        )
    loss_reduction = str(pack_cfg.get("loss_reduction", "sample_mean")).strip().lower()
    if loss_reduction not in {"sample_mean", "token_mean"}:
        raise ConfigurationError(
            "train.sequence_packing.loss_reduction must be 'sample_mean' or 'token_mean'"
        )
    return SequencePackingContract(
        enabled=True,
        max_tokens_per_rank=max_tokens_per_rank,
        max_sequence_tokens=max_tokens_per_rank * sp_size,
        pad_to_max_tokens=pad_to_max,
        packing_buffer_size=buffer_size,
        max_samples_per_pack=max_samples,
        oversize_policy=oversize,
        loss_reduction=loss_reduction,
        strategy=strategy,
    )


def validate_window_sampling(data: Mapping[str, Any], *, packing: bool) -> None:
    """Validate the optional training resolution table and temporal sampling policy."""
    mode = data.get("window_sampling", "rotate" if data.get("resolutions") else "prefix")
    if mode not in ("prefix", "rotate"):
        raise ConfigurationError("data.window_sampling must be 'prefix' or 'rotate'")
    if mode == "rotate" or "resolutions" in data:
        if data.get("text_encoding") != "online" or not packing:
            raise ConfigurationError(
                "Window rotation and data.resolutions require data.text_encoding=online "
                "and train.sequence_packing.enabled=true"
            )
        long_cfg = data.get("long")
        if isinstance(long_cfg, Mapping) and long_cfg.get("enabled"):
            raise ConfigurationError(
                "Use one source index per resolution instead of data.long for window sampling"
            )
    if "resolutions" not in data:
        return
    entries = data["resolutions"]
    if not isinstance(entries, list) or not entries:
        raise ConfigurationError("data.resolutions must be a nonempty list")
    shapes: set[tuple[int, int]] = set()
    for i, entry in enumerate(entries):
        path = f"data.resolutions[{i}]"
        if not isinstance(entry, Mapping):
            raise ConfigurationError(f"{path} must be a mapping")
        extra = set(entry) - {
            "height",
            "width",
            "weight",
            "train_index",
            "shard_prefix",
            "encoder_contract_path",
            "max_tokens_per_rank",
        }
        if extra:
            raise ConfigurationError(f"Unsupported fields at {path}: {sorted(extra)}")
        h, w = _pos_int(entry, "height", path), _pos_int(entry, "width", path)
        if h % 32 or w % 32:
            raise ConfigurationError(f"{path} height and width must be multiples of 32")
        if (h, w) in shapes:
            raise ConfigurationError(f"Duplicate resolution at {path}")
        shapes.add((h, w))
        _nonempty_str(entry, "train_index", path)
        if "weight" in entry:
            _pos_int(entry, "weight", path)
        if "max_tokens_per_rank" in entry and _pos_int(entry, "max_tokens_per_rank", path) < 16:
            raise ConfigurationError(f"{path}.max_tokens_per_rank must be >= 16")
        if "encoder_contract_path" in entry:
            _nonempty_str(entry, "encoder_contract_path", path)
        if "shard_prefix" in entry:
            prefix = PurePosixPath(_nonempty_str(entry, "shard_prefix", path))
            if prefix.is_absolute() or ".." in prefix.parts:
                raise ConfigurationError(f"{path}.shard_prefix must be a safe relative directory")


def _validate_speedup(speedup_cfg: Any) -> None:
    if speedup_cfg is None or isinstance(speedup_cfg, bool):
        return
    if not isinstance(speedup_cfg, Mapping):
        raise ConfigurationError("train.speedup must be a boolean or a mapping")
    bool_keys = {
        "enabled",
        "fused_block",
        "fused_swiglu",
        "fast_lora",
        "fast_a2a",
        "stage1_prefix_reuse",
        "foreach_adamw",
    }
    block_spec_keys = {"saved_attention_blocks", "no_ac_blocks"}
    for key, val in speedup_cfg.items():
        if key not in SUPPORTED_SPEEDUP_KEYS:
            raise ConfigurationError(
                f"unknown train.speedup.{key}; supported keys are {sorted(SUPPORTED_SPEEDUP_KEYS)}"
            )
        if key in bool_keys:
            if not isinstance(val, bool):
                raise ConfigurationError(f"train.speedup.{key} must be a boolean")
        elif key in block_spec_keys:
            if val is None or isinstance(val, bool):
                continue
            if isinstance(val, int) and val >= 0:
                continue
            if isinstance(val, str) and val.strip():
                continue
            if isinstance(val, (list, tuple)) and all(
                not isinstance(item, bool) and isinstance(item, int) and item >= 0 for item in val
            ):
                continue
            raise ConfigurationError(
                f"train.speedup.{key} must be a non-negative int, bool, non-empty string, "
                "or list of non-negative block indices"
            )
        elif key == "attention_backend" and (
            not isinstance(val, str) or val.strip().lower() not in {"cudnn", "flash"}
        ):
            raise ConfigurationError("train.speedup.attention_backend must be cudnn or flash")


def _validate_transport(transport: Mapping[str, Any]) -> None:
    transport_kind = _nonempty_str(transport, "kind", "data.transport").lower()
    if "max_cached_shards" in transport:
        _pos_int(transport, "max_cached_shards", "data.transport")
    if transport_kind == "local":
        _nonempty_str(transport, "root", "data.transport")
    elif transport_kind == "s3":
        _nonempty_str(transport, "bucket", "data.transport")
        if "prefix" in transport and not isinstance(transport["prefix"], str):
            raise ConfigurationError("data.transport.prefix must be a string")
        if "cache_dir" in transport:
            _nonempty_str(transport, "cache_dir", "data.transport")
        if "max_cache_gb" in transport and transport["max_cache_gb"] is not None:
            raw_gb = transport["max_cache_gb"]
            if isinstance(raw_gb, str):
                if raw_gb.strip().lower() != "auto":
                    raise ConfigurationError("data.transport.max_cache_gb must be > 0 or 'auto'")
            elif _finite_float(transport, "max_cache_gb", "data.transport") <= 0:
                raise ConfigurationError("data.transport.max_cache_gb must be > 0 or 'auto'")
        if (
            "max_free_space_fraction" in transport
            and transport["max_free_space_fraction"] is not None
        ):
            frac = _finite_float(transport, "max_free_space_fraction", "data.transport")
            if not (0.0 < frac <= 0.98):
                raise ConfigurationError(
                    "data.transport.max_free_space_fraction must lie in (0.0, 0.98]"
                )
        if "prefetch_shards" in transport:
            _nonneg_int(transport, "prefetch_shards", "data.transport")
        if "prefetch_workers" in transport:
            _pos_int(transport, "prefetch_workers", "data.transport")
        if "warmup_shards" in transport:
            _nonneg_int(transport, "warmup_shards", "data.transport")
    else:
        raise ConfigurationError("data.transport.kind must be 'local' or 's3'")


def _global_batch_size(train: Mapping[str, Any], world_size: int, sp_size: int) -> int:
    if world_size % sp_size:
        raise ConfigurationError(
            f"distributed.world_size={world_size} must be divisible by "
            f"sequence_parallel_size={sp_size}"
        )
    micro = _pos_int(train, "micro_batch_size", "train")
    accumulation = _pos_int(train, "gradient_accumulation_steps", "train")
    return micro * accumulation * (world_size // sp_size)


def resolve_parallel_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve recipe defaults after overrides, without changing the source mapping."""
    distributed = _mapping(config, "distributed")
    train = _mapping(config, "train")
    sizes = distributed.get("sequence_parallel_size")
    if isinstance(sizes, Mapping):
        mode = _mapping(config, "data").get("shot_mode", "single")
        if mode not in ("single", "multi"):
            raise ConfigurationError("data.shot_mode must be 'single' or 'multi'")
        if set(sizes) != {"single", "multi"}:
            raise ConfigurationError(
                "distributed.sequence_parallel_size must be an integer or a mapping "
                "with single and multi keys"
            )
        for key in sizes:
            _pos_int(sizes, key, "distributed.sequence_parallel_size")
        distributed = {**distributed, "sequence_parallel_size": sizes[mode]}
    if train.get("global_batch_size") == "auto":
        world = _pos_int(distributed, "world_size", "distributed")
        sp = _pos_int(distributed, "sequence_parallel_size", "distributed")
        train = {**train, "global_batch_size": _global_batch_size(train, world, sp)}
    return {**config, "distributed": distributed, "train": train}


def validate_config(config: Mapping[str, Any]) -> RunContract:
    """Validate a solar_video run configuration and return its contract."""

    if not isinstance(config, Mapping):
        raise ConfigurationError("configuration root must be a mapping")
    _reject_forbidden_keys(config)
    _reject_inline_secrets(config)

    schema = _nonempty_str(config, "schema")
    if schema not in SUPPORTED_SCHEMAS:
        raise ConfigurationError(
            f"unsupported schema {schema!r}; expected one of {sorted(SUPPORTED_SCHEMAS)}"
        )
    action = _nonempty_str(config, "action")
    if action not in SUPPORTED_ACTIONS:
        raise ConfigurationError(
            f"unsupported action {action!r}; expected one of {sorted(SUPPORTED_ACTIONS)}"
        )
    _nonempty_str(config, "name")

    model = _mapping(config, "model")
    if _nonempty_str(model, "family", "model") != "solar_video":
        raise ConfigurationError("model.family must be 'solar_video'")
    _nonempty_str(model, "checkpoint_path", "model")

    data = _mapping(config, "data")
    pixel_frames = _pos_int(data, "pixel_frames", "data")
    encoded_latents = _pos_int(data, "encoded_latents", "data")
    height = _pos_int(data, "height", "data")
    width = _pos_int(data, "width", "data")
    latent_channels = _pos_int(data, "latent_channels", "data")
    latent_height = _pos_int(data, "latent_height", "data")
    latent_width = _pos_int(data, "latent_width", "data")
    if (pixel_frames - 5) % 17 != 0 or (pixel_frames - 5) // 17 * 5 + 2 != encoded_latents:
        raise ConfigurationError(
            f"data.pixel_frames={pixel_frames} and encoded_latents={encoded_latents} "
            "violate the 17n+5 <-> 5n+2 VisualVAE temporal contract"
        )
    if height // 16 != latent_height or width // 16 != latent_width:
        raise ConfigurationError("data.height/width must match 16x VisualVAE spatial compression")
    if latent_height % 2 != 0 or latent_width % 2 != 0 or latent_channels != 24:
        raise ConfigurationError("MiniMax-H3 requires 24 latent channels and even latent H/W")

    varlen_raw = data.get("variable_length", False)
    if not isinstance(varlen_raw, bool):
        raise ConfigurationError("data.variable_length must be a boolean")
    if not varlen_raw:
        raise ConfigurationError("solar_video requires data.variable_length=true")
    min_lat_raw = data.get("min_encoded_latents")
    max_lat_raw = data.get("max_encoded_latents")
    min_lat = (
        _validate_latent_frame_bound(min_lat_raw, qualified="data.min_encoded_latents")
        if min_lat_raw is not None
        else 2
    )
    if max_lat_raw is not None:
        max_lat = _validate_latent_frame_bound(max_lat_raw, qualified="data.max_encoded_latents")
        if max_lat < min_lat:
            raise ConfigurationError(
                f"data.max_encoded_latents={max_lat} must be >= data.min_encoded_latents={min_lat}"
            )
    min_pf_raw = data.get("min_pixel_frames")
    max_pf_raw = data.get("max_pixel_frames")
    if min_pf_raw is not None:
        min_pf = _pos_int(data, "min_pixel_frames", "data")
        if min_pf < 5 or (min_pf - 5) % 17 != 0:
            raise ConfigurationError("data.min_pixel_frames must have form 17n+5 (>= 5)")
    if max_pf_raw is not None:
        max_pf = _pos_int(data, "max_pixel_frames", "data")
        if max_pf < 5 or (max_pf - 5) % 17 != 0:
            raise ConfigurationError("data.max_pixel_frames must have form 17n+5 (>= 5)")
        if min_pf_raw is not None and max_pf < int(min_pf_raw):
            raise ConfigurationError("data.max_pixel_frames must be >= data.min_pixel_frames")

    av = data.get("av")
    audio_enabled = False
    if av is not None:
        if not isinstance(av, Mapping):
            raise ConfigurationError("data.av must be a mapping")
        if av.get("profile") != AUDIO_PROFILE or not isinstance(av.get("enabled"), bool):
            raise ConfigurationError(
                f"data.av requires profile={AUDIO_PROFILE!r} and boolean 'enabled'"
            )
        audio_enabled = bool(av["enabled"])

    runtime = _mapping(config, "runtime")
    _nonempty_str(runtime, "output_dir", "runtime")
    mode = model.get("training_mode", "lora")
    if mode not in ("lora", "full"):
        raise ConfigurationError("model.training_mode must be lora or full")
    if mode == "full":
        rank = 0
        if model.get("transformer_device_map") is not None:
            raise ConfigurationError("Full training requires transformer_device_map=null")
    else:
        adapter = _mapping(model, "adapter", "model")
        if adapter.get("type") != "lora" or adapter.get("target") != "block_qkvo_ffn":
            raise ConfigurationError(
                "model.adapter requires type='lora' and target='block_qkvo_ffn'"
            )
        rank = _pos_int(adapter, "rank", "model.adapter")
        alpha = _pos_int(adapter, "alpha", "model.adapter")
        if alpha != rank:
            raise ConfigurationError("model.adapter requires alpha == rank")

    num_frames_per_block = int(model.get("num_frames_per_block", 5))
    if num_frames_per_block != 5:
        raise ConfigurationError("model.num_frames_per_block must be 5")
    _pos_int(model, "max_prior_clean_chunks", "model")
    causal_hist_raw = model.get("causal_training_history", "windowed")
    if not isinstance(causal_hist_raw, str):
        raise ConfigurationError("model.causal_training_history must be 'windowed' or 'full'")
    causal_training_history = causal_hist_raw.strip().lower()
    if causal_training_history not in SUPPORTED_CAUSAL_TRAINING_HISTORIES:
        raise ConfigurationError(
            f"model.causal_training_history={causal_hist_raw!r} must be one of "
            f"{sorted(SUPPORTED_CAUSAL_TRAINING_HISTORIES)}"
        )
    rollout_prior_raw = model.get("rollout_max_prior_clean_chunks")
    if rollout_prior_raw is not None:
        _pos_int(model, "rollout_max_prior_clean_chunks", "model")
    video_sink_raw = model.get("video_sink_latents")
    video_sink_latents = (
        _nonneg_int(model, "video_sink_latents", "model") if video_sink_raw is not None else 0
    )
    if video_sink_latents > 5:
        raise ConfigurationError(
            f"model.video_sink_latents={video_sink_latents} must lie in [0, 5]"
        )

    _validate_assistant_spec(model.get("training_assistant"), field_name="training_assistant")
    config = resolve_parallel_config(config)
    distributed = _mapping(config, "distributed")
    world_size = _pos_int(distributed, "world_size", "distributed")
    sp_size = _pos_int(distributed, "sequence_parallel_size", "distributed")
    train = _mapping(config, "train")
    expected_gbs = _global_batch_size(train, world_size, sp_size)
    if model.get("architecture") == "minimax-h3-33b" and 56 % sp_size:
        raise ConfigurationError(
            f"sequence_parallel_size={sp_size} must divide the 56 MiniMax-H3 attention heads"
        )
    _validate_speedup(train.get("speedup"))
    stage = _nonempty_str(train, "stage", "train")
    if stage not in SUPPORTED_STAGES:
        raise ConfigurationError(
            f"unsupported train.stage {stage!r}, expected stage0p5, stage1, and stage1p5"
        )
    causal_mode = _nonempty_str(train, "causal_mode", "train")
    objective = _nonempty_str(train, "objective", "train")

    valid_combinations = {
        ("stage0p5", "bidirectional", "flow_matching"),
        ("stage1", "teacher_forcing", "flow_matching"),
        ("stage1", "teacher_forcing", "anyflow_forward_map"),
        ("stage1p5", "resampling_forcing", "flow_matching"),
    }
    if (stage, causal_mode, objective) not in valid_combinations:
        raise ConfigurationError(
            f"invalid (stage, causal_mode, objective)=({stage!r}, {causal_mode!r}, {objective!r})"
        )
    if stage in {"stage1", "stage1p5"} and min_lat_raw is not None and min_lat < 7:
        raise ConfigurationError(
            f"{stage} with data.variable_length=true requires data.min_encoded_latents >= 7 "
            "(at least one 5-latent causal chunk)"
        )

    forcing_raw = train.get("forcing_mode")
    forcing_mode: str | None = None
    if stage in {"stage1", "stage1p5"}:
        forcing_mode = "upgraded_df" if forcing_raw is None else str(forcing_raw).strip().lower()
        if forcing_mode not in SUPPORTED_STAGE1_FORCING_MODES:
            raise ConfigurationError(
                f"train.forcing_mode={forcing_raw!r} must be one of "
                f"{sorted(SUPPORTED_STAGE1_FORCING_MODES)}"
            )
    elif forcing_raw is not None:
        raise ConfigurationError("train.forcing_mode is supported only on stage1 and stage1p5")

    target_latents = int(data.get("train_target_latents", encoded_latents))
    if stage in {"stage1", "stage1p5"} and data.get("text_encoding") != "online":
        if target_latents % 5 != 0 or target_latents != encoded_latents - 2:
            raise ConfigurationError(
                f"{stage} requires train_target_latents={encoded_latents - 2} divisible by 5"
            )
    else:
        if target_latents != encoded_latents:
            raise ConfigurationError(
                f"{stage} requires data.train_target_latents == encoded_latents ({encoded_latents})"
            )

    if stage not in {"stage1", "stage1p5"}:
        if causal_training_history != "windowed":
            raise ConfigurationError(
                "model.causal_training_history='full' is supported only on stage1 and stage1p5"
            )
        if rollout_prior_raw is not None:
            raise ConfigurationError(
                "model.rollout_max_prior_clean_chunks is supported only on stage1 and stage1p5"
            )
    if video_sink_latents > 0 and stage not in {"stage1", "stage1p5"}:
        raise ConfigurationError("model.video_sink_latents > 0 requires a causal training stage")

    inv_enabled = _validate_inverse_cfg(train.get("inverse_cfg"), stage=stage, objective=objective)
    t2va_prob_raw = data.get("t2va_prob")
    t2va_prob = _finite_float(data, "t2va_prob", "data") if t2va_prob_raw is not None else 0.0
    if not (0.0 <= t2va_prob <= 1.0):
        raise ConfigurationError("data.t2va_prob must lie in [0.0, 1.0]")
    encoding = data.get("text_encoding", "preencoded")
    shot_mode = data.get("shot_mode", "single")
    if encoding not in ("preencoded", "online"):
        raise ConfigurationError("data.text_encoding must be 'online' or 'preencoded'")
    if shot_mode not in ("single", "multi"):
        raise ConfigurationError("data.shot_mode must be 'single' or 'multi'")
    chunking = data.get("chunking", {})
    if not isinstance(chunking, Mapping) or chunking.get("mode", "fixed") not in (
        "fixed",
        "variable",
    ):
        raise ConfigurationError("data.chunking.mode must be 'fixed' or 'variable'")
    durations = {
        "duration_sec": 5.0,
        "min_duration_sec": 10.0,
        "max_duration_sec": 15.0,
        **chunking,
    }
    for key in ("duration_sec", "min_duration_sec", "max_duration_sec"):
        if _finite_float(durations, key, "data.chunking") <= 0:
            raise ConfigurationError(f"data.chunking.{key} must be positive")
    if chunking.get("mode", "fixed") == "fixed" and durations["duration_sec"] < 1 / 24:
        raise ConfigurationError("data.chunking.duration_sec must span at least one frame")
    if float(durations["min_duration_sec"]) > float(durations["max_duration_sec"]):
        raise ConfigurationError("data.chunking.min_duration_sec exceeds max_duration_sec")
    if encoding == "preencoded":
        if shot_mode == "multi" or chunking:
            raise ConfigurationError("Segmented training requires data.text_encoding=online")
        inv = train.get("inverse_cfg") or {}
        if (
            inv_enabled
            and (t2va_prob > 0 or str(inv.get("uncond_mode")).strip().lower() == "cached_empty")
            and not inv.get("uncond_cache_path")
        ):
            raise ConfigurationError(
                "Preencoded T2VA or cached_empty with inverse CFG requires "
                "train.inverse_cfg.uncond_cache_path"
            )
    if model.get("training_assistant") is not None and inv_enabled:
        raise ConfigurationError(
            "model.training_assistant and train.inverse_cfg are mutually exclusive"
        )
    if model.get("critic_training_assistant") is not None:
        raise ConfigurationError("solar_video does not use a critic training assistant")

    if stage == "stage1p5":
        from solar.backends.solar_video.training.resampling_forcing import (
            parse_resampling_forcing_config,
        )

        parse_resampling_forcing_config(train.get("resampling_forcing"), require_enabled=True)

    if train.get("long_rollout") or runtime.get("remote_sync"):
        raise ConfigurationError("solar_video does not support long_rollout or remote_sync")

    if audio_enabled:
        weight = _finite_float(train, "audio_loss_weight", "train")
        if weight <= 0:
            raise ConfigurationError(
                "train.audio_loss_weight must be > 0 when data.av.enabled=true"
            )
        _nonempty_str(data, "silence_latents_path", "data")

    if "shuffle_mode" in data and data["shuffle_mode"] is not None:
        smode = _nonempty_str(data, "shuffle_mode", "data").lower()
        if smode not in SUPPORTED_SHUFFLE_MODES:
            raise ConfigurationError(
                f"data.shuffle_mode={data['shuffle_mode']!r} must be one of "
                f"{sorted(SUPPORTED_SHUFFLE_MODES)}"
            )
    if "active_shard_window" in data and data["active_shard_window"] is not None:
        _pos_int(data, "active_shard_window", "data")

    _nonempty_str(data, "index_root", "data")
    if "resolutions" not in data:
        _nonempty_str(data, "train_index", "data")
    _nonempty_str(data, "test_index", "data")
    transport = _mapping(data, "transport", "data")
    _validate_transport(transport)

    checkpoint = _mapping(config, "checkpoint")
    _pos_int(train, "max_steps", "train")
    micro_bsz = _pos_int(train, "micro_batch_size", "train")
    packing_contract = _validate_sequence_packing(
        train.get("sequence_packing"),
        action=action,
        stage=stage,
        sp_size=sp_size,
        micro_batch_size=micro_bsz,
    )
    validate_window_sampling(data, packing=packing_contract is not None)
    whole = train.get("whole_group_causal", False)
    if not isinstance(whole, bool):
        raise ConfigurationError("train.whole_group_causal must be a boolean")
    if whole:
        pack = train.get("sequence_packing") or {}
        if not (
            stage == "stage1"
            and forcing_mode == "single_chunk_tf"
            and objective == "flow_matching"
            and shot_mode == "multi"
            and encoding == "online"
        ):
            raise ConfigurationError(
                "Whole-group attention requires online multi-shot Stage 1 single_chunk_tf"
            )
        if not (
            causal_training_history == "full"
            and data.get("window_sampling", "rotate" if "resolutions" in data else "prefix")
            == "prefix"
            and not video_sink_latents
            and rollout_prior_raw is None
            and pack.get("oversize_policy", "error") == "error"
            and packing_contract is not None
        ):
            raise ConfigurationError(
                "Whole-group attention requires full prefix history and oversize_policy=error"
            )
        if (train.get("resampling_forcing") or {}).get("enabled"):
            raise ConfigurationError("Whole-group attention cannot resample clean history")
    smoke = train.get("smoke_largest_window", False)
    if not isinstance(smoke, bool) or (
        smoke
        and (
            not whole
            or (data.get("long") or {}).get("enabled")
            or micro_bsz != 1
            or train.get("gradient_accumulation_steps") != 1
        )
    ):
        raise ConfigurationError("train.smoke_largest_window requires one whole-group microbatch")
    if smoke and (checkpoint.get("resume_from") or pack.get("max_samples_per_pack", 1) != 1):
        raise ConfigurationError("Smoke requires one sample per pack and a fresh run")
    if _pos_int(train, "global_batch_size", "train") != expected_gbs:
        raise ConfigurationError(
            f"train.global_batch_size={train['global_batch_size']} != "
            f"micro_batch_size * grad_accum * (world_size / sp_size) = {expected_gbs}"
        )
    fsdp_raw = train.get("fsdp")
    if fsdp_raw is not None:
        if not isinstance(fsdp_raw, Mapping):
            raise ConfigurationError("train.fsdp must be a mapping")
        if "checkpoint_every_n_blocks" in fsdp_raw:
            _pos_int(fsdp_raw, "checkpoint_every_n_blocks", "train.fsdp")
    opt = _mapping(train, "optimizer", "train")
    if _finite_float(opt, "learning_rate", "train.optimizer") <= 0:
        raise ConfigurationError("train.optimizer.learning_rate must be > 0")
    if "gradient_clip" in opt and _finite_float(opt, "gradient_clip", "train.optimizer") <= 0:
        raise ConfigurationError("gradient_clip must be finite and positive")
    _nonneg_int(opt, "warmup_steps", "train.optimizer")
    _pos_int(checkpoint, "save_every_steps", "checkpoint")
    ema = _mapping(checkpoint, "ema", "checkpoint")
    if not isinstance(ema.get("enabled"), bool):
        raise ConfigurationError("checkpoint.ema.enabled must be a boolean")
    if ema["enabled"]:
        decay = _finite_float(ema, "decay", "checkpoint.ema")
        if not (0.0 < decay < 1.0):
            raise ConfigurationError("checkpoint.ema.decay must lie in (0, 1)")
    if checkpoint.get("stop_after_step") is not None and (
        _pos_int(checkpoint, "stop_after_step", "checkpoint") > train["max_steps"]
    ):
        raise ConfigurationError("checkpoint.stop_after_step exceeds train.max_steps")
    if checkpoint.get("resume_from") is not None:
        _nonempty_str(checkpoint, "resume_from", "checkpoint")
    if type(checkpoint.get("save_optimizer", True)) is not bool:
        raise ConfigurationError("checkpoint.save_optimizer must be a boolean")
    if mode == "lora" and (fsdp_raw or {}).get("shard_trainable_params"):
        raise ConfigurationError("LoRA training requires replicated adapter parameters")
    init_cfg = checkpoint.get("initialization")
    if init_cfg is not None:
        if not isinstance(init_cfg, Mapping):
            raise ConfigurationError("checkpoint.initialization must be a mapping")
        if stage == "stage0p5" and model.get("training_assistant") is not None:
            raise ConfigurationError(
                "fresh stage0p5 with training_assistant cannot specify checkpoint.initialization"
            )
        required_roles = {"student"}
        if not required_roles.issubset(set(init_cfg)):
            raise ConfigurationError(
                f"{stage} checkpoint.initialization requires roles {sorted(required_roles)}"
            )
        for role, spec in init_cfg.items():
            if role not in {"student", "ema"}:
                raise ConfigurationError(f"unknown initialization role {role!r}")
            if not isinstance(spec, Mapping):
                raise ConfigurationError(f"checkpoint.initialization.{role} must be a mapping")
            _nonempty_str(spec, "path", f"checkpoint.initialization.{role}")
            if spec.get("weight_source") not in {"live", "ema"}:
                raise ConfigurationError(
                    f"checkpoint.initialization.{role}.weight_source must be 'live' or 'ema'"
                )
            if spec.get("stage") not in SUPPORTED_STAGES:
                raise ConfigurationError(
                    f"checkpoint.initialization.{role}.stage must be in {sorted(SUPPORTED_STAGES)}"
                )
    elif (stage == "stage1p5" or (stage == "stage1" and mode == "lora")) and not checkpoint.get(
        "resume_from"
    ):
        raise ConfigurationError(
            f"{stage} requires checkpoint.initialization or checkpoint.resume_from"
        )
    validation = _mapping(config, "validation")
    _pos_int(validation, "sample_count", "validation")
    if "media_samples_per_mode" in validation:
        count = _nonneg_int(validation, "media_samples_per_mode", "validation")
        if count and (not audio_enabled or validation.get("fps", 24) != 24):
            raise ConfigurationError("H3 media validation requires stereo audio and 24 fps")
    passes = validation.get("passes", ["live", "ema"])
    if (
        not isinstance(passes, list)
        or not passes
        or any(x not in ("live", "ema") for x in passes)
        or len(set(passes)) != len(passes)
    ):
        raise ConfigurationError("validation.passes requires distinct live or ema entries")
    val_decode = int(
        validation.get("decode_latents", validation.get("latent_frames", encoded_latents))
    )
    if (val_decode - 2) % 5 != 0:
        raise ConfigurationError("validation decode_latents/latent_frames must have form 5n+2")
    if stage in {"stage1", "stage1p5"} and "rollout_latents" in validation:
        val_rollout = _pos_int(validation, "rollout_latents", "validation")
        if val_rollout != val_decode + 3 or val_rollout % 5 != 0:
            raise ConfigurationError(
                "validation.rollout_latents must equal decode_latents + 3 and be divisible by 5"
            )

    return RunContract(
        action=action,
        stage=stage,
        causal_mode=causal_mode,
        objective=objective,
        pixel_frames=pixel_frames,
        encoded_latents=encoded_latents,
        train_target_latents=target_latents,
        sequence_parallel_size=sp_size,
        adapter_rank=rank,
        audio_enabled=audio_enabled,
        variable_length_data=True,
        sequence_packing=packing_contract,
        forcing_mode=forcing_mode,
    )


__all__ = [
    "AUDIO_PROFILE",
    "FORBIDDEN_LEGACY_KEYS",
    "SUPPORTED_ACTIONS",
    "SUPPORTED_PACKING_STRATEGIES",
    "SUPPORTED_SCHEMAS",
    "SUPPORTED_SHUFFLE_MODES",
    "SUPPORTED_SPEEDUP_KEYS",
    "SUPPORTED_STAGE1_FORCING_MODES",
    "SUPPORTED_STAGES",
    "RunContract",
    "SequencePackingContract",
    "resolve_parallel_config",
    "validate_config",
]
