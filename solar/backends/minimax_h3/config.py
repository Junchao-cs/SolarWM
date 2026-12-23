"""Strict validation for the released H3 Stage0.5, AnyFlow and SGF profiles."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from solar.data import resolve_index_path
from solar.errors import ConfigurationError

from .camera import h3_fused_prope_contract
from .codec import H3_PREENCODE_VERSION
from .geometry import validate_stage0p5_geometry


@dataclass(frozen=True)
class H3RunContract:
    """Resolved fields that identify the supported H3 configuration."""

    action: str
    stage: str
    pixel_frames: int
    encoded_latents: int
    sequence_parallel_size: int
    adapter_rank: int
    camera_translation_transform: str
    data_input_mode: str


def _mapping(config: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = config.get(key)
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{key} must be a mapping")
    return value


def _required(mapping: Mapping[str, Any], key: str, path: str) -> Any:
    if key not in mapping:
        raise ConfigurationError(f"{path}.{key} is required")
    return mapping[key]


def _equal(mapping: Mapping[str, Any], key: str, expected: Any, path: str) -> None:
    observed = _required(mapping, key, path)
    if isinstance(expected, bool):
        matches = observed is expected
    elif isinstance(expected, int):
        matches = (
            isinstance(observed, int) and not isinstance(observed, bool) and observed == expected
        )
    elif isinstance(expected, float):
        matches = (
            isinstance(observed, (int, float))
            and not isinstance(observed, bool)
            and float(observed) == expected
        )
    else:
        matches = observed == expected
    if not matches:
        raise ConfigurationError(f"{path}.{key} must be {expected!r}, got {observed!r}")


def _positive_int(mapping: Mapping[str, Any], key: str, path: str) -> int:
    value = _required(mapping, key, path)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigurationError(f"{path}.{key} must be a positive integer")
    return value


def _number(mapping: Mapping[str, Any], key: str, path: str) -> float:
    value = _required(mapping, key, path)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{path}.{key} must be numeric")
    return float(value)


def _close(mapping: Mapping[str, Any], key: str, expected: float, path: str) -> None:
    observed = _number(mapping, key, path)
    if abs(observed - expected) > 1e-12:
        raise ConfigurationError(f"{path}.{key} must be {expected}, got {observed}")


def _nonempty_path(mapping: Mapping[str, Any], key: str, path: str) -> str:
    value = _required(mapping, key, path)
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{path}.{key} must be a non-empty path")
    return value


def _validate_model(
    model: Mapping[str, Any], *, action: str, input_mode: str, stage: str = "stage0p5"
) -> None:
    if "checkpoint_digest" in model:
        raise ConfigurationError(
            "model does not support removed content-digest fields: ['checkpoint_digest']"
        )
    family = str(_required(model, "family", "model")).strip().lower()
    if family not in {"minimax_h3", "minimax-h3"}:
        raise ConfigurationError(f"model.family must select MiniMax-H3, got {family!r}")
    _nonempty_path(model, "checkpoint_path", "model")
    if action == "preencode":
        codec_identity = str(_required(model, "codec_identity", "model")).strip()
        if not codec_identity:
            raise ConfigurationError("model.codec_identity must be non-empty")
    for key, expected in (
        ("architecture", "minimax-h3-33b"),
        ("torch_dtype", "bfloat16"),
        ("camera_attention_mode", "fused_prope"),
        ("camera_intrinsics_mode", "wan_fixed"),
    ):
        _equal(model, key, expected, "model")
    from .camera import is_valid_h3_camera_translation_transform

    transform = str(_required(model, "camera_translation_transform", "model")).strip().lower()
    if not is_valid_h3_camera_translation_transform(transform):
        raise ConfigurationError(
            "model.camera_translation_transform must be 'logd4', 'linear', or 'linear_d<C>', "
            f"got {transform!r}"
        )
    for key, expected in (
        ("attention_head_dim", 128),
        ("camera_prope_head_dim_start", 96),
        ("camera_prope_head_dim_end", 128),
        ("latent_channels", 24),
        ("latent_height", 48),
        ("latent_width", 84),
        ("rows_per_latent", 1008),
        ("num_frames_per_block", 5),
    ):
        _equal(model, key, expected, "model")
    if stage in {"stage1", "stage1p5"} and action != "preencode":
        max_prior = _required(model, "max_prior_clean_chunks", "model")
        if isinstance(max_prior, bool) or not isinstance(max_prior, int) or max_prior not in {5, 8}:
            raise ConfigurationError(
                f"model.max_prior_clean_chunks must be 5 or 8 on {stage}, got {max_prior!r}"
            )
    else:
        _equal(model, "max_prior_clean_chunks", 5, "model")
    if action == "preencode":
        return
    for key, expected in (
        ("training_mode", "lora"),
        ("transformer_subfolder", "transformer"),
        ("transformer_device_map", None),
        ("attention_backend", "flex" if stage in {"stage1", "stage1p5", "stage2"} else "flash"),
        ("load_conditioners", False),
    ):
        _equal(model, key, expected, "model")
    adapter = _mapping(model, "adapter")
    for key, expected in (
        ("type", "lora"),
        ("target", "block_qkvo_ffn"),
        ("rank", 384),
        ("alpha", 384),
        ("dropout", 0.0),
        ("bias", "none"),
        ("dtype", "bfloat16"),
        ("expected_target_linear_modules", 312),
        ("expected_trainable_parameters", 2_075_394_048),
    ):
        _equal(adapter, key, expected, "model.adapter")


def _validate_data(
    data: Mapping[str, Any],
    *,
    action: str,
    stage: str = "stage0p5",
    audio_enabled: bool = False,
    event_enabled: bool = False,
) -> str:
    input_mode = str(_required(data, "input_mode", "data")).strip().lower()
    allowed = {"raw"} if action == "preencode" else {"preencoded"}
    if input_mode not in allowed:
        raise ConfigurationError(
            f"MiniMax-H3 {action} data.input_mode must be one of {sorted(allowed)!r}; "
            f"got {input_mode!r}"
        )
    transport = _mapping(data, "transport")
    kind = str(_required(transport, "kind", "data.transport")).strip().lower()
    if kind not in {"local", "gcs"}:
        raise ConfigurationError("data.transport.kind must be local or gcs")
    root = _nonempty_path(transport, "root", "data.transport")
    if kind == "local":
        if not root.startswith("/"):
            raise ConfigurationError("local data.transport.root must be absolute")
        if data.get("index_root") is not None:
            index_root = _nonempty_path(data, "index_root", "data")
            if not index_root.startswith("/"):
                raise ConfigurationError("data.index_root must be absolute")
    else:
        if not root.startswith("gs://"):
            raise ConfigurationError("gcs data.transport.root must be a gs:// URI")
        cache_dir = _nonempty_path(transport, "cache_dir", "data.transport")
        if not cache_dir.startswith("/"):
            raise ConfigurationError("data.transport.cache_dir must be absolute")
        if _number(transport, "cache_max_gib", "data.transport") <= 0:
            raise ConfigurationError("data.transport.cache_max_gib must be positive")
        index_root = _nonempty_path(data, "index_root", "data")
        if not index_root.startswith("/"):
            raise ConfigurationError(
                "gcs transport requires absolute data.index_root for staged controls"
            )
    index_fields = ("index",) if action == "preencode" else ("train_index", "test_index")
    for field in index_fields:
        _nonempty_path(data, field, "data")
        try:
            resolve_index_path(data, field)
        except Exception as exc:
            raise ConfigurationError(f"cannot resolve data.{field}: {exc}") from exc
    for key, expected in (
        ("pixel_frames", 158),
        ("encoded_latents", 47),
        ("train_target_latents", 45 if stage in {"stage1", "stage1p5"} else 47),
        ("height", 768),
        ("width", 1344),
        ("latent_channels", 24),
        ("latent_height", 48),
        ("latent_width", 84),
        ("frame_sampling", "contiguous"),
        ("source_fps_policy", "audit_only"),
        ("random_start", False),
        ("resolution_label", "default"),
    ):
        _equal(data, key, expected, "data")
    for guard_key in ("max_relative_translation", "max_camera_absolute_value"):
        guard_val = _number(data, guard_key, "data")
        if not math.isfinite(guard_val) or guard_val <= 0.0:
            raise ConfigurationError(f"data.{guard_key} must be finite and positive")
    validate_stage0p5_geometry(
        pixel_frames=int(data["pixel_frames"]),
        encoded_latents=int(data["encoded_latents"]),
        height=int(data["height"]),
        width=int(data["width"]),
        latent_channels=int(data["latent_channels"]),
        latent_height=int(data["latent_height"]),
        latent_width=int(data["latent_width"]),
    )
    if action == "train":
        workers = data.get("num_workers", 1)
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ConfigurationError("data.num_workers must be a positive integer")
        if data.get("prefetch_factor") is not None:
            prefetch = data["prefetch_factor"]
            if isinstance(prefetch, bool) or not isinstance(prefetch, int) or prefetch < 1:
                raise ConfigurationError("data.prefetch_factor must be a positive integer")
        shard_prefetch = data.get("gcs_prefetch_shards", 0)
        if (
            isinstance(shard_prefetch, bool)
            or not isinstance(shard_prefetch, int)
            or shard_prefetch < 0
        ):
            raise ConfigurationError("data.gcs_prefetch_shards must be a non-negative integer")
    if input_mode == "preencoded":
        from .audio import CAMERA_AUDIO_VERSION

        has_av_toggle = isinstance(data.get("av"), Mapping)
        if action == "infer" and has_av_toggle and not audio_enabled and not event_enabled:
            if data.get("preencode_version") not in {H3_PREENCODE_VERSION, CAMERA_AUDIO_VERSION}:
                raise ConfigurationError(
                    f"data.preencode_version must be {H3_PREENCODE_VERSION!r} or "
                    f"{CAMERA_AUDIO_VERSION!r}"
                )
        else:
            _equal(
                data,
                "preencode_version",
                CAMERA_AUDIO_VERSION if audio_enabled or event_enabled else H3_PREENCODE_VERSION,
                "data",
            )
        _equal(data, "dataset_name", "h3_preencoded_wds", "data")
        _nonempty_path(data, "silence_latents_path", "data")
        _nonempty_path(data, "encoder_contract_path", "data")
    else:
        _equal(data, "fixed_start_from_index", True, "data")
    return input_mode


def _validate_route(
    train: Mapping[str, Any],
    *,
    audio_enabled: bool = False,
    action: str = "train",
    allow_audio_recipe_fields: bool = False,
) -> None:
    from solar.config.routes import resolve_route, supported_routes

    if "speedup" in train and type(train["speedup"]) is not bool:
        raise ConfigurationError("train.speedup must be a boolean")
    route = resolve_route({"model": {"family": "minimax_h3"}, "train": train})
    if route not in supported_routes():
        raise ConfigurationError(f"unsupported H3 training route {route.key}")
    if "critic_warmup_steps" in train:
        warmup = train["critic_warmup_steps"]
        if (
            route.stage != "stage2"
            or not audio_enabled
            or isinstance(warmup, bool)
            or not isinstance(warmup, int)
            or warmup < 0
        ):
            raise ConfigurationError(
                "train.critic_warmup_steps requires a non-negative integer on audio Stage2"
            )
    if "student_sink_video_latents" in train:
        count = train["student_sink_video_latents"]
        if type(count) is not int or count not in (0, 3):
            raise ConfigurationError("train.student_sink_video_latents must be 0 or 3")
    audio_stage2_keys = (
        "student_sink_video_latents",
        "critic_warmup_min",
        "critic_warmup_max",
        "critic_warmup_window",
        "critic_warmup_improvement",
        "audio_ramp_student_steps",
        "gt_prefix_prob",
        "gt_prefix_min_chunks",
        "gt_prefix_max_chunks",
    )
    for key in audio_stage2_keys:
        if key in train and (
            route.stage != "stage2" or (not audio_enabled and not allow_audio_recipe_fields)
        ):
            raise ConfigurationError(f"train.{key} is only supported on audio Stage2")
    if route.stage == "stage2" and audio_enabled:
        if "critic_warmup_min" in train or "critic_warmup_max" in train:
            if "critic_warmup_min" not in train or "critic_warmup_max" not in train:
                raise ConfigurationError(
                    "train.critic_warmup_min and train.critic_warmup_max must be set together"
                )
            w_min = train["critic_warmup_min"]
            w_max = train["critic_warmup_max"]
            if (
                isinstance(w_min, bool)
                or isinstance(w_max, bool)
                or not isinstance(w_min, int)
                or not isinstance(w_max, int)
                or w_min < 0
                or w_max < w_min
            ):
                raise ConfigurationError(
                    "train.critic_warmup_min/max require integers satisfying 0 <= min <= max"
                )
        if "critic_warmup_window" in train:
            window = train["critic_warmup_window"]
            if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
                raise ConfigurationError("train.critic_warmup_window must be a positive integer")
        if "critic_warmup_improvement" in train:
            imp = train["critic_warmup_improvement"]
            if (
                isinstance(imp, bool)
                or not isinstance(imp, (int, float))
                or not math.isfinite(imp)
                or not 0.0 < float(imp) < 1.0
            ):
                raise ConfigurationError(
                    "train.critic_warmup_improvement must be a finite number in (0, 1)"
                )
        if "audio_ramp_student_steps" in train:
            ramp = train["audio_ramp_student_steps"]
            if isinstance(ramp, bool) or not isinstance(ramp, int) or ramp < 0:
                raise ConfigurationError(
                    "train.audio_ramp_student_steps must be a non-negative integer"
                )
        if "gt_prefix_prob" in train:
            prob = train["gt_prefix_prob"]
            if (
                isinstance(prob, bool)
                or not isinstance(prob, (int, float))
                or not math.isfinite(prob)
                or not 0.0 <= float(prob) <= 1.0
            ):
                raise ConfigurationError("train.gt_prefix_prob must be a finite number in [0, 1]")
        if "gt_prefix_min_chunks" in train or "gt_prefix_max_chunks" in train:
            lo = train.get("gt_prefix_min_chunks", 1)
            hi = train.get("gt_prefix_max_chunks", 2)
            if (
                isinstance(lo, bool)
                or isinstance(hi, bool)
                or not isinstance(lo, int)
                or not isinstance(hi, int)
                or not 1 <= lo <= hi <= 9
            ):
                raise ConfigurationError(
                    "train.gt_prefix_min_chunks/max_chunks require integers in 1 <= min <= max <= 9"
                )
    if "resampling_forcing" in train and train["resampling_forcing"] is not None:
        if route.stage != "stage1p5":
            raise ConfigurationError("train.resampling_forcing is supported only on Stage1.5")
        from .resampling_forcing import parse_resampling_forcing_config

        parse_resampling_forcing_config(
            train["resampling_forcing"], require_enabled=(action == "train")
        )
    elif route.stage == "stage1p5" and action == "train":
        raise ConfigurationError("Stage1.5 training requires train.resampling_forcing")
    if route.stage == "stage1" and route.objective == "anyflow_forward_map":
        for key, expected in (
            ("anyflow_gate", 0.25),
            ("deltatime_type", "r"),
            ("finite_difference_epsilon", 5.0),
            ("diffusion_ratio", 0.5),
            ("consistency_ratio", 0.25),
            ("weight_type", "gaussian"),
        ):
            _equal(train, key, expected, "train")
    elif route.stage == "stage2":
        for key, expected in (
            ("critic_updates_per_student", 5),
            ("num_denoising_steps", 4),
            ("per_rank_exit_step", True),
            ("last_step_only", False),
            ("match_context", True),
            ("cache_mode", "exit"),
            ("tail_camera_policy", "repeat_last_latent"),
            ("score_min_sigma", 0.02),
            ("score_max_sigma", 0.98),
        ):
            _equal(train, key, expected, "train")
        if action == "infer" and allow_audio_recipe_fields and not audio_enabled:
            if train.get("audio_condition_policy") not in {
                "joint_generated",
                "fixed_noised_silence_per_rollout",
            }:
                raise ConfigurationError(
                    "train.audio_condition_policy must be 'joint_generated' or "
                    "'fixed_noised_silence_per_rollout'"
                )
        else:
            _equal(
                train,
                "audio_condition_policy",
                "joint_generated" if audio_enabled else "fixed_noised_silence_per_rollout",
                "train",
            )


def _validate_training(
    train: Mapping[str, Any],
    distributed: Mapping[str, Any],
    *,
    audio_enabled: bool = False,
    event_enabled: bool = False,
    memory_enabled: bool = False,
    long_enabled: bool = False,
) -> None:
    stage = str(train["stage"])
    sgf = stage == "stage2"
    if "speedup" in train and type(train["speedup"]) is not bool:
        raise ConfigurationError("train.speedup must be a boolean")
    for key, expected in (
        ("precision", "bfloat16"),
        ("micro_batch_size", 1),
    ):
        _equal(train, key, expected, "train")
    stage1_audio_tf = (
        stage in {"stage1", "stage1p5"}
        and audio_enabled
        and str(train.get("objective", "")).strip() == "flow_matching"
    )
    accum = _positive_int(train, "gradient_accumulation_steps", "train")
    if accum != 1 and not (memory_enabled and stage1_audio_tf and accum == 2):
        raise ConfigurationError(
            "train.gradient_accumulation_steps must be 1, or 2 for Memory TF-FM"
        )
    if (stage == "stage0p5" or stage1_audio_tf) and audio_enabled:
        for shift_key in ("video_timestep_shift", "audio_timestep_shift"):
            shift_val = _number(train, shift_key, "train")
            if not math.isfinite(shift_val) or shift_val <= 0:
                raise ConfigurationError(f"train.{shift_key} must be finite and positive")
        kna = _number(train, "keyframe_noise_augmentation", "train")
        if not math.isfinite(kna) or not (0.0 < kna <= 1.0):
            raise ConfigurationError("train.keyframe_noise_augmentation must be in (0, 1]")
    else:
        for key, expected in (
            ("video_timestep_shift", 12.0),
            ("audio_timestep_shift", 3.0),
            ("keyframe_noise_augmentation", 0.999),
        ):
            _equal(train, key, expected, "train")
    if "coupled_av_timesteps" in train and (
        (stage != "stage0p5" and not stage1_audio_tf)
        or type(train["coupled_av_timesteps"]) is not bool
        or (stage1_audio_tf and train["coupled_av_timesteps"] is not True)
    ):
        raise ConfigurationError(
            "train.coupled_av_timesteps must be a bool on Stage0.5 or true on audio Stage1 TF"
        )
    if "timestep_min_sigma" in train or "timestep_max_sigma" in train:
        if stage != "stage0p5" and not stage1_audio_tf:
            raise ConfigurationError(
                "train.timestep_min/max_sigma are supported only on Stage0.5 or audio Stage1 TF"
            )
        t_min = float(train.get("timestep_min_sigma", 0.0))
        t_max = float(train.get("timestep_max_sigma", 1.0))
        if (
            type(train.get("timestep_min_sigma", 0.0)) is bool
            or type(train.get("timestep_max_sigma", 1.0)) is bool
            or not (math.isfinite(t_min) and math.isfinite(t_max) and 0.0 <= t_min < t_max <= 1.0)
        ):
            raise ConfigurationError(
                "train.timestep_min_sigma / timestep_max_sigma must satisfy 0 <= min < max <= 1"
            )
    if "audio_loss_normalization" in train:
        norm_mode = train["audio_loss_normalization"]
        if (
            stage not in {"stage0p5", "stage1", "stage1p5"}
            or not audio_enabled
            or norm_mode not in {"supervised_mean", "sample_mean"}
        ):
            raise ConfigurationError(
                "train.audio_loss_normalization must be 'supervised_mean' or 'sample_mean' "
                "on audio Stage0.5/Stage1"
            )
    inv_enabled = False
    if "inverse_cfg" in train and train["inverse_cfg"] is not None:
        if stage != "stage0p5" and not stage1_audio_tf:
            raise ConfigurationError(
                "train.inverse_cfg is supported only on Stage0.5 or audio Stage1 TF"
            )
        inv = _mapping(train, "inverse_cfg")
        allowed_inv = {
            "enabled",
            "scale",
            "audio_scale",
            "sigma_min",
            "drop_text_prob",
            "uncond_mode",
            "uncond_prompt_path",
        }
        unknown_inv = set(inv) - allowed_inv
        if unknown_inv:
            raise ConfigurationError(f"unknown train.inverse_cfg keys: {sorted(unknown_inv)}")
        inv_enabled = inv.get("enabled")
        if type(inv_enabled) is not bool:
            raise ConfigurationError("train.inverse_cfg.enabled must be a boolean")
        if inv_enabled:
            scale = _number(inv, "scale", "train.inverse_cfg")
            if not math.isfinite(scale) or scale <= 1.0:
                raise ConfigurationError("train.inverse_cfg.scale must be finite and > 1.0")
            audio_scale = (
                scale
                if inv.get("audio_scale") is None
                else _number(inv, "audio_scale", "train.inverse_cfg")
            )
            if not math.isfinite(audio_scale) or audio_scale < 1.0:
                raise ConfigurationError("train.inverse_cfg.audio_scale must be finite and >= 1.0")
            sigma_min = (
                0.15
                if inv.get("sigma_min") is None
                else _number(inv, "sigma_min", "train.inverse_cfg")
            )
            if not math.isfinite(sigma_min) or not (0.0 <= sigma_min < 1.0):
                raise ConfigurationError("train.inverse_cfg.sigma_min must be in [0, 1)")
            drop_prob = (
                0.0
                if inv.get("drop_text_prob") is None
                else _number(inv, "drop_text_prob", "train.inverse_cfg")
            )
            if not math.isfinite(drop_prob) or not (0.0 <= drop_prob < 1.0):
                raise ConfigurationError("train.inverse_cfg.drop_text_prob must be in [0, 1)")
            raw_mode = inv.get("uncond_mode")
            if raw_mode is None:
                uncond_mode = (
                    "cached_empty" if inv.get("uncond_prompt_path") is not None else "image_only"
                )
            else:
                uncond_mode = str(raw_mode).strip().lower()
            if uncond_mode not in {"image_only", "cached_empty"}:
                raise ConfigurationError(
                    "train.inverse_cfg.uncond_mode must be 'image_only' or 'cached_empty'"
                )
            if uncond_mode == "cached_empty":
                _nonempty_path(inv, "uncond_prompt_path", "train.inverse_cfg")
            elif inv.get("uncond_prompt_path") is not None:
                raise ConfigurationError(
                    "train.inverse_cfg.uncond_prompt_path must be omitted or null when "
                    "uncond_mode is 'image_only'"
                )
    if not audio_enabled:
        _equal(train, "audio_loss_weight", 0.0, "train")
    optimizer = _mapping(train, "optimizer")
    _equal(optimizer, "name", "fp32_master_adamw", "train.optimizer")
    if (
        (stage == "stage0p5" and (audio_enabled or inv_enabled))
        or (stage in {"stage1", "stage1p5"} and (audio_enabled or event_enabled))
        or (stage == "stage2" and long_enabled)
    ):
        learning_rate = _number(optimizer, "learning_rate", "train.optimizer")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ConfigurationError("train.optimizer.learning_rate must be finite and positive")
        warmup = _required(optimizer, "warmup_steps", "train.optimizer")
        if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
            raise ConfigurationError("train.optimizer.warmup_steps must be a non-negative integer")
        flexible_opt = stage in {"stage0p5", "stage1p5"} or (stage1_audio_tf and inv_enabled)
        if flexible_opt:
            betas = optimizer.get("betas", [0.9, 0.95])
            if (
                not isinstance(betas, (list, tuple))
                or len(betas) != 2
                or any(
                    type(b) is bool
                    or not isinstance(b, (int, float))
                    or not (0.0 <= float(b) < 1.0)
                    for b in betas
                )
            ):
                raise ConfigurationError("train.optimizer.betas must be two floats in [0, 1)")
            eps = float(optimizer.get("epsilon", 1e-8))
            wd = float(optimizer.get("weight_decay", 0.01))
            clip = float(optimizer.get("gradient_clip", 1.0))
            min_lr_ratio = float(optimizer.get("min_lr_ratio", 0.1))
            if not math.isfinite(eps) or eps <= 0:
                raise ConfigurationError("train.optimizer.epsilon must be positive and finite")
            if not math.isfinite(wd) or wd < 0:
                raise ConfigurationError("train.optimizer.weight_decay must be non-negative")
            if not math.isfinite(clip) or clip <= 0:
                raise ConfigurationError(
                    "train.optimizer.gradient_clip must be positive and finite"
                )
            if not math.isfinite(min_lr_ratio) or not (0.0 < min_lr_ratio <= 1.0):
                raise ConfigurationError("train.optimizer.min_lr_ratio must be in (0, 1]")
    else:
        flexible_opt = False
        for key, expected in (
            (
                "learning_rate",
                {"stage0p5": 1e-4, "stage1": 3e-5, "stage1p5": 5e-5, "stage2": 2e-6}[stage],
            ),
            (
                "warmup_steps",
                {"stage0p5": 500, "stage1": 1000, "stage1p5": 300, "stage2": 0}[stage],
            ),
        ):
            _equal(optimizer, key, expected, "train.optimizer")
    if not flexible_opt and stage != "stage0p5":
        for key, expected in (
            ("betas", [0.0, 0.999] if sgf else [0.9, 0.95]),
            ("epsilon", 1e-8),
            ("weight_decay", 0.0 if sgf else 0.01),
            ("gradient_clip", 10.0 if sgf else 1.0),
            ("min_lr_ratio", 1.0 if sgf else 0.1),
        ):
            _equal(optimizer, key, expected, "train.optimizer")
    if sgf:
        critic = _mapping(train, "critic_optimizer")
        for key, value in optimizer.items():
            if key == "learning_rate" and audio_enabled:
                critic_lr = _number(critic, "learning_rate", "train.critic_optimizer")
                if not math.isfinite(critic_lr) or critic_lr <= 0:
                    raise ConfigurationError(
                        "train.critic_optimizer.learning_rate must be finite and positive"
                    )
            else:
                _equal(
                    critic,
                    key,
                    4e-7 if key == "learning_rate" else value,
                    "train.critic_optimizer",
                )
    fsdp = _mapping(train, "fsdp")
    for key, expected in (
        ("sharding_strategy", "HYBRID_SHARD" if sgf else "FULL_SHARD"),
        ("activation_checkpointing", True),
        ("preserve_checkpoint_dtype", True),
        ("param_dtype", None),
        ("reduce_dtype", "float32"),
        ("buffer_dtype", None),
    ):
        _equal(fsdp, key, expected, "train.fsdp")

    world_size = _positive_int(distributed, "world_size", "distributed")
    sequence_parallel = _positive_int(distributed, "sequence_parallel_size", "distributed")
    _equal(distributed, "rank_partition", "node_shard", "distributed")
    _equal(distributed, "context_parallel_size", 1, "distributed")
    _equal(distributed, "sp_peers_share_sample", True, "distributed")
    _equal(distributed, "sp_peers_share_rng", True, "distributed")
    if sequence_parallel != (4 if sgf else 2):
        raise ConfigurationError(f"H3 {stage} requires sequence_parallel_size={4 if sgf else 2}")
    if sgf:
        _equal(fsdp, "frozen_base_shard_size", 8, "train.fsdp")
    if world_size % sequence_parallel:
        raise ConfigurationError("distributed.world_size must be divisible by SP size")
    # Sequence-parallel peers share a sample and count once per microbatch.
    computed_global_batch = (
        world_size
        // sequence_parallel
        * int(train["micro_batch_size"])
        * int(train["gradient_accumulation_steps"])
    )
    if computed_global_batch != int(train["global_batch_size"]):
        raise ConfigurationError(
            "global batch mismatch: (world_size / SP) * micro_batch * grad_accum "
            f"is {computed_global_batch}, configured {train['global_batch_size']}"
        )


def _validate_validation(
    validation: Mapping[str, Any],
    *,
    use_sgf: bool,
    stage: str = "stage0p5",
    objective: str = "anyflow_forward_map",
    long_enabled: bool = False,
) -> None:
    use_euler = stage == "stage0p5" or (
        stage in {"stage1", "stage1p5"} and objective == "flow_matching" and not use_sgf
    )
    _positive_int(validation, "sample_count", "validation")
    for name in ("selection_seed", "noise_seed"):
        value = _required(validation, name, "validation")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ConfigurationError(f"validation.{name} must be a non-negative integer")
    if long_enabled and stage == "stage2":
        decode_lat = _positive_int(validation, "latent_frames", "validation")
        if decode_lat <= 47 or (decode_lat - 2) % 5 != 0:
            raise ConfigurationError("Long Stage2 validation.latent_frames must satisfy 5n+2 > 47")
        expected_pixels = 17 * ((decode_lat - 2) // 5) + 5
        _equal(validation, "pixel_frames", expected_pixels, "validation")
    else:
        _equal(validation, "pixel_frames", 158, "validation")
        _equal(validation, "latent_frames", 47, "validation")
    for key, expected in (
        ("fps", 24),
        ("num_inference_steps", 30 if use_euler else 4),
        ("passes", ["live", "ema"]),
    ):
        _equal(validation, key, expected, "validation")
    smoke_step = _required(validation, "smoke_step", "validation")
    if isinstance(smoke_step, bool) or not isinstance(smoke_step, int) or smoke_step < 0:
        raise ConfigurationError("validation.smoke_step must be a non-negative integer")
    for guard_key in ("max_relative_translation", "max_camera_absolute_value"):
        guard_val = _number(validation, guard_key, "validation")
        if not math.isfinite(guard_val) or guard_val <= 0.0:
            raise ConfigurationError(f"validation.{guard_key} must be finite and positive")


def _validate_checkpoint(
    checkpoint: Mapping[str, Any],
    *,
    stage: str = "stage0p5",
    audio_enabled: bool = False,
    event_enabled: bool = False,
    long_enabled: bool = False,
    inverse_cfg_enabled: bool = False,
) -> None:
    _equal(checkpoint, "save_optimizer", True, "checkpoint")
    ema = _mapping(checkpoint, "ema")
    for key, expected in (
        ("enabled", True),
        ("dtype", "float32"),
        ("sharded", True),
        ("update_every_steps", 1),
    ):
        _equal(ema, key, expected, "checkpoint.ema")
    if stage == "stage2" and long_enabled:
        start_step = _required(ema, "start_step", "checkpoint.ema")
        if (
            isinstance(start_step, bool)
            or not isinstance(start_step, int)
            or start_step not in {0, 1, 39}
        ):
            raise ConfigurationError(
                "checkpoint.ema.start_step for long Stage2 must be 0, 1, or 39"
            )
    else:
        _equal(ema, "start_step", 39 if stage == "stage2" else 0, "checkpoint.ema")
    if audio_enabled or event_enabled or (stage == "stage0p5" and inverse_cfg_enabled):
        decay = _number(ema, "decay", "checkpoint.ema")
        if not 0.0 <= decay < 1.0:
            raise ConfigurationError("checkpoint.ema.decay must be finite and in [0, 1)")
    else:
        _equal(
            ema,
            "decay",
            {"stage0p5": 0.9999, "stage1": 0.999, "stage1p5": 0.995, "stage2": 0.99}[stage],
            "checkpoint.ema",
        )


def _validate_inference_distributed(
    distributed: Mapping[str, Any], *, stage: str = "stage0p5", full_length: bool = False
) -> None:
    world_size = _positive_int(distributed, "world_size", "distributed")
    sequence_parallel = _positive_int(
        distributed,
        "sequence_parallel_size",
        "distributed",
    )
    expected_sp = sequence_parallel if full_length else (4 if stage == "stage2" else 2)
    if full_length and (world_size != sequence_parallel or sequence_parallel not in {1, 2, 4, 8}):
        raise ConfigurationError(
            "Source-length H3 inference requires one SP1/2/4/8 group per torchrun"
        )
    if sequence_parallel != expected_sp or world_size % sequence_parallel:
        raise ConfigurationError(f"H3 inference requires a world divisible by SP{expected_sp}")
    for key, expected in (
        ("context_parallel_size", 1),
        ("sp_peers_share_sample", True),
        ("sp_peers_share_rng", True),
    ):
        _equal(distributed, key, expected, "distributed")


def validate_h3_config(config: Mapping[str, Any]) -> H3RunContract:
    """Validate one config against the supported H3 profile."""

    if not isinstance(config, Mapping):
        raise ConfigurationError("config must be a mapping")
    action = str(config.get("action", "")).strip().lower()
    if action not in {"train", "infer", "preencode"}:
        raise ConfigurationError("action must be train, infer, or preencode")
    inference = config.get("inference", {})
    if not isinstance(inference, Mapping):
        raise ConfigurationError("inference must be a mapping")
    if (
        "audio" in inference
        and inference["audio"] is not None
        and (action != "infer" or type(inference["audio"]) is not bool)
    ):
        raise ConfigurationError("inference.audio requires a boolean when action=infer")
    length_policy = inference.get("length_policy", "fixed")
    if length_policy not in {"fixed", "source"}:
        raise ConfigurationError("inference.length_policy must be fixed or source")
    full_length = length_policy == "source"
    if full_length:
        if action != "infer" or config.get("train", {}).get("stage") != "stage2":
            raise ConfigurationError("Source-length inference is only supported for H3 Stage2 SGF")
        for key in ("plan", "work_dir", "dataset_root"):
            _nonempty_path(inference, key, "inference")
        if inference.get("fps_policy") not in {"source", "h3"}:
            raise ConfigurationError(
                "Source-length inference requires fps_policy in {'source', 'h3'}"
            )
        if inference.get("phase", "all") not in {"all", "prepare", "generate"}:
            raise ConfigurationError("inference.phase must be all, prepare or generate")
        source = config.get("checkpoint", {}).get("weight_source")
        if source not in {"live", "ema"}:
            raise ConfigurationError(
                "Source-length inference requires explicit live or ema weights"
            )
        if inference.get("expected_step") is not None:
            _positive_int(inference, "expected_step", "inference")
    model = _mapping(config, "model")
    data = _mapping(config, "data")
    metadata = config.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ConfigurationError("metadata must be a mapping")
    stage = "preencode" if action == "preencode" else str(_mapping(config, "train")["stage"])
    if stage not in {"preencode", "stage0p5", "stage1", "stage1p5", "stage2"}:
        raise ConfigurationError(f"unsupported H3 stage {stage!r}")
    from .assistant import validate_assistant_config
    from .audio import validate_audio_config
    from .event_config import event_enabled, validate_event_config
    from .frozen_adapter import validate_frozen_adapter_config
    from .long_stage2 import validate_long_stage2_config
    from .memory_config import memory_enabled, validate_memory_config

    validate_event_config(config)
    validate_memory_config(config)
    validate_frozen_adapter_config(config)
    audio_enabled = validate_audio_config(config)
    long_enabled = validate_long_stage2_config(config)
    validate_assistant_config(config=config)
    if (
        audio_enabled
        and stage != "stage2"
        and config.get("checkpoint", {}).get("initialization") is not None
    ):
        initialization = _mapping(_mapping(config, "checkpoint"), "initialization")
        if set(initialization) != {"student"}:
            raise ConfigurationError("audio initialization accepts only student")
        item = _mapping(initialization, "student")
        if set(item) != {"path", "stage", "weight_source"}:
            raise ConfigurationError("audio initialization requires path, stage and weight_source")
        _nonempty_path(item, "path", "checkpoint.initialization.student")
        if stage == "stage1p5":
            if item.get("stage") not in {"stage1", "stage0p5"}:
                raise ConfigurationError(
                    "Stage1.5 checkpoint.initialization.student.stage "
                    "must be 'stage1' or 'stage0p5'"
                )
        else:
            _equal(item, "stage", "stage0p5", "checkpoint.initialization.student")
        if item.get("weight_source") not in {"live", "ema"}:
            raise ConfigurationError("audio initialization weight_source must be live or ema")
    declared_input_mode = str(data.get("input_mode", "")).strip().lower()
    _validate_model(model, action=action, input_mode=declared_input_mode, stage=stage)
    input_mode = _validate_data(
        data,
        action=action,
        stage=stage,
        audio_enabled=audio_enabled,
        event_enabled=event_enabled(config),
    )

    if inference.get("audio") is True:
        if (
            stage not in {"stage0p5", "stage1", "stage1p5", "stage2"}
            or model.get("task", "fl2va_camera") != "fl2va_camera"
            or config.get("validation", {}).get("prepared_plan") is not None
            or (event_enabled(config) and stage != "stage1")
        ):
            raise ConfigurationError(
                "inference.audio=true is supported only on camera Stage0.5/Stage1/Stage2"
            )
        if not full_length and not audio_enabled:
            raise ConfigurationError(
                "Fixed-length joint audio inference requires data.av.enabled=true"
            )

    if action != "preencode":
        train = _mapping(config, "train")
        _validate_route(
            train,
            audio_enabled=audio_enabled,
            action=action,
            allow_audio_recipe_fields=action == "infer" and isinstance(data.get("av"), Mapping),
        )
        if (
            stage in {"stage1", "stage1p5"}
            and train["objective"] == "flow_matching"
            and not audio_enabled
        ):
            raise ConfigurationError(
                "H3 Stage1/Stage1.5 flow_matching requires data.av.enabled=true"
            )
        if audio_enabled and stage in {"stage1", "stage1p5", "stage2"}:
            checkpoint = _mapping(config, "checkpoint")
            if checkpoint.get("format", "solarwm") != "solarwm":
                raise ConfigurationError("H3 causal audio requires a solarwm checkpoint")
            if checkpoint.get("weight_source", "live") not in {"live", "ema"}:
                raise ConfigurationError("checkpoint.weight_source must be live or ema")
        from .stage2_validation import validate_stage2_validation_spec

        validation_map = _mapping(config, "validation")
        use_sgf = validate_stage2_validation_spec(config)
        if "allow_nonmemory_fill" in validation_map and (
            not memory_enabled(config) or type(validation_map["allow_nonmemory_fill"]) is not bool
        ):
            raise ConfigurationError(
                "validation.allow_nonmemory_fill requires a boolean on Memory configs"
            )
        if stage in {"stage1", "stage1p5", "stage2"}:
            validation = validation_map
            if validation.get("prepared_plan") is not None:
                _nonempty_path(validation, "prepared_plan", "validation")
            elif stage == "stage1" and not audio_enabled and not event_enabled(config):
                _nonempty_path(data, "raw_test_index", "data")
            if long_enabled and stage == "stage2":
                dec = _positive_int(validation, "decode_latents", "validation")
                if dec <= 47 or (dec - 2) % 5 != 0:
                    raise ConfigurationError(
                        "Long Stage2 validation.decode_latents must satisfy 5n+2 > 47"
                    )
                _equal(validation, "rollout_latents", dec + 3, "validation")
                _equal(validation, "camera_frames", 17 * ((dec - 2) // 5) + 5, "validation")
            else:
                for key, expected in (
                    ("rollout_latents", 50),
                    ("decode_latents", 47),
                    ("camera_frames", 170 if stage in {"stage1", "stage1p5"} else 158),
                ):
                    _equal(validation, key, expected, "validation")
            if stage == "stage2":
                _equal(model, "student_rope_mode", "sliding_local", "model")
                _equal(model, "score_rope_mode", "native_absolute", "model")
            if action == "train" and not (event_enabled(config) or memory_enabled(config)):
                initialization = _mapping(_mapping(config, "checkpoint"), "initialization")
                has_ema_init = (
                    long_enabled
                    and audio_enabled
                    and stage == "stage2"
                    and "ema" in initialization
                )
                expected_roles = (
                    {"student", "teacher", "critic", "ema"}
                    if has_ema_init
                    else {"student", "teacher", "critic"}
                )
                if audio_enabled and stage == "stage2" and set(initialization) != expected_roles:
                    raise ConfigurationError(
                        "Stage2 audio initialization requires student, teacher and critic"
                        + (" (plus optional ema)" if long_enabled else "")
                    )
                if has_ema_init:
                    ema_cfg = _mapping(_mapping(config, "checkpoint"), "ema")
                    if ema_cfg.get("start_step") != 0:
                        raise ConfigurationError(
                            "checkpoint.initialization.ema requires checkpoint.ema.start_step == 0"
                        )
                roles_to_check = (
                    (
                        ("student", "teacher", "critic", "ema")
                        if has_ema_init
                        else ("student", "teacher", "critic")
                    )
                    if stage == "stage2"
                    else ("student",)
                )
                for role in roles_to_check:
                    item = _mapping(initialization, role)
                    _nonempty_path(item, "path", f"checkpoint.initialization.{role}")
                    if audio_enabled and set(item) != {"path", "stage", "weight_source"}:
                        raise ConfigurationError(
                            f"{stage} audio initialization requires path, stage and weight_source"
                        )
                    if item.get("weight_source") not in ("ema", "live"):
                        raise ConfigurationError(
                            f"checkpoint.initialization.{role}.weight_source must be ema or live"
                        )
                    if role == "critic" and item.get("stage") == "stage2":
                        _equal(item, "weight_source", "live", "checkpoint.initialization.critic")
                    if long_enabled and stage == "stage2":
                        allowed_init_stages = (
                            {"stage1", "stage1p5", "stage2"}
                            if role in {"student", "ema"}
                            else {"stage0p5", "stage2"}
                            if role == "critic"
                            else {"stage0p5"}
                        )
                        if item.get("stage") not in allowed_init_stages:
                            raise ConfigurationError(
                                f"checkpoint.initialization.{role}.stage must be in "
                                f"{sorted(allowed_init_stages)}"
                            )
                    elif stage == "stage2" and role == "student":
                        if item.get("stage") not in {"stage1", "stage1p5"}:
                            raise ConfigurationError(
                                "checkpoint.initialization.student.stage "
                                "must be 'stage1' or 'stage1p5'"
                            )
                    elif stage == "stage1p5":
                        if item.get("stage") not in {"stage1", "stage0p5"}:
                            raise ConfigurationError(
                                "checkpoint.initialization.student.stage "
                                "must be 'stage1' or 'stage0p5'"
                            )
                    else:
                        _equal(
                            item,
                            "stage",
                            "stage0p5",
                            f"checkpoint.initialization.{role}",
                        )

        _validate_validation(
            validation_map,
            use_sgf=use_sgf,
            stage=stage,
            objective=str(train["objective"]),
            long_enabled=long_enabled,
        )
        if action == "train":
            _validate_training(
                train,
                _mapping(config, "distributed"),
                audio_enabled=audio_enabled,
                event_enabled=event_enabled(config),
                memory_enabled=memory_enabled(config),
                long_enabled=long_enabled,
            )
            inv_cfg = train.get("inverse_cfg")
            inv_enabled = isinstance(inv_cfg, Mapping) and inv_cfg.get("enabled") is True
            _validate_checkpoint(
                _mapping(config, "checkpoint"),
                stage=stage,
                audio_enabled=audio_enabled,
                event_enabled=event_enabled(config),
                long_enabled=long_enabled,
                inverse_cfg_enabled=inv_enabled,
            )
        else:
            _validate_inference_distributed(
                _mapping(config, "distributed"), stage=stage, full_length=full_length
            )
            _nonempty_path(_mapping(config, "checkpoint"), "resume_from", "checkpoint")
    else:
        preencode = _mapping(config, "preencode")
        _equal(preencode, "codec_protocol", "solarwm.minimax_h3.codec.v1", "preencode")
        _nonempty_path(preencode, "output_root", "preencode")

    runtime = _mapping(config, "runtime")
    _nonempty_path(runtime, "output_dir", "runtime")
    transform = str(model.get("camera_translation_transform", "logd4")).strip().lower()
    contract = h3_fused_prope_contract(transform)
    if contract["camera_prope_head_slice"] != [96, 128]:
        raise ConfigurationError("internal H3 camera suffix contract is inconsistent")
    return H3RunContract(
        action=action,
        stage=stage,
        pixel_frames=158,
        encoded_latents=47,
        sequence_parallel_size=(
            0
            if action == "preencode"
            else int(_mapping(config, "distributed")["sequence_parallel_size"])
        ),
        adapter_rank=0 if action == "preencode" else 384,
        camera_translation_transform=transform,
        data_input_mode=input_mode,
    )


__all__ = ["H3RunContract", "validate_h3_config"]
