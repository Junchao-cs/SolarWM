"""Long-horizon Joint AV Stage2 camera trajectories, condition streams and stateful sessions."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from solar.data import (
    IndexRow,
    read_index,
    resolve_index_path,
)
from solar.data.sampling import SamplePlan
from solar.errors import ConfigurationError, DataContractError
from solar.runtime import Topology
from solar.runtime.safe_state import decode_python_rng_state, encode_python_rng_state

from .artifacts import (
    H3ArtifactBatch,
    H3CameraFilterError,
    H3PreencodedStream,
    _member_for,
    align_h3_camera,
    read_encoder_contract,
)
from .camera import validate_absolute_c2w, validate_normalized_intrinsics
from .geometry import latent_aligned_pixel_indices
from .joint_layout import audio_edge

LONG_VALIDATION_PIXEL_FRAMES = 957
LONG_VALIDATION_DECODE_LATENTS = 282
LONG_VALIDATION_ROLLOUT_LATENTS = 285

DEFAULT_PROCEDURAL_WEIGHTS: dict[str, float] = {
    "far_zigzag_progress": 0.18,
    "far_rise_explore": 0.16,
    "far_bending_route": 0.18,
    "rectangle_revisit": 0.14,
    "explore_rise_revisit": 0.12,
    "random_forward_wander": 0.12,
    "static_or_slow_creep": 0.10,
}


def long_stage2_enabled(config: Mapping[str, Any]) -> bool:
    long_cfg = config.get("data", {}).get("long")
    return isinstance(long_cfg, Mapping) and long_cfg.get("enabled") is True


def long_rollout_enabled(config: Mapping[str, Any]) -> bool:
    rollout_cfg = config.get("train", {}).get("long_rollout")
    return isinstance(rollout_cfg, Mapping) and rollout_cfg.get("enabled") is True


def _int_pair(
    mapping: Mapping[str, Any], key: str, path: str, *, lo_min: int, hi_max: int
) -> tuple[int, int]:
    raw = mapping.get(key)
    if (
        not isinstance(raw, Sequence)
        or isinstance(raw, (str, bytes))
        or len(raw) != 2
        or any(isinstance(x, bool) or not isinstance(x, int) for x in raw)
    ):
        raise ConfigurationError(f"{path}.{key} must be a two-integer [min, max] range")
    lo, hi = int(raw[0]), int(raw[1])
    if not (lo_min <= lo <= hi <= hi_max):
        raise ConfigurationError(
            f"{path}.{key} must satisfy {lo_min} <= min <= max <= {hi_max}, got [{lo}, {hi}]"
        )
    return lo, hi


def _validate_weights_map(raw: Any, path: str) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        raise ConfigurationError(f"{path} must be a mapping")
    out: dict[str, float] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip():
            raise ConfigurationError(f"{path} keys must be non-empty strings")
        if (
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or float(v) < 0.0
        ):
            raise ConfigurationError(f"{path}.{k} must be a non-negative finite number")
        if float(v) > 0.0:
            out[k] = float(v)
    if raw and not out:
        raise ConfigurationError(f"{path} must have at least one positive weight when non-empty")
    return out


def _validate_magnitude_map(raw: Any, path: str) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        raise ConfigurationError(f"{path} must be a mapping")
    out: dict[str, float] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip():
            raise ConfigurationError(f"{path} keys must be non-empty strings")
        if (
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or float(v) <= 0.0
        ):
            raise ConfigurationError(f"{path}.{k} must be a positive finite number")
        out[k.strip()] = float(v)
    return out


def validate_long_stage2_config(config: Mapping[str, Any]) -> bool:
    train = config.get("train", {})
    if isinstance(train, Mapping) and "local_window_camera" in train:
        if type(train["local_window_camera"]) is not bool:
            raise ConfigurationError("train.local_window_camera must be a boolean")
        if train.get("stage") != "stage2":
            raise ConfigurationError("train.local_window_camera is only supported on Stage2")

    data = config.get("data", {})
    long_cfg = data.get("long") if isinstance(data, Mapping) else None
    rollout_cfg = train.get("long_rollout") if isinstance(train, Mapping) else None
    if long_cfg is None and rollout_cfg is None:
        return False

    if long_cfg is not None and (
        not isinstance(long_cfg, Mapping) or type(long_cfg.get("enabled")) is not bool
    ):
        raise ConfigurationError("data.long requires a mapping with an explicit enabled boolean")
    if rollout_cfg is not None and (
        not isinstance(rollout_cfg, Mapping) or type(rollout_cfg.get("enabled")) is not bool
    ):
        raise ConfigurationError(
            "train.long_rollout requires a mapping with an explicit enabled boolean"
        )

    long_on = bool(long_cfg and long_cfg.get("enabled") is True)
    rollout_on = bool(rollout_cfg and rollout_cfg.get("enabled") is True)
    if not long_on and not rollout_on:
        return False

    from .audio import audio_enabled

    if (
        config.get("action") not in {"train", "infer"}
        or not isinstance(train, Mapping)
        or train.get("stage") != "stage2"
        or not audio_enabled(config)
    ):
        raise ConfigurationError("Long Stage2 requires audio-enabled Stage2 train/infer")

    physical_latents = LONG_VALIDATION_DECODE_LATENTS
    if long_on:
        allowed_keys = {
            "enabled",
            "allow_condition_only",
            "sources",
            "domain_weights",
            "domain_camera_max_magnitude",
            "palindrome",
        }
        unknown = set(long_cfg) - allowed_keys
        if unknown:
            raise ConfigurationError(f"Unsupported data.long fields: {sorted(unknown)}")
        if (
            "allow_condition_only" in long_cfg
            and type(long_cfg["allow_condition_only"]) is not bool
        ):
            raise ConfigurationError("data.long.allow_condition_only must be a boolean")
        if (
            long_cfg.get("allow_condition_only", False)
            and float(train.get("gt_prefix_prob", 0.0)) > 0.0
        ):
            raise ConfigurationError(
                "Condition-only Long Stage2 requires train.gt_prefix_prob == 0.0"
            )
        _validate_weights_map(long_cfg.get("domain_weights", {}), "data.long.domain_weights")
        _validate_magnitude_map(
            long_cfg.get("domain_camera_max_magnitude", {}), "data.long.domain_camera_max_magnitude"
        )
        sources = long_cfg.get("sources", [])
        if not isinstance(sources, Sequence) or isinstance(sources, (str, bytes)):
            raise ConfigurationError("data.long.sources must be a list")
        total_source_w = 0.0
        for idx, item in enumerate(sources):
            if not isinstance(item, Mapping):
                raise ConfigurationError(f"data.long.sources[{idx}] must be a mapping")
            extra = set(item) - {
                "name",
                "weight",
                "root",
                "index_root",
                "train_index",
                "test_index",
                "encoder_contract_path",
                "cache_dir",
                "cache_max_gib",
                "domain_weights",
                "domain_camera_max_magnitude",
            }
            if extra:
                raise ConfigurationError(
                    f"Unsupported data.long.sources[{idx}] fields: {sorted(extra)}"
                )
            name = item.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ConfigurationError(f"data.long.sources[{idx}].name must be non-empty")
            w = item.get("weight", 1.0)
            if (
                isinstance(w, bool)
                or not isinstance(w, (int, float))
                or not math.isfinite(w)
                or float(w) < 0.0
            ):
                raise ConfigurationError(f"data.long.sources[{idx}].weight must be non-negative")
            total_source_w += float(w)
            if "domain_weights" in item:
                _validate_weights_map(
                    item["domain_weights"], f"data.long.sources[{idx}].domain_weights"
                )
            if "domain_camera_max_magnitude" in item:
                _validate_magnitude_map(
                    item["domain_camera_max_magnitude"],
                    f"data.long.sources[{idx}].domain_camera_max_magnitude",
                )
        if sources and total_source_w <= 0.0:
            raise ConfigurationError("data.long.sources requires positive total weight")

        pal = long_cfg.get("palindrome")
        if pal is not None:
            if not isinstance(pal, Mapping) or type(pal.get("enabled")) is not bool:
                raise ConfigurationError(
                    "data.long.palindrome requires a mapping with an explicit enabled boolean"
                )
            extra_pal = set(pal) - {
                "enabled",
                "physical_latents",
                "forward_turn_frame_range",
                "return_turn_frame_range",
                "full_origin_return_prob",
                "ease_window_range",
                "static_prob",
                "slow_forward_prob",
                "procedural_prob",
                "procedural_weights",
            }
            if extra_pal:
                raise ConfigurationError(
                    f"Unsupported data.long.palindrome fields: {sorted(extra_pal)}"
                )
            physical_latents = int(pal.get("physical_latents", LONG_VALIDATION_DECODE_LATENTS))
            if (
                isinstance(pal.get("physical_latents", 282), bool)
                or physical_latents < 47
                or (physical_latents - 2) % 5 != 0
            ):
                raise ConfigurationError(
                    "data.long.palindrome.physical_latents must satisfy 5n+2 >= 47"
                )
            f_lo, _ = _int_pair(
                pal, "forward_turn_frame_range", "data.long.palindrome", lo_min=10, hi_max=46
            )
            _, r_hi = _int_pair(
                pal, "return_turn_frame_range", "data.long.palindrome", lo_min=0, hi_max=30
            )
            if r_hi >= f_lo:
                raise ConfigurationError(
                    "data.long.palindrome requires return_turn_frame_range max < "
                    "forward_turn_frame_range min"
                )
            _int_pair(pal, "ease_window_range", "data.long.palindrome", lo_min=1, hi_max=20)
            prob = pal.get("full_origin_return_prob", 0.7)
            if (
                isinstance(prob, bool)
                or not isinstance(prob, (int, float))
                or not math.isfinite(prob)
                or not 0.0 <= float(prob) <= 1.0
            ):
                raise ConfigurationError(
                    "data.long.palindrome.full_origin_return_prob must lie in [0, 1]"
                )
            static_p = pal.get("static_prob", 0.0)
            slow_p = pal.get("slow_forward_prob", 0.0)
            for p_name, p_val in (("static_prob", static_p), ("slow_forward_prob", slow_p)):
                if (
                    isinstance(p_val, bool)
                    or not isinstance(p_val, (int, float))
                    or not math.isfinite(p_val)
                    or not 0.0 <= float(p_val) <= 1.0
                ):
                    raise ConfigurationError(f"data.long.palindrome.{p_name} must lie in [0, 1]")
            if float(static_p) + float(slow_p) > 1.0 + 1e-9:
                raise ConfigurationError(
                    "data.long.palindrome static_prob + slow_forward_prob must not exceed 1.0"
                )
            proc_p = pal.get("procedural_prob", 0.0)
            if (
                isinstance(proc_p, bool)
                or not isinstance(proc_p, (int, float))
                or not math.isfinite(proc_p)
                or not 0.0 <= float(proc_p) <= 1.0
            ):
                raise ConfigurationError("data.long.palindrome.procedural_prob must lie in [0, 1]")
            if "procedural_weights" in pal:
                pw = _validate_weights_map(
                    pal["procedural_weights"], "data.long.palindrome.procedural_weights"
                )
                bad_modes = set(pw) - set(DEFAULT_PROCEDURAL_WEIGHTS)
                if bad_modes:
                    raise ConfigurationError(
                        "Unsupported data.long.palindrome.procedural_weights modes: "
                        f"{sorted(bad_modes)}"
                    )

    if rollout_on:
        allowed_r = {
            "enabled",
            "mode",
            "max_segments",
            "segment_choices",
            "segment_weights",
            "last_step_exit_prob",
        }
        unknown_r = set(rollout_cfg) - allowed_r
        if unknown_r:
            raise ConfigurationError(f"Unsupported train.long_rollout fields: {sorted(unknown_r)}")
        if rollout_cfg.get("mode", "stateful") != "stateful":
            raise ConfigurationError("train.long_rollout.mode must be 'stateful'")
        max_seg = rollout_cfg.get("max_segments", 6)
        if isinstance(max_seg, bool) or not isinstance(max_seg, int) or not 1 <= max_seg <= 12:
            raise ConfigurationError(
                "train.long_rollout.max_segments must be an integer in [1, 12]"
            )
        if 45 * (max_seg - 1) + 47 > physical_latents:
            raise ConfigurationError(
                f"train.long_rollout.max_segments={max_seg} exceeds "
                f"physical_latents={physical_latents}"
            )
        choices = rollout_cfg.get("segment_choices", [max_seg])
        weights = rollout_cfg.get("segment_weights", [1.0] * len(choices))
        if (
            not isinstance(choices, Sequence)
            or isinstance(choices, (str, bytes))
            or not choices
            or any(
                isinstance(c, bool) or not isinstance(c, int) or not 1 <= c <= max_seg
                for c in choices
            )
        ):
            raise ConfigurationError(
                "train.long_rollout.segment_choices must be positive integers <= max_segments"
            )
        if (
            not isinstance(weights, Sequence)
            or isinstance(weights, (str, bytes))
            or len(weights) != len(choices)
            or any(
                isinstance(w, bool)
                or not isinstance(w, (int, float))
                or not math.isfinite(w)
                or float(w) < 0.0
                for w in weights
            )
            or sum(float(w) for w in weights) <= 0.0
        ):
            raise ConfigurationError(
                "train.long_rollout.segment_weights must match segment_choices with positive sum"
            )
        exit_p = rollout_cfg.get("last_step_exit_prob", 0.0)
        if (
            isinstance(exit_p, bool)
            or not isinstance(exit_p, (int, float))
            or not math.isfinite(exit_p)
            or not 0.0 <= float(exit_p) <= 1.0
        ):
            raise ConfigurationError("train.long_rollout.last_step_exit_prob must lie in [0, 1]")
    return True


def _read_long_encoder_contract(
    path: str | Path, *, allow_condition_only: bool
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    from .artifacts import h3_encoder_contract

    source = Path(path)
    try:
        payload = json.loads(source.read_bytes())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DataContractError(f"cannot read H3 encoder contract {source}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise DataContractError("H3 encoder contract JSON must contain an object")
    if payload.get("schema") in {"solarwm.encoder.v1", "solarwm_minimax_h3_encoder_contract_v1"}:
        return read_encoder_contract(source)
    if allow_condition_only and payload.get("condition_only") is True:
        profile = json.loads(
            json.dumps(
                h3_encoder_contract(encoder_identity="official-minimax-h3-condition").as_dict(),
                sort_keys=True,
            )
        )
        return dict(payload), profile
    return read_encoder_contract(source)


def verify_long_audio_assets(config: Mapping[str, Any]) -> bool:
    from .audio import audio_vae_identity, verify_audio_assets

    long_cfg = config.get("data", {}).get("long", {})
    if not (isinstance(long_cfg, Mapping) and long_cfg.get("allow_condition_only") is True):
        return verify_audio_assets(config)

    vae_id = audio_vae_identity(config["model"])
    payload, profile = _read_long_encoder_contract(
        config["data"]["encoder_contract_path"], allow_condition_only=True
    )
    if payload.get("family", "minimax_h3") != "minimax_h3":
        raise DataContractError("H3 condition encoder contract must belong to minimax_h3")
    extras = profile.get("extras")
    if (
        isinstance(extras, Mapping)
        and extras.get("audio_vae") is not None
        and vae_id != extras["audio_vae"]
    ):
        raise DataContractError("AudioVAE differs from the audio corpus encoder")
    return True


def _so3_log(rot: Any) -> Any:
    import torch

    r = rot.to(torch.float64)
    vee = 0.5 * torch.stack(
        (r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]),
        dim=-1,
    )
    sin_theta = torch.linalg.vector_norm(vee, dim=-1)
    cos_theta = ((r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2] - 1.0) * 0.5).clamp(-1.0, 1.0)
    theta = torch.atan2(sin_theta, cos_theta)
    small = theta < 1e-6
    scale = torch.where(
        small,
        1.0 + (theta * theta) / 6.0,
        theta / sin_theta.clamp_min(1e-12),
    )
    omega = vee * scale.unsqueeze(-1)
    near_pi = theta > (math.pi - 1e-4)
    if bool(near_pi.any()):
        eye = torch.eye(3, device=r.device, dtype=torch.float64)
        sym = 0.5 * (r + eye)
        col_norms = torch.linalg.vector_norm(sym, dim=-2)
        best = col_norms.argmax(dim=-1, keepdim=True).unsqueeze(-2).expand(*r.shape[:-2], 3, 1)
        axis = torch.gather(sym, -1, best).squeeze(-1)
        axis = axis / torch.linalg.vector_norm(axis, dim=-1, keepdim=True).clamp_min(1e-12)
        sign = torch.where((axis * vee).sum(dim=-1, keepdim=True) >= 0.0, 1.0, -1.0)
        omega = torch.where(near_pi.unsqueeze(-1), axis * sign * theta.unsqueeze(-1), omega)
    return omega


def _so3_exp(omega: Any) -> Any:
    import torch

    w = omega.to(torch.float64)
    theta = torch.linalg.vector_norm(w, dim=-1)
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    z = torch.zeros_like(wx)
    skew = torch.stack(
        (
            torch.stack((z, -wz, wy), dim=-1),
            torch.stack((wz, z, -wx), dim=-1),
            torch.stack((-wy, wx, z), dim=-1),
        ),
        dim=-2,
    )
    small = theta < 1e-6
    t2 = theta * theta
    a = torch.where(small, 1.0 - t2 / 6.0, torch.sin(theta) / theta.clamp_min(1e-12))
    b = torch.where(small, 0.5 - t2 / 24.0, (1.0 - torch.cos(theta)) / t2.clamp_min(1e-12))
    eye = torch.eye(3, device=w.device, dtype=torch.float64).expand_as(skew)
    return eye + a[..., None, None] * skew + b[..., None, None] * torch.matmul(skew, skew)


def _smooth_ramp(u_start: float, u_end: float, duration: int, w0: int, w1: int) -> np.ndarray:
    if duration <= 0:
        return np.empty((0,), dtype=np.float64)
    dist = abs(u_end - u_start)
    if dist <= 1e-12:
        return np.full((duration,), u_end, dtype=np.float64)
    w0 = max(0, min(int(w0), duration // 2))
    w1 = max(0, min(int(w1), duration - w0))
    s = np.arange(1, duration + 1, dtype=np.float64) - 0.5
    speed = np.ones_like(s)
    if w0 > 0:
        m0 = s < w0
        speed[m0] = 0.5 * (1.0 - np.cos(math.pi * s[m0] / w0))
    if w1 > 0:
        m1 = s > (duration - w1)
        speed[m1] = 0.5 * (1.0 + np.cos(math.pi * (s[m1] - (duration - w1)) / w1))
    cum = np.cumsum(speed)
    if cum[-1] > 0:
        cum = cum * (dist / cum[-1])
    direction = 1.0 if u_end >= u_start else -1.0
    out = u_start + direction * cum
    out[-1] = u_end
    return out


def _sample_leg_schedule(
    source_frames: int,
    target_frames: int,
    *,
    palindrome_cfg: Mapping[str, Any] | None,
    deterministic: bool,
    rng: random.Random,
    mode: str = "palindrome",
) -> np.ndarray:
    cfg = palindrome_cfg or {}
    f_lo, f_hi = cfg.get("forward_turn_frame_range", (34, 46))
    r_lo, r_hi = cfg.get("return_turn_frame_range", (0, 8))
    origin_prob = float(cfg.get("full_origin_return_prob", 0.7))
    w_lo, w_hi = cfg.get("ease_window_range", (4, 10))
    max_frame = max(1, source_frames - 1)
    f_hi = min(int(f_hi), max_frame)
    f_lo = min(int(f_lo), f_hi)
    r_lo = max(0, int(r_lo))
    r_hi = min(int(r_hi), max(0, f_lo - 1))

    if mode == "static":
        if target_frames <= 1 or rng.random() < 0.5:
            return np.zeros((target_frames,), dtype=np.float64)
        u_hold = float(rng.randint(min(3, max_frame), min(16, max_frame)))
        move_len = min(target_frames - 1, rng.randint(16, 36))
        w_ease = min(int(w_hi), max(2, move_len // 3))
        ramp = _smooth_ramp(0.0, u_hold, move_len, 0, w_ease)
        hold = np.full((target_frames - 1 - move_len,), u_hold, dtype=np.float64)
        return np.concatenate(([0.0], ramp, hold), axis=0)

    if mode == "slow_forward_curve":
        if target_frames <= 1:
            return np.zeros((target_frames,), dtype=np.float64)
        u_end = float(rng.randint(f_lo, f_hi))
        w_ease = int(rng.randint(int(w_lo), int(w_hi)))
        ramp = _smooth_ramp(0.0, u_end, target_frames - 1, w_ease, w_ease)
        return np.clip(np.concatenate(([0.0], ramp), axis=0), 0.0, float(max_frame))

    u_values = [0.0]
    u_cur = 0.0
    leg_idx = 0
    while len(u_values) < target_frames:
        if leg_idx % 2 == 0:
            u_next = float(f_hi if deterministic else rng.randint(f_lo, f_hi))
        else:
            if deterministic or rng.random() < origin_prob:
                u_next = 0.0
            else:
                hi_bound = min(r_hi, max(0, int(u_cur) - 2))
                lo_bound = min(r_lo, hi_bound)
                u_next = float(rng.randint(lo_bound, hi_bound))
        w = int(
            (int(w_lo) + int(w_hi)) // 2 if deterministic else rng.randint(int(w_lo), int(w_hi))
        )
        w0 = 0 if leg_idx == 0 else w
        w1 = w
        dist = abs(u_next - u_cur)
        duration = max(w0 + w1 + 1, round(dist + 0.5 * (w0 + w1)))
        s = np.arange(1, duration + 1, dtype=np.float64) - 0.5
        speed = np.ones_like(s)
        if w0 > 0:
            mask0 = s < w0
            speed[mask0] = 0.5 * (1.0 - np.cos(math.pi * s[mask0] / w0))
        if w1 > 0:
            mask1 = s > (duration - w1)
            speed[mask1] = 0.5 * (1.0 + np.cos(math.pi * (s[mask1] - (duration - w1)) / w1))
        cum = np.cumsum(speed)
        if cum[-1] > 0:
            cum = cum * (dist / cum[-1])
        direction = 1.0 if u_next >= u_cur else -1.0
        leg_u = u_cur + direction * cum
        leg_u[-1] = u_next
        u_values.extend(leg_u.tolist())
        u_cur = u_next
        leg_idx += 1
    return np.clip(np.asarray(u_values[:target_frames], dtype=np.float64), 0.0, float(max_frame))


def _startup_envelope(n: int, warmup: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float64)
    w = max(1, min(int(warmup), max(1, n - 1)))
    return 0.5 * (1.0 - np.cos(math.pi * np.minimum(t / float(w), 1.0)))


def _smooth_waypoint_curve(
    waypoints: np.ndarray,
    total_frames: int,
    *,
    rng: random.Random,
    dwell_range: tuple[int, int] = (0, 0),
    ease_range: tuple[int, int] = (4, 10),
) -> np.ndarray:
    if total_frames <= 1 or len(waypoints) <= 1:
        return np.repeat(waypoints[:1], max(1, total_frames), axis=0)
    n_legs = len(waypoints) - 1
    seg_lens = np.linalg.norm(np.diff(waypoints, axis=0), axis=-1)
    seg_weights = np.maximum(seg_lens, 0.25)
    dwells = [
        rng.randint(dwell_range[0], dwell_range[1]) if dwell_range[1] > 0 else 0
        for _ in range(n_legs)
    ]
    avail = max(n_legs, total_frames - 1 - sum(dwells))
    if avail < n_legs * 4:
        dwells = [0] * n_legs
        avail = max(n_legs, total_frames - 1)
    raw_durs = seg_weights / seg_weights.sum() * avail
    durs = [max(2, round(d)) for d in raw_durs]
    diff = (total_frames - 1 - sum(dwells)) - sum(durs)
    idx_max = int(np.argmax(durs))
    durs[idx_max] = max(2, durs[idx_max] + diff)

    pts = [waypoints[0:1]]
    for i in range(n_legs):
        dur = durs[i]
        w = min(rng.randint(ease_range[0], ease_range[1]), max(1, dur // 2))
        s = _smooth_ramp(0.0, 1.0, dur, w, w)
        leg = waypoints[i][None, :] + s[:, None] * (waypoints[i + 1] - waypoints[i])[None, :]
        pts.append(leg)
        if dwells[i] > 0:
            pts.append(np.repeat(waypoints[i + 1 : i + 2], dwells[i], axis=0))
    out = np.concatenate(pts, axis=0)
    if len(out) < total_frames:
        pad = np.repeat(out[-1:], total_frames - len(out), axis=0)
        out = np.concatenate([out, pad], axis=0)
    out = out[:total_frames].astype(np.float64, copy=False)
    out[0] = waypoints[0]
    return out


def _compose_c2w_from_pos_yaw_pitch(
    pos: np.ndarray, yaw_rad: np.ndarray, pitch_rad: np.ndarray
) -> np.ndarray:
    n = len(pos)
    c2w = np.zeros((n, 4, 4), dtype=np.float64)
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
    cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)
    c2w[:, 0, 0] = cy
    c2w[:, 0, 1] = sy * sp
    c2w[:, 0, 2] = sy * cp
    c2w[:, 1, 0] = 0.0
    c2w[:, 1, 1] = cp
    c2w[:, 1, 2] = -sp
    c2w[:, 2, 0] = -sy
    c2w[:, 2, 1] = cy * sp
    c2w[:, 2, 2] = cy * cp
    c2w[:, :3, 3] = pos
    c2w[:, 3, 3] = 1.0
    c2w[0] = np.eye(4, dtype=np.float64)
    return c2w


def _sample_procedural_c2w(
    target_frames: int,
    *,
    mode: str,
    rng: random.Random,
    palindrome_cfg: Mapping[str, Any] | None = None,
) -> np.ndarray:
    if target_frames <= 1:
        return np.eye(4, dtype=np.float64)[None]
    tau = np.linspace(0.0, 1.0, target_frames, dtype=np.float64)
    env = _startup_envelope(target_frames, rng.randint(8, 18))
    cfg = palindrome_cfg or {}
    w_lo, w_hi = cfg.get("ease_window_range", (4, 10))
    ease_rng = (int(w_lo), int(w_hi))

    pos = np.zeros((target_frames, 3), dtype=np.float64)
    yaw = np.zeros((target_frames,), dtype=np.float64)
    pitch = np.zeros((target_frames,), dtype=np.float64)

    if mode == "far_zigzag_progress":
        total_z = rng.uniform(6.0, 26.0)
        z_base = np.concatenate(([0.0], _smooth_ramp(0.0, total_z, target_frames - 1, w_hi, w_hi)))
        z_mod = 1.0 + rng.uniform(-0.18, 0.18) * env * np.sin(
            2.0 * math.pi * rng.uniform(1.0, 2.5) * tau
        )
        dz = np.maximum(0.0, np.diff(z_base) * z_mod[1:])
        pos[1:, 2] = np.cumsum(dz) * (total_z / max(float(dz.sum()), 1e-6))
        amp_x = rng.uniform(1.0, 4.5) * rng.choice((-1.0, 1.0))
        freq_x = rng.uniform(1.5, 3.5)
        bias = rng.uniform(0.25, 0.75)
        pos[:, 0] = (
            amp_x
            * env
            * (
                bias * 0.5 * (1.0 - np.cos(2.0 * math.pi * freq_x * tau))
                + (1.0 - bias) * np.sin(2.0 * math.pi * freq_x * tau)
            )
        )
        pos[:, 1] = (
            rng.uniform(-0.2, 0.2) * env * np.sin(2.0 * math.pi * rng.uniform(1.0, 2.5) * tau)
        )
        if rng.random() < 0.5:
            amp_yaw = math.radians(rng.uniform(10.0, 32.0)) * rng.choice((-1.0, 1.0))
            yaw = amp_yaw * env * np.sin(2.0 * math.pi * rng.uniform(1.0, 2.5) * tau)
            pitch = (
                math.radians(rng.uniform(-4.0, 4.0))
                * env
                * np.sin(2.0 * math.pi * rng.uniform(0.8, 2.0) * tau)
            )

    elif mode == "far_rise_explore":
        total_z = rng.uniform(5.0, 24.0)
        pos[1:, 2] = _smooth_ramp(0.0, total_z, target_frames - 1, w_hi, w_hi)
        drift_x = rng.uniform(1.0, 5.5) * rng.choice((-1.0, 1.0))
        pos[1:, 0] = _smooth_ramp(0.0, drift_x, target_frames - 1, w_hi, w_hi)
        pos[:, 0] += (
            rng.uniform(0.4, 2.0) * env * np.sin(2.0 * math.pi * rng.uniform(1.0, 2.5) * tau)
        )
        rise_h = rng.uniform(0.4, 1.8)
        pos[:, 1] = (
            -rise_h * env * np.sin(math.pi * rng.uniform(0.8, 2.0) * tau)
            + rng.uniform(-0.3, 0.3) * env * tau
        )
        amp_yaw = math.radians(rng.uniform(18.0, 42.0)) * rng.choice((-1.0, 1.0))
        yaw = (
            amp_yaw
            * env
            * (
                0.65 * np.sin(2.0 * math.pi * rng.uniform(0.8, 1.8) * tau)
                + 0.35 * np.sin(2.0 * math.pi * rng.uniform(1.8, 3.2) * tau)
            )
        )
        amp_pitch = math.radians(rng.uniform(4.0, 11.0)) * rng.choice((-1.0, 1.0))
        pitch = amp_pitch * env * np.sin(2.0 * math.pi * rng.uniform(0.7, 2.0) * tau)

    elif mode == "far_bending_route":
        net_turn = math.radians(rng.uniform(12.0, 44.0)) * rng.choice((-1.0, 1.0))
        h1 = math.radians(rng.uniform(-14.0, 14.0))
        h2 = math.radians(rng.uniform(-8.0, 8.0))
        heading = env * (
            net_turn * (0.5 * (1.0 - np.cos(math.pi * tau)))
            + h1 * np.sin(2.0 * math.pi * rng.uniform(0.8, 1.6) * tau)
            + h2 * np.sin(2.0 * math.pi * rng.uniform(1.6, 2.8) * tau)
        )
        heading = np.clip(heading, math.radians(-52.0), math.radians(52.0))
        mean_v = rng.uniform(0.03, 0.13)
        speed = (
            mean_v
            * env
            * (1.0 + rng.uniform(-0.3, 0.3) * np.sin(2.0 * math.pi * rng.uniform(0.8, 2.2) * tau))
        )
        speed = np.maximum(0.005 * env, speed)
        pos[1:, 0] = np.cumsum(speed[1:] * np.sin(heading[1:]))
        pos[1:, 2] = np.cumsum(speed[1:] * np.cos(heading[1:]))
        pos[:, 1] = rng.uniform(-1.2, 1.2) * env * (0.5 * (1.0 - np.cos(math.pi * tau)))
        follow = rng.uniform(0.55, 1.0)
        gaze_off = (
            math.radians(rng.uniform(-12.0, 12.0))
            * env
            * np.sin(2.0 * math.pi * rng.uniform(0.8, 2.0) * tau)
        )
        yaw = np.clip(follow * heading + gaze_off, math.radians(-55.0), math.radians(55.0))
        pitch = (
            math.radians(rng.uniform(-3.5, 3.5))
            * env
            * np.sin(2.0 * math.pi * rng.uniform(0.8, 1.8) * tau)
        )

    elif mode == "rectangle_revisit":
        rx = rng.uniform(0.8, 2.4) * rng.choice((-1.0, 1.0))
        rz = rng.uniform(0.8, 2.8)
        n_loops = rng.randint(2, 3)
        shape_kind = rng.choice(("rect", "figure8", "diamond"))
        wps = [np.array([0.0, 0.0, 0.0])]
        for _ in range(n_loops):
            if shape_kind == "rect":
                wps.extend(
                    [
                        np.array([rx, 0.0, 0.0]),
                        np.array([rx, 0.0, rz]),
                        np.array([-rx * 0.6, 0.0, rz]),
                        np.array([-rx * 0.6, 0.0, -rz * 0.35]),
                        np.array([0.0, 0.0, 0.0]),
                    ]
                )
            elif shape_kind == "figure8":
                wps.extend(
                    [
                        np.array([rx, 0.0, rz * 0.7]),
                        np.array([0.0, 0.0, rz]),
                        np.array([-rx, 0.0, rz * 0.3]),
                        np.array([0.0, 0.0, 0.0]),
                    ]
                )
            else:
                wps.extend(
                    [
                        np.array([rx, 0.0, rz * 0.5]),
                        np.array([0.0, 0.0, rz]),
                        np.array([-rx, 0.0, rz * 0.5]),
                        np.array([0.0, 0.0, 0.0]),
                    ]
                )
        pos = _smooth_waypoint_curve(
            np.stack(wps, axis=0), target_frames, rng=rng, dwell_range=(2, 6), ease_range=ease_rng
        )
        if rng.random() < 0.5:
            yaw = (
                math.radians(rng.uniform(6.0, 16.0))
                * env
                * np.sin(2.0 * math.pi * rng.uniform(1.0, 2.5) * tau)
            )
            pitch = (
                math.radians(rng.uniform(-4.0, 4.0))
                * env
                * np.sin(2.0 * math.pi * rng.uniform(0.8, 2.0) * tau)
            )

    elif mode == "explore_rise_revisit":
        n_pts = rng.randint(5, 7)
        wps = [np.array([0.0, 0.0, 0.0])]
        for idx in range(1, n_pts):
            if idx in {n_pts // 2, n_pts - 1}:
                wps.append(
                    np.array(
                        [rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.1), rng.uniform(-0.2, 0.4)]
                    )
                )
            else:
                wps.append(
                    np.array(
                        [
                            rng.uniform(-2.4, 2.4),
                            rng.uniform(-1.1, 0.6),
                            rng.uniform(-0.8, 4.2),
                        ]
                    )
                )
        pos = _smooth_waypoint_curve(
            np.stack(wps, axis=0), target_frames, rng=rng, dwell_range=(1, 5), ease_range=ease_rng
        )
        yaw = (
            math.radians(rng.uniform(18.0, 45.0))
            * rng.choice((-1.0, 1.0))
            * env
            * (
                0.6 * np.sin(2.0 * math.pi * rng.uniform(0.9, 2.0) * tau)
                + 0.4 * np.sin(2.0 * math.pi * rng.uniform(2.0, 3.2) * tau)
            )
        )
        pitch = (
            math.radians(rng.uniform(5.0, 12.0))
            * rng.choice((-1.0, 1.0))
            * env
            * np.sin(2.0 * math.pi * rng.uniform(0.8, 2.2) * tau)
        )

    elif mode == "random_forward_wander":
        mean_vz = rng.uniform(0.015, 0.09)
        vz = np.full((target_frames,), mean_vz, dtype=np.float64)
        vx = np.zeros((target_frames,), dtype=np.float64)
        vy = np.zeros((target_frames,), dtype=np.float64)
        for k in range(1, 5):
            vz += (
                rng.uniform(-0.45, 0.45)
                * mean_vz
                * np.sin(2.0 * math.pi * k * tau + rng.uniform(0.0, 2.0 * math.pi))
                / k
            )
            vx += (
                rng.uniform(-0.045, 0.045)
                * np.sin(2.0 * math.pi * k * tau + rng.uniform(0.0, 2.0 * math.pi))
                / k
            )
            vy += (
                rng.uniform(-0.012, 0.012)
                * np.sin(2.0 * math.pi * k * tau + rng.uniform(0.0, 2.0 * math.pi))
                / k
            )
        # Optional brief slowdown / hesitation dips while keeping net forward progress
        for _ in range(rng.randint(0, 2)):
            center = rng.uniform(0.2, 0.85)
            sigma = rng.uniform(0.04, 0.10)
            dip = rng.uniform(0.4, 0.95)
            vz = vz * (1.0 - dip * np.exp(-0.5 * ((tau - center) / sigma) ** 2))
        vx = vx * env
        vy = vy * env
        vz = np.maximum(-0.01, vz) * env
        pos[1:, 0] = np.cumsum(vx[1:])
        pos[1:, 1] = np.cumsum(vy[1:])
        pos[1:, 2] = np.cumsum(vz[1:])
        z_end = max(2.0, float(pos[-1, 2]))
        pos[:, 0] = np.clip(pos[:, 0], -max(3.5, 0.45 * z_end), max(3.5, 0.45 * z_end))
        pos[:, 1] = np.clip(pos[:, 1], -1.2, 1.2)
        raw_yaw = np.zeros((target_frames,), dtype=np.float64)
        raw_pitch = np.zeros((target_frames,), dtype=np.float64)
        for k in range(1, 4):
            raw_yaw += (
                rng.uniform(-1.0, 1.0)
                * np.sin(2.0 * math.pi * k * tau + rng.uniform(0.0, 2.0 * math.pi))
                / k
            )
            raw_pitch += (
                rng.uniform(-1.0, 1.0)
                * np.sin(2.0 * math.pi * k * tau + rng.uniform(0.0, 2.0 * math.pi))
                / k
            )
        raw_yaw = (raw_yaw - raw_yaw[0]) * env
        raw_pitch = (raw_pitch - raw_pitch[0]) * env
        if np.max(np.abs(raw_yaw)) > 1e-6:
            yaw = raw_yaw * (math.radians(rng.uniform(10.0, 35.0)) / float(np.max(np.abs(raw_yaw))))
        if np.max(np.abs(raw_pitch)) > 1e-6:
            pitch = raw_pitch * (
                math.radians(rng.uniform(2.0, 8.0)) / float(np.max(np.abs(raw_pitch)))
            )

    else:  # static_or_slow_creep
        if rng.random() < 0.5:
            if rng.random() < 0.5:
                pass  # pure static hold at origin
            else:
                move_len = min(target_frames - 1, rng.randint(16, 40))
                hold_z = rng.uniform(0.3, 1.8)
                hold_x = rng.uniform(-0.5, 0.5)
                w_e = min(w_hi, max(2, move_len // 3))
                pos[1 : 1 + move_len, 2] = _smooth_ramp(0.0, hold_z, move_len, 0, w_e)
                pos[1 + move_len :, 2] = hold_z
                pos[1 : 1 + move_len, 0] = _smooth_ramp(0.0, hold_x, move_len, 0, w_e)
                pos[1 + move_len :, 0] = hold_x
        else:
            total_z = rng.uniform(0.6, 3.0)
            pos[1:, 2] = _smooth_ramp(0.0, total_z, target_frames - 1, w_hi, w_hi)
            if rng.random() < 0.5:
                pos[:, 0] = (
                    rng.uniform(-0.25, 0.25)
                    * env
                    * np.sin(2.0 * math.pi * rng.uniform(0.5, 1.5) * tau)
                )
                yaw = (
                    math.radians(rng.uniform(-4.0, 4.0))
                    * env
                    * np.sin(2.0 * math.pi * rng.uniform(0.5, 1.5) * tau)
                )

    # Safety bound on initial 47-latent translation norm (< 16.0)
    init_max = float(np.max(np.linalg.norm(pos[: min(47, target_frames)], axis=-1)))
    if init_max > 16.0:
        pos = pos * (16.0 / init_max)
    return _compose_c2w_from_pos_yaw_pitch(pos, yaw, pitch)


def _select_procedural_mode(rng: random.Random, cfg_map: Mapping[str, Any]) -> str:
    raw = cfg_map.get("procedural_weights")
    weights = (
        {str(k): float(v) for k, v in raw.items() if float(v) > 0.0}
        if isinstance(raw, Mapping) and raw
        else DEFAULT_PROCEDURAL_WEIGHTS
    )
    modes = sorted(weights.keys())
    total = sum(weights[m] for m in modes)
    pick = rng.random() * total
    acc = 0.0
    for m in modes:
        acc += weights[m]
        if pick <= acc:
            return m
    return modes[-1]


def build_dynamic_palindrome_cameras(
    views: Any,
    intrinsics: Any,
    *,
    target_latents: int = LONG_VALIDATION_DECODE_LATENTS,
    palindrome_cfg: Mapping[str, Any] | None = None,
    deterministic: bool = False,
    seed: int = 0,
) -> tuple[Any, Any]:
    """Produce ``[B, target_latents, 4, 4]`` W2C viewmats and ``[B, target_latents, 3, 3]`` K."""
    import torch

    from .torch_prope import _invert_se3

    if views.ndim != 4 or intrinsics.ndim != 4 or views.shape[:2] != intrinsics.shape[:2]:
        raise ValueError("views and intrinsics must be batch-aligned [B, N, 4, 4] and [B, N, 3, 3]")
    n_in = int(views.shape[1])
    cfg_map = palindrome_cfg or {}
    procedural_prob = 0.0 if deterministic else float(cfg_map.get("procedural_prob", 0.0))
    if n_in >= target_latents and procedural_prob <= 0.0:
        return views[:, :target_latents].contiguous(), intrinsics[:, :target_latents].contiguous()
    if n_in < target_latents and n_in < 2:
        raise ValueError("palindrome camera synthesis requires at least 2 input camera frames")

    batch = int(views.shape[0])
    device = views.device
    k64 = intrinsics.to(torch.float64)
    c2w = None
    rot_steps = None
    if n_in < target_latents:
        c2w = _invert_se3(views.to(torch.float64))
        c2w[:, 0] = torch.eye(4, device=device, dtype=torch.float64)
        rot_steps = _so3_log(
            torch.matmul(c2w[:, :-1, :3, :3].transpose(-1, -2), c2w[:, 1:, :3, :3])
        )

    out_views = []
    out_ks = []
    static_prob = 0.0 if deterministic else float(cfg_map.get("static_prob", 0.0))
    slow_fwd_prob = 0.0 if deterministic else float(cfg_map.get("slow_forward_prob", 0.0))

    for b in range(batch):
        rng = random.Random(int(seed) + 10007 * b)
        if not deterministic and procedural_prob > 0.0 and rng.random() < procedural_prob:
            proc_mode = _select_procedural_mode(rng, cfg_map)
            pose_np = _sample_procedural_c2w(
                target_latents, mode=proc_mode, rng=rng, palindrome_cfg=cfg_map
            )
            pose = torch.as_tensor(pose_np, device=device, dtype=torch.float64)
            v_out = _invert_se3(pose).to(torch.float32)
            v_out[0] = torch.eye(4, device=device, dtype=torch.float32)
            k_out = k64[b, :1].expand(target_latents, -1, -1).clone().to(torch.float32)
            k_out[:, 2, 2] = 1.0
            out_views.append(v_out)
            out_ks.append(k_out)
            continue

        if n_in >= target_latents:
            out_views.append(views[b, :target_latents].contiguous())
            out_ks.append(intrinsics[b, :target_latents].contiguous())
            continue

        traj_mode = "palindrome"
        if not deterministic and (static_prob > 0.0 or slow_fwd_prob > 0.0):
            roll = rng.random()
            if roll < static_prob:
                traj_mode = "static"
            elif roll < static_prob + slow_fwd_prob:
                traj_mode = "slow_forward_z" if rng.random() < 0.5 else "slow_forward_curve"

        if traj_mode == "slow_forward_z":
            d_total = rng.uniform(0.6, 2.0)
            w_lo_z, w_hi_z = cfg_map.get("ease_window_range", (4, 10))
            w_z = int(rng.randint(int(w_lo_z), int(w_hi_z)))
            z_ramp = (
                np.concatenate(([0.0], _smooth_ramp(0.0, d_total, target_latents - 1, w_z, w_z)))
                if target_latents > 1
                else np.zeros((target_latents,), dtype=np.float64)
            )
            pose = (
                torch.eye(4, device=device, dtype=torch.float64)
                .unsqueeze(0)
                .repeat(target_latents, 1, 1)
            )
            pose[:, 2, 3] = torch.as_tensor(z_ramp, device=device, dtype=torch.float64)
            v_out = _invert_se3(pose).to(torch.float32)
            v_out[0] = torch.eye(4, device=device, dtype=torch.float32)
            k_out = k64[b, :1].expand(target_latents, -1, -1).clone().to(torch.float32)
            k_out[:, 2, 2] = 1.0
            out_views.append(v_out)
            out_ks.append(k_out)
            continue

        u_np = _sample_leg_schedule(
            n_in,
            target_latents,
            palindrome_cfg=palindrome_cfg,
            deterministic=deterministic,
            rng=rng,
            mode=traj_mode,
        )
        u = torch.as_tensor(u_np, device=device, dtype=torch.float64)
        idx = torch.clamp(torch.floor(u).long(), 0, n_in - 2)
        alpha = (u - idx.to(torch.float64)).clamp(0.0, 1.0)

        r_base = c2w[b, idx, :3, :3]
        w_step = rot_steps[b, idx] * alpha.unsqueeze(-1)
        r_interp = torch.matmul(r_base, _so3_exp(w_step))

        t0 = c2w[b, idx, :3, 3]
        t1 = c2w[b, idx + 1, :3, 3]
        t_interp = (1.0 - alpha).unsqueeze(-1) * t0 + alpha.unsqueeze(-1) * t1

        pose = torch.zeros((target_latents, 4, 4), device=device, dtype=torch.float64)
        pose[:, :3, :3] = r_interp
        pose[:, :3, 3] = t_interp
        pose[:, 3, 3] = 1.0
        zero_mask = u <= 1e-9
        if bool(zero_mask.any()):
            pose[zero_mask] = torch.eye(4, device=device, dtype=torch.float64)

        v_out = _invert_se3(pose).to(torch.float32)
        if bool(zero_mask.any()):
            v_out[zero_mask] = torch.eye(4, device=device, dtype=torch.float32)

        k_out = (
            (1.0 - alpha)[:, None, None] * k64[b, idx] + alpha[:, None, None] * k64[b, idx + 1]
        ).to(torch.float32)
        k_out[:, 2, 2] = 1.0
        out_views.append(v_out)
        out_ks.append(k_out)

    return torch.stack(out_views, dim=0).contiguous(), torch.stack(out_ks, dim=0).contiguous()


def align_long_h3_camera(
    tensors: Mapping[str, Any],
    *,
    audit_latents: int = 47,
    max_magnitude: float = 20.0,
) -> tuple[Any, Any]:
    """Align 158f/47l or 957f/282l camera tensors with an initial-window magnitude guard."""
    import torch

    if abs(max_magnitude - 20.0) <= 1e-9 and (
        "camera_token_viewmats" in tensors or "camera_token_K" in tensors
    ):
        return align_h3_camera(tensors, audit_latents=audit_latents)
    if "camera_c2w" not in tensors or "camera_K" not in tensors:
        raise DataContractError("H3 tensors require camera_c2w and camera_K")
    raw_c2w = tensors["camera_c2w"]
    raw_k = tensors["camera_K"]
    if raw_c2w.dtype != torch.float32 or raw_k.dtype != torch.float32:
        raise DataContractError("H3 structured camera artifacts must be FP32")
    n_rows = int(raw_c2w.shape[0])
    if abs(max_magnitude - 20.0) <= 1e-9 and n_rows in {47, 158}:
        return align_h3_camera(tensors, audit_latents=audit_latents)
    if n_rows not in {47, 158, 282, 957}:
        raise DataContractError(
            f"Long H3 camera_c2w must have 47, 158, 282, or 957 rows, got {n_rows}"
        )

    target_latents = 47 if n_rows in {47, 158} else 282
    c2w = raw_c2w.detach().cpu()
    K = raw_k.detach().cpu()
    if n_rows in {158, 957}:
        indices = torch.from_numpy(latent_aligned_pixel_indices(n_rows)).long()
        c2w = c2w.index_select(0, indices)
    if K.shape == (3, 3):
        K = K.unsqueeze(0).expand(target_latents, -1, -1).clone()
    elif K.shape[0] in {158, 957}:
        indices = torch.from_numpy(latent_aligned_pixel_indices(int(K.shape[0]))).long()
        K = K.index_select(0, indices)
    elif K.shape[0] != target_latents:
        raise DataContractError(
            f"Long H3 camera_K must match {target_latents} latents, pixel frames, or one static row"
        )

    validate_absolute_c2w(c2w.numpy())
    validate_normalized_intrinsics(K.numpy())

    def invert_se3_torch(matrices: Any) -> Any:
        rotation = matrices[..., :3, :3]
        rotation_inverse = rotation.transpose(-1, -2)
        output = torch.zeros_like(matrices)
        output[..., :3, :3] = rotation_inverse
        output[..., :3, 3] = -torch.einsum(
            "...ij,...j->...i",
            rotation_inverse,
            matrices[..., :3, 3],
        )
        output[..., 3, 3] = 1.0
        return output

    first_w2c = invert_se3_torch(c2w[:1])[0]
    relative_c2w = torch.matmul(first_w2c.unsqueeze(0), c2w)
    relative_c2w[0] = torch.eye(4, dtype=relative_c2w.dtype)
    views = invert_se3_torch(relative_c2w).contiguous()
    if not bool(torch.isfinite(views).all()):
        raise DataContractError("Long H3 camera viewmats contain non-finite values")
    translation = torch.linalg.vector_norm(views[:audit_latents, :3, 3], dim=-1)
    if (
        float(translation.max()) > max_magnitude
        or float(views[:audit_latents].abs().max()) > max_magnitude
    ):
        raise H3CameraFilterError("H3 camera exceeds the magnitude guards in initial window")
    return views, K.contiguous()


class _SingleConditionSourceStream(H3PreencodedStream):
    """Single-index H3 stream supporting both full preencoded and condition-only shards."""

    def __init__(
        self,
        *,
        allow_condition_only: bool = False,
        domain_filter: str | None = None,
        domain_camera_max_magnitude: Mapping[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        self.allow_condition_only = bool(allow_condition_only)
        self.domain_filter = domain_filter
        self.domain_camera_max_magnitude = {
            str(k): float(v) for k, v in (domain_camera_max_magnitude or {}).items()
        }
        if self.allow_condition_only:
            import tempfile

            saved_audio = bool(kwargs.get("audio_enabled", False))
            raw_contract, norm_profile = _read_long_encoder_contract(
                kwargs["encoder_contract_path"], allow_condition_only=True
            )
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
                json.dump(norm_profile, tmp, sort_keys=True)
                tmp_path = Path(tmp.name)
            try:
                kwargs = {
                    **kwargs,
                    "audio_enabled": False,
                    "encoder_contract_path": str(tmp_path),
                }
                super().__init__(**kwargs)
            finally:
                tmp_path.unlink(missing_ok=True)
            self.encoder_contract = raw_contract
            self.encoder_profile = norm_profile
            self.audio_enabled = saved_audio
        else:
            super().__init__(**kwargs)

    def _initialize_plan(self, *, num_workers: int) -> None:
        from dataclasses import replace

        effective_workers = max(1, int(num_workers))
        if not self.fixed_validation:
            unique_shards = len({row.shard for row in self.rows})
            dp_world = int(self.topology.dp_world_size)
            total_readers = dp_world * effective_workers
            total_occ = sum(int(row.epoch_repeats) for row in self.rows)
            min_shards = max(1, 32 * int(self.topology.node_count))
            if unique_shards < min_shards or total_occ < 64 * total_readers:
                self.sampling = replace(self.sampling, partition_mode="global_occurrence")
                if total_occ < 64 * total_readers:
                    effective_workers = 1
                    total_readers = dp_world
                mult = (
                    dp_world
                    if 0 < len(self.rows) < 8 * dp_world
                    else (
                        math.ceil(total_readers / total_occ) if 0 < total_occ < total_readers else 1
                    )
                )
                if mult > 1:
                    self.rows = tuple(
                        IndexRow.from_mapping(
                            idx,
                            {**dict(row.values), "epoch_repeats": int(row.epoch_repeats) * mult},
                        )
                        for idx, row in enumerate(self.rows)
                    )
        super()._initialize_plan(num_workers=effective_workers)

    def next(self) -> H3ArtifactBatch:
        if self.fixed_validation:
            return super().next()
        max_budget = max(1, sum(len(w.plans) for w in self.plan.workers))
        total_rejected = 0
        worker_rejected = 0
        while True:
            current_worker = self.plan.next_worker
            worker_budget = max(1, len(self.plan.workers[current_worker].plans))
            try:
                return self._next_once()
            except H3CameraFilterError as exc:
                total_rejected += 1
                worker_rejected += 1
                if total_rejected >= max_budget:
                    self.plan.next_worker = (current_worker + 1) % self.plan.num_workers
                    raise H3CameraFilterError(
                        "H3 training sub-stream has no camera-safe candidate on this rank"
                    ) from exc
                if worker_rejected < worker_budget:
                    self.plan.next_worker = current_worker
                else:
                    worker_rejected = 0
                    self.plan.next_worker = (current_worker + 1) % self.plan.num_workers

    def _load_rows(self, index: str) -> tuple[IndexRow, ...]:
        rows = read_index(index)
        if self.domain_filter is not None:
            rows = tuple(
                row
                for row in rows
                if str(row.values.get("dataset") or row.sample_id.split("/")[0])
                == self.domain_filter
            )
        return rows

    def read_artifact(self, row: IndexRow, plan: SamplePlan) -> H3ArtifactBatch:
        dom = str(row.values.get("dataset") or row.sample_id.split("/")[0])
        max_mag = float(self.domain_camera_max_magnitude.get(dom, 20.0))
        if not self.allow_condition_only and abs(max_mag - 20.0) <= 1e-9:
            return super().read_artifact(row, plan)

        payload = self.shards.read(row, _member_for(row))
        if (
            row.values.get("tensor_digest") is not None
            and row.values.get("tensor_digest") != hashlib.blake2s(payload).hexdigest()
        ):
            raise DataContractError("condition sample member differs from its index digest")
        try:
            import torch
            from safetensors.torch import load

            tensors = load(payload)
        except (ImportError, ValueError) as exc:
            raise DataContractError("H3 condition member is not valid safetensors") from exc

        required = {
            "anchor_latents",
            "prompt_embeds",
            "text_token_tags",
            "source_frame_indices",
        }
        if not required <= set(tensors):
            raise DataContractError(f"H3 condition member lacks {sorted(required - set(tensors))}")

        anchor = tensors["anchor_latents"]
        prompt = tensors["prompt_embeds"]
        tags = tensors["text_token_tags"]
        indices = tensors["source_frame_indices"]
        target = tensors.get("target_latents")

        if tuple(anchor.shape) != (24, 1, 48, 84) or anchor.dtype != torch.bfloat16:
            raise DataContractError("H3 condition anchor_latents must be BF16 [24,1,48,84]")
        if target is not None:
            if (
                target.ndim != 4
                or target.shape[0] != 24
                or target.shape[1] not in {47, 282}
                or tuple(target.shape[2:]) != (48, 84)
                or target.dtype != torch.bfloat16
            ):
                raise DataContractError("H3 target_latents geometry/dtype differs")
            if not bool(torch.isfinite(target.float()).all()):
                raise DataContractError("H3 target_latents contains non-finite values")
            target = target.contiguous()
        if prompt.dtype != torch.bfloat16 or prompt.ndim != 2 or prompt.shape[-1] != 5120:
            raise DataContractError("H3 Qwen prompt artifacts must be BF16 [L,5120]")
        if tags.dtype != torch.int64 or tags.shape != prompt.shape[:1]:
            raise DataContractError("H3 text token tags must be INT64 matching prompt length")
        if indices.dtype != torch.int64 or tuple(indices.shape) not in {(158,), (957,)}:
            raise DataContractError("H3 source_frame_indices must be INT64 of length 158 or 957")
        if not np.all(np.diff(indices.numpy()) == 1):
            raise DataContractError("H3 source_frame_indices must be contiguous")
        if int(indices[0].item()) != int(plan.start_frame):
            raise DataContractError("H3 tensor start_frame differs from the sample plan")
        for name, tensor in (("anchor_latents", anchor), ("prompt_embeds", prompt)):
            if not bool(torch.isfinite(tensor.float()).all()):
                raise DataContractError(f"H3 {name} contains non-finite values")

        views, K = align_long_h3_camera(
            tensors,
            audit_latents=self.camera_audit_latents,
            max_magnitude=max_mag,
        )
        metadata = row.values.get("metadata", {})
        source_fps = row.values.get("fps")
        if source_fps is None and isinstance(metadata, Mapping):
            source_fps = metadata.get("source_fps")
        if source_fps is not None:
            source_fps = float(source_fps)
            if not np.isfinite(source_fps) or source_fps <= 0:
                raise DataContractError("H3 source FPS must be positive when present")

        has_audio, audio, valid = False, None, None
        if self.audio_enabled and {"has_audio", "audio_latents", "audio_valid_fraction"} <= set(
            tensors
        ):
            from .audio import read_audio_tensors

            has_audio, audio, valid = read_audio_tensors(tensors)

        return H3ArtifactBatch(
            sample_id=row.sample_id,
            start_frame=plan.start_frame,
            plan_fingerprint=self.current_plan_fingerprint,
            target_latents=target,
            anchor_latents=anchor.contiguous(),
            prompt_embeds=prompt.contiguous(),
            text_token_tags=tags.contiguous(),
            source_frame_indices=indices.contiguous(),
            camera_viewmats=views,
            camera_K=K,
            source_fps=source_fps,
            validation_slot=None,
            validation_noise_seed=None,
            dataset_source=str(row.values.get("dataset") or row.sample_id.split("/")[0]),
            has_audio=has_audio,
            audio_latents=audio,
            audio_valid_fraction=valid,
        )


def _write_filtered_index(rows: Sequence[IndexRow], dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for row in rows:
        payload = dict(row.values)
        lines.append(json.dumps(payload, sort_keys=True))
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(dest)


class H3LongStage2Stream:
    """Weighted multi-source and multi-domain stream for Long Stage2 training & validation."""

    def __init__(
        self,
        *,
        config: Mapping[str, Any],
        index_field: str = "train_index",
        **stream_kwargs: Any,
    ) -> None:
        self.config = config
        self.index_field = index_field
        self.fixed_validation = bool(stream_kwargs.get("fixed_validation", False))
        long_cfg = config.get("data", {}).get("long", {})
        allow_cond = bool(long_cfg.get("allow_condition_only", False))
        sources = list(long_cfg.get("sources") or ())
        top_domains = _validate_weights_map(
            long_cfg.get("domain_weights", {}), "data.long.domain_weights"
        )
        top_mag_map = _validate_magnitude_map(
            long_cfg.get("domain_camera_max_magnitude", {}),
            "data.long.domain_camera_max_magnitude",
        )
        topology: Topology = stream_kwargs["topology"]
        seed = int(stream_kwargs.get("seed", 42))
        self._mix_rng = random.Random(seed + 7919 * int(topology.dp_rank) + 104729)
        self._temp_dir: Any = None

        if self.fixed_validation or (not sources and not top_domains):
            self._streams = [
                _SingleConditionSourceStream(
                    allow_condition_only=allow_cond,
                    domain_camera_max_magnitude=top_mag_map,
                    **stream_kwargs,
                )
            ]
            self._weights = [1.0]
            self._names = ["primary"]
            return

        import tempfile

        self._temp_dir = tempfile.TemporaryDirectory(prefix="solarwm_long_mix_")
        tmp_root = Path(self._temp_dir.name)
        data_cfg = config["data"]
        specs = sources or [{"name": "primary", "weight": 1.0, "domain_weights": top_domains}]
        self._streams = []
        self._weights = []
        self._names = []

        for s_idx, spec in enumerate(specs):
            s_weight = float(spec.get("weight", 1.0))
            if s_weight <= 0.0:
                continue
            merged_data = {**dict(data_cfg)}
            for k in ("index_root", "train_index", "test_index", "encoder_contract_path"):
                if spec.get(k) is not None:
                    merged_data[k] = spec[k]
            s_index = str(resolve_index_path(merged_data, index_field))
            s_kwargs = {
                **stream_kwargs,
                "root": str(spec.get("root", stream_kwargs["root"])),
                "index": s_index,
                "encoder_contract_path": str(
                    spec.get("encoder_contract_path", stream_kwargs["encoder_contract_path"])
                ),
                "cache_dir": spec.get("cache_dir", stream_kwargs.get("cache_dir")),
                "cache_max_gib": float(
                    spec.get("cache_max_gib", stream_kwargs.get("cache_max_gib", 256.0))
                ),
                "seed": seed + 997 * s_idx,
            }
            dom_weights = _validate_weights_map(
                spec.get("domain_weights", top_domains if not sources else {}),
                f"source[{spec['name']}].domain_weights",
            )
            src_mag_map = {
                **top_mag_map,
                **_validate_magnitude_map(
                    spec.get("domain_camera_max_magnitude", {}),
                    f"source[{spec['name']}].domain_camera_max_magnitude",
                ),
            }
            if not dom_weights:
                self._streams.append(
                    _SingleConditionSourceStream(
                        allow_condition_only=allow_cond,
                        domain_camera_max_magnitude=src_mag_map,
                        **s_kwargs,
                    )
                )
                self._weights.append(s_weight)
                self._names.append(str(spec["name"]))
            else:
                all_rows = read_index(s_index)
                by_dom: dict[str, list[IndexRow]] = {}
                for row in all_rows:
                    dom = str(row.values.get("dataset") or row.sample_id.split("/")[0])
                    if dom in dom_weights:
                        by_dom.setdefault(dom, []).append(row)
                dom_total = sum(dom_weights[d] for d in by_dom)
                if dom_total <= 0.0:
                    raise DataContractError(
                        f"No rows in {s_index} matched domain_weights {sorted(dom_weights)}"
                    )
                for d_idx, (dom, d_rows) in enumerate(sorted(by_dom.items())):
                    sub_index = _write_filtered_index(d_rows, tmp_root / f"src_{s_idx}_{dom}.jsonl")
                    sub_kwargs = {
                        **s_kwargs,
                        "index": sub_index,
                        "seed": s_kwargs["seed"] + 31 * d_idx,
                    }
                    self._streams.append(
                        _SingleConditionSourceStream(
                            allow_condition_only=allow_cond,
                            domain_camera_max_magnitude=src_mag_map,
                            **sub_kwargs,
                        )
                    )
                    self._weights.append(s_weight * (dom_weights[dom] / dom_total))
                    self._names.append(f"{spec['name']}:{dom}")

        if not self._streams:
            raise DataContractError("Long Stage2 stream constructed zero active sub-streams")
        total_w = sum(self._weights)
        self._weights = [w / total_w for w in self._weights]

    @property
    def encoder_profile(self) -> Mapping[str, Any]:
        return self._streams[0].encoder_profile

    @property
    def encoder_contract(self) -> Mapping[str, Any]:
        return self._streams[0].encoder_contract

    @property
    def current_plan_fingerprint(self) -> str:
        if len(self._streams) == 1:
            return self._streams[0].current_plan_fingerprint
        digest = hashlib.blake2s(b"solarwm.minimax-h3-long-mix.v1\n")
        for name, w, stream in zip(self._names, self._weights, self._streams, strict=True):
            digest.update(f"{name}\t{w:.8f}\t{stream.current_plan_fingerprint}\n".encode())
        return digest.hexdigest()

    def state_dict(self) -> dict[str, Any]:
        if len(self._streams) == 1:
            return self._streams[0].state_dict()
        return {
            "schema": "solarwm.minimax-h3-long-reader.v1",
            "names": list(self._names),
            "weights": list(self._weights),
            "mix_rng": encode_python_rng_state(self._mix_rng.getstate()),
            "streams": [s.state_dict() for s in self._streams],
        }

    def load_state_dict(self, values: Mapping[str, Any]) -> None:
        if len(self._streams) == 1 and values.get("schema") != "solarwm.minimax-h3-long-reader.v1":
            self._streams[0].load_state_dict(values)
            return
        if values.get("schema") != "solarwm.minimax-h3-long-reader.v1":
            raise DataContractError("Unsupported H3 long reader checkpoint schema")
        raw_streams = values.get("streams")
        if (
            values.get("names") != list(self._names)
            or not isinstance(raw_streams, list)
            or len(raw_streams) != len(self._streams)
        ):
            raise DataContractError("H3 long reader sub-stream topology changed at resume")
        for s, raw in zip(self._streams, raw_streams, strict=True):
            s.load_state_dict(raw)
        self._mix_rng.setstate(decode_python_rng_state(values["mix_rng"]))

    def close(self) -> None:
        for s in self._streams:
            s.close()
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __iter__(self) -> Iterator[H3ArtifactBatch]:
        while True:
            yield self.next()

    def next(self) -> H3ArtifactBatch:
        if len(self._streams) == 1:
            return self._streams[0].next()
        chosen = self._mix_rng.choices(range(len(self._streams)), weights=self._weights, k=1)[0]
        try:
            return self._streams[chosen].next()
        except H3CameraFilterError:
            remaining = [i for i in range(len(self._streams)) if i != chosen]
            last_exc: H3CameraFilterError | None = None
            while remaining:
                rem_weights = [self._weights[i] for i in remaining]
                w_sum = sum(rem_weights)
                pick = (
                    self._mix_rng.choices(remaining, weights=rem_weights, k=1)[0]
                    if w_sum > 0.0
                    else remaining[0]
                )
                try:
                    return self._streams[pick].next()
                except H3CameraFilterError as exc:
                    last_exc = exc
                    remaining.remove(pick)
            assert last_exc is not None
            raise last_exc from None


@dataclass
class StatefulSegmentState:
    inputs: Any
    segment_index: int
    total_segments: int
    tail_clean: tuple[Any, Any] | None = None
    sink_clean: tuple[Any, Any] | None = None
    local_anchor: Any | None = None


class StatefulRolloutSession:
    """Cross-step LongLive buffer retaining detached boundary latents across outer steps."""

    def __init__(self, *, seed: int, role_offset: int, cfg: Mapping[str, Any]) -> None:
        self.base_seed = int(seed) + int(role_offset)
        self.choices = tuple(
            int(c) for c in cfg.get("segment_choices", (cfg.get("max_segments", 6),))
        )
        raw_w = tuple(float(w) for w in cfg.get("segment_weights", (1.0,) * len(self.choices)))
        total_w = sum(raw_w)
        self.weights = tuple(w / total_w for w in raw_w)
        self.last_step_exit_prob = float(cfg.get("last_step_exit_prob", 0.0))
        self.trajectory_index = 0
        self.state: StatefulSegmentState | None = None

    def reset(self) -> None:
        self.state = None

    def _pick_total_segments(self) -> int:
        rng = random.Random(self.base_seed + 131071 * self.trajectory_index)
        self.trajectory_index += 1
        return rng.choices(self.choices, weights=self.weights, k=1)[0]

    def begin_segment(self, fetch_inputs_fn: Any) -> StatefulSegmentState:
        if self.state is None or self.state.segment_index >= self.state.total_segments:
            total_segments = self._pick_total_segments()
            self.state = StatefulSegmentState(
                inputs=fetch_inputs_fn(),
                segment_index=0,
                total_segments=total_segments,
                tail_clean=None,
                local_anchor=None,
            )
        return self.state

    def sample_exit_index(self, *, torch_mod: Any, device: Any, broadcast_fn: Any) -> int:
        u = torch_mod.rand((), device=device)
        k = torch_mod.randint(0, 4, (), device=device, dtype=torch_mod.long)
        chosen = torch_mod.where(
            u < self.last_step_exit_prob,
            torch_mod.full_like(k, 3),
            k,
        )
        broadcast_fn(chosen)
        return int(chosen.item())

    def finish_segment(self, rollout_clean: tuple[Any, Any], *, retain_sink: bool = False) -> None:
        if self.state is None:
            return
        next_idx = self.state.segment_index + 1
        if next_idx >= self.state.total_segments:
            self.state = None
            return
        clean_v, clean_a = rollout_clean
        if retain_sink and self.state.segment_index == 0:
            # Chunk zero is bidirectional within the chunk. Preserve all its source
            # inputs to reconstruct the first three video KV slices after an update.
            self.state.sink_clean = (
                clean_v[:, :, :5].detach().clone(),
                clean_a[:, :, : audio_edge(1)].detach().clone(),
            )
        a0, a1 = audio_edge(4), audio_edge(9)
        self.state.tail_clean = (
            clean_v[:, :, 20:45].detach().clone(),
            clean_a[:, :, a0:a1].detach().clone(),
        )
        self.state.local_anchor = clean_v[:, :, 45:46].detach().clone()
        self.state.segment_index = next_idx
