"""Unified training runner for variable-length video and audio."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from solar.backends.solar_video.config import resolve_parallel_config, validate_config
from solar.backends.solar_video.data.packing import PackedSampleBatch
from solar.backends.solar_video.data.prefetch import resolve_auxiliary_file
from solar.backends.solar_video.data.stream import PreencodedStream, build_training_stream
from solar.backends.solar_video.distributed.fsdp import (
    finite_clip_norm,
    initialize_distributed,
    wrap_fsdp,
)
from solar.backends.solar_video.distributed.sp import (
    get_dp_rank,
    get_dp_world_size,
    get_sp_rank,
    get_sp_size,
    sync_lora_gradients,
)
from solar.backends.solar_video.modeling.cfg_adapter import (
    AuxiliaryLoRAController,
    attach_cfg_training_adapter,
)
from solar.backends.solar_video.modeling.loader import (
    load_base_transformer,
    load_silence_latents,
    load_uncond_prompt_cache,
)
from solar.backends.solar_video.modeling.lora import LoRARuntime, inject_lora
from solar.backends.solar_video.modeling.speedup import (
    activate_speedup_modules,
    resolve_ac_block_counts,
)
from solar.errors import ConfigurationError

from .checkpoint import (
    initialize_role_from_spec,
    load_lora_weights_from_path,
    resume_full_checkpoint,
    save_checkpoint,
)
from .ema import ShardedEMA
from .geometry import packed_grid
from .objectives import supervised_mean_scale
from .optim import build_optimizer_and_scheduler
from .stage0p5 import Stage0p5Core
from .stage1 import Stage1Core


@contextmanager
def _disabled_cfg_adapter(controller: AuxiliaryLoRAController | None) -> Any:
    if controller is None:
        yield
        return
    prev = controller.enabled
    controller.disable()
    try:
        yield
    finally:
        controller.enabled = prev


def _build_role_model(
    config: Mapping[str, Any],
    *,
    device: Any,
    trainable: bool,
    role: str = "student",
    init_spec: Mapping[str, Any] | None = None,
    assistant_key: str | None = None,
    enable_anyflow: bool = False,
    model_builder: Callable[[Mapping[str, Any]], Any] | None = None,
) -> tuple[Any, LoRARuntime, AuxiliaryLoRAController | None]:
    model_cfg = config["model"]
    train_cfg = config["train"]
    stage_name = str(train_cfg.get("stage", "stage0p5"))
    base = (
        model_builder(model_cfg).to(device)
        if model_builder is not None
        else load_base_transformer(model_cfg, device=device)
    )
    if enable_anyflow:
        base.enable_anyflow_conditioning(gate=float(train_cfg.get("anyflow_gate", 0.25)))
    wrapped, lora = inject_lora(base, model_cfg["adapter"])
    wrapped = wrapped.to(device)
    if init_spec is not None:
        initialize_role_from_spec(init_spec, lora, role=role)
    if not trainable:
        for param in lora.parameters:
            param.requires_grad_(False)
    assistant_ctrl = None
    if assistant_key is not None and model_cfg.get(assistant_key) is not None:
        assistant_ctrl = attach_cfg_training_adapter(model=wrapped, spec=model_cfg[assistant_key])
    fsdp_cfg = train_cfg.get("fsdp")
    saved_blocks, no_ac_blocks = resolve_ac_block_counts(
        config,
        stage=stage_name,
        role=role,
        trainable=trainable,
    )
    wrapped = wrap_fsdp(
        wrapped,
        fsdp_cfg,
        device=device,
        saved_attention_blocks=saved_blocks,
        no_ac_blocks=no_ac_blocks,
        activation_checkpointing=(None if trainable else False),
    )
    return wrapped, lora, assistant_ctrl


def _build_stage_core(
    config: Mapping[str, Any],
    *,
    model: Any,
    silence: torch.Tensor,
    device: Any,
    uncond_cache: tuple[torch.Tensor, torch.Tensor] | None,
) -> Stage0p5Core | Stage1Core:
    contract = validate_config(config)
    data_cfg = config["data"]
    train_cfg = config["train"]
    model_cfg = config["model"]
    patch_raw = model_cfg.get("patch_size", (1, 2, 2))
    patch_size = (int(patch_raw[0]), int(patch_raw[1]), int(patch_raw[2]))

    uc_embeds = uncond_cache[0] if uncond_cache is not None else None
    uc_tags = uncond_cache[1] if uncond_cache is not None else None

    if contract.stage == "stage0p5":
        inv_cfg = train_cfg.get("inverse_cfg") or {}
        return Stage0p5Core(
            model,
            silence,
            device,
            encoded_latents=contract.encoded_latents,
            latent_channels=int(data_cfg["latent_channels"]),
            latent_height=int(data_cfg["latent_height"]),
            latent_width=int(data_cfg["latent_width"]),
            patch_size=patch_size,
            audio_enabled=contract.audio_enabled,
            audio_loss_weight=float(train_cfg.get("audio_loss_weight", 0.3)),
            audio_loss_normalization=str(
                train_cfg.get("audio_loss_normalization", "supervised_mean")
            ),
            video_timestep_shift=float(train_cfg.get("video_timestep_shift", 12.0)),
            audio_timestep_shift=float(train_cfg.get("audio_timestep_shift", 3.0)),
            keyframe_noise_augmentation=float(train_cfg.get("keyframe_noise_augmentation", 0.999)),
            coupled_av_timesteps=bool(train_cfg.get("coupled_av_timesteps", False)),
            timestep_min_sigma=float(train_cfg.get("timestep_min_sigma", 0.0)),
            timestep_max_sigma=float(train_cfg.get("timestep_max_sigma", 1.0)),
            inverse_cfg_enabled=bool(inv_cfg.get("enabled", False)),
            inverse_cfg_scale=float(inv_cfg.get("scale", 3.5)),
            inverse_cfg_audio_scale=(
                float(inv_cfg["audio_scale"]) if inv_cfg.get("audio_scale") is not None else None
            ),
            inverse_cfg_schedule=str(inv_cfg.get("schedule", "constant")),
            inverse_cfg_sigma_min=float(inv_cfg.get("sigma_min", 0.15)),
            inverse_cfg_drop_text_prob=float(inv_cfg.get("drop_text_prob", 0.0)),
            inverse_cfg_uncond_mode=str(inv_cfg.get("uncond_mode", "image_only")),
            uncond_prompt_embeds=uc_embeds,
            uncond_text_token_tags=uc_tags,
            loss_reduction=(
                contract.sequence_packing.loss_reduction
                if contract.sequence_packing is not None
                else "sample_mean"
            ),
        )

    if contract.stage in {"stage1", "stage1p5"}:
        rollout_prior_raw = model_cfg.get("rollout_max_prior_clean_chunks")
        return Stage1Core(
            model,
            silence,
            device,
            train_cfg,
            train_target_latents=contract.train_target_latents,
            latent_channels=int(data_cfg["latent_channels"]),
            latent_height=int(data_cfg["latent_height"]),
            latent_width=int(data_cfg["latent_width"]),
            patch_size=patch_size,
            max_prior_clean_chunks=int(model_cfg.get("max_prior_clean_chunks", 8)),
            causal_training_history=str(model_cfg.get("causal_training_history", "windowed")),
            rollout_max_prior_clean_chunks=(
                int(rollout_prior_raw) if rollout_prior_raw is not None else None
            ),
            video_sink_latents=int(model_cfg.get("video_sink_latents", 0)),
            audio_enabled=contract.audio_enabled,
            uncond_prompt_embeds=uc_embeds,
            uncond_text_token_tags=uc_tags,
            loss_reduction=(
                contract.sequence_packing.loss_reduction
                if contract.sequence_packing is not None
                else "sample_mean"
            ),
        )

    raise ValueError(f"unsupported training stage {contract.stage!r}")


def _run_validation_latents(
    config: Mapping[str, Any],
    *,
    core: Stage0p5Core | Stage1Core,
    ema: ShardedEMA | None,
    assistant_ctrl: AuxiliaryLoRAController | None,
    output_dir: Path,
    step: int,
    rank: int,
    text_encoder: Any = None,
) -> dict[str, Any]:
    """Run deterministic latent-space validation across `live` and `ema` passes."""

    val_cfg = config["validation"]
    data_cfg = config["data"]
    stage_name = str(config["train"].get("stage", "stage0p5"))
    stream = PreencodedStream(
        data_cfg,
        split="test",
        text_encoder=text_encoder,
        dp_rank=0,
        dp_world_size=1,
        allow_condition_only=True,
        default_min_encoded_latents=(7 if stage_name in {"stage1", "stage1p5"} else 2),
    )
    probability = float(data_cfg.get("t2va_prob", 0))
    modes = ["i2va"] if probability < 1 else []
    if probability > 0 and (text_encoder is not None or not modes):
        modes.append("t2va")
    try:
        samples = [
            sample
            for mode in modes
            for sample in stream.fixed_samples(
                min(int(val_cfg["sample_count"]), len(stream.rows)),
                seed=int(val_cfg.get("selection_seed", 42)),
                cond_mode=mode,
            )
        ]
    finally:
        stream.close()

    default_decode_latents = int(
        val_cfg.get("decode_latents", val_cfg.get("latent_frames", data_cfg["encoded_latents"]))
    )
    match_sample_latents = bool(val_cfg.get("match_sample_latents", False))
    nfe = int(val_cfg.get("num_inference_steps", 30))
    noise_seed = int(val_cfg.get("noise_seed", 42))
    passes = list(val_cfg.get("passes", ["live", "ema"]))

    summary: dict[str, Any] = {"step": step, "passes": {}}
    with _disabled_cfg_adapter(assistant_ctrl):
        for pass_name in passes:
            if pass_name == "ema" and ema is None:
                continue
            ctx = ema.apply_shadow() if (pass_name == "ema" and ema is not None) else nullcontext()
            norms: list[float] = []
            by_mode: dict[str, list[float]] = {mode: [] for mode in modes}
            with ctx:
                for idx, sample in enumerate(samples):
                    sample_decode = (
                        int(sample.target_latents.shape[1])
                        if (match_sample_latents and sample.target_latents is not None)
                        else default_decode_latents
                    )
                    if sample.segments is not None:
                        sample_decode = sample.segments.video_ends[-1]
                    gen = core.generate(
                        sample,
                        noise_seed=noise_seed + idx % (len(samples) // len(modes)),
                        num_inference_steps=nfe,
                        decode_latents=sample_decode,
                    )
                    norms.append(float(gen.video.float().pow(2).mean().sqrt().item()))
                    by_mode[sample.cond_mode].append(norms[-1])
            summary["passes"][pass_name] = {
                "by_mode": {
                    mode: {"samples": len(vals), "mean_video_rms": sum(vals) / max(len(vals), 1)}
                    for mode, vals in by_mode.items()
                },
                "samples": len(norms),
                "mean_video_rms": sum(norms) / max(len(norms), 1),
            }

    if rank == 0:
        val_dir = output_dir / "validation" / f"step-{step:07d}"
        val_dir.mkdir(parents=True, exist_ok=True)
        (val_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return summary


def _sample_metrics(
    *,
    t2va_count: float,
    total_samples: int,
    resolutions: Sequence[Mapping[str, Any]],
    packs: Sequence[PackedSampleBatch],
    device: Any,
) -> dict[str, float]:
    """Reduce a fixed set of counters even if DP ranks see different resolutions."""
    from solar.backends.solar_video.modeling.geometry import DEFAULT_GEOMETRY

    stride = DEFAULT_GEOMETRY.vae_spatial_compression
    per_size = {(r["height"], r["width"]): 0 for r in resolutions}
    if per_size:
        for pack in packs:
            h, w = packed_grid(pack.samples)
            per_size[h * stride, w * stride] += pack.num_samples

    counts = torch.tensor(
        [t2va_count, total_samples, *per_size.values()], device=device, dtype=torch.float32
    )
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(counts)
    metrics = {"t2va_ratio": float((counts[0] / counts[1].clamp_min(1)).item())}
    by_size = counts[2:].tolist() if per_size else ()
    # Sequence-parallel peers count the same samples, unlike data replicas.
    for (height, width), count in zip(per_size, by_size, strict=True):
        metrics[f"global_samples_{width}x{height}"] = count / get_sp_size()
    return metrics


def run_training(
    config: Mapping[str, Any],
    *,
    model_builder: Callable[[Mapping[str, Any]], Any] | None = None,
    text_encoder: Any = None,
) -> dict[str, Any]:
    """Execute staged solar_video training from ``config`` and return final run metrics."""

    config = resolve_parallel_config(config)
    contract = validate_config(config)
    if contract.action != "train":
        raise ValueError(f"run_training requires action='train', got {contract.action!r}")

    activate_speedup_modules(config)
    rank, world_size, device = initialize_distributed(sp_size=contract.sequence_parallel_size)
    if world_size != config["distributed"]["world_size"]:
        raise ConfigurationError(
            f"launcher world size {world_size} differs from "
            f"distributed.world_size={config['distributed']['world_size']}"
        )
    seed = int(config["data"].get("seed", 42))
    # Replicated LoRA parameters must start from identical values on all DP ranks.
    torch.manual_seed(seed)

    output_dir = Path(str(config["runtime"]["output_dir"]))
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"

    data_cfg = config["data"]
    train_cfg = config["train"]
    ckpt_cfg = config["checkpoint"]
    val_cfg = config["validation"]

    from solar.backends.solar_video.modeling.geometry import audio_latents_for_video

    expected_audio_steps = audio_latents_for_video(contract.pixel_frames)
    silence_path = (
        resolve_auxiliary_file(data_cfg, data_cfg.get("silence_latents_path"))
        if contract.audio_enabled
        else None
    )
    silence = load_silence_latents(
        silence_path,
        expected_steps=expected_audio_steps,
    )
    inv_cfg = train_cfg.get("inverse_cfg") or {}
    uncond_cache = None
    online = data_cfg.get("text_encoding", "preencoded") == "online"
    if (
        not online
        and inv_cfg.get("enabled")
        and (
            str(inv_cfg.get("uncond_mode", "")).lower() == "cached_empty"
            or bool(inv_cfg.get("uncond_cache_path"))
        )
    ):
        uc_path = resolve_auxiliary_file(data_cfg, inv_cfg["uncond_cache_path"])
        assert uc_path is not None
        uncond_cache = load_uncond_prompt_cache(uc_path)

    init_cfg = ckpt_cfg.get("initialization") or {}
    resume_path = ckpt_cfg.get("resume_from")

    enable_anyflow = contract.objective == "anyflow_forward_map"
    student_model, student_lora, assistant_ctrl = _build_role_model(
        config,
        device=device,
        trainable=True,
        role="student",
        init_spec=(init_cfg.get("student") if not resume_path else None),
        assistant_key="training_assistant",
        enable_anyflow=enable_anyflow,
        model_builder=model_builder,
    )

    max_steps = int(train_cfg["max_steps"])
    optimizer, scheduler = build_optimizer_and_scheduler(
        student_lora.parameters,
        train_cfg["optimizer"],
        max_steps=max_steps,
    )

    ema_cfg = ckpt_cfg["ema"]
    ema: ShardedEMA | None = None

    if ema_cfg.get("enabled", True):
        ema = ShardedEMA(
            student_lora.parameter_by_key,
            decay=float(ema_cfg["decay"]),
            start_step=int(ema_cfg.get("start_step", 0)),
            update_every_steps=int(ema_cfg.get("update_every_steps", 1)),
        )
        if not resume_path and "ema" in init_cfg:
            ema_weights = load_lora_weights_from_path(
                init_cfg["ema"]["path"],
                weight_source=str(init_cfg["ema"].get("weight_source", "ema")),
                expected_stage=init_cfg["ema"].get("stage"),
            )
            ema.load_state_dict(
                {"schema": "solar_video.ema.v1", "shadow": ema_weights, "num_updates": 1}
            )

    patch_raw = config["model"].get("patch_size", (1, 2, 2))
    patch_size = (int(patch_raw[0]), int(patch_raw[1]), int(patch_raw[2]))
    if online:
        if text_encoder is None:
            from solar.backends.solar_video.data.online import OnlineTextEncoder

            text_encoder = OnlineTextEncoder.from_config(config["model"], device)
        if inv_cfg.get("enabled"):
            uncond_cache = text_encoder.empty_prompt()

    torch.manual_seed(seed + get_dp_rank())
    stream = build_training_stream(
        data_cfg,
        dp_rank=get_dp_rank(),
        dp_world_size=get_dp_world_size(),
        text_encoder=text_encoder,
        packing_cfg=train_cfg.get("sequence_packing"),
        sp_size=contract.sequence_parallel_size,
        patch_size=patch_size,
        stage=contract.stage,
        forcing_mode=contract.forcing_mode or "upgraded_df",
    )
    core = _build_stage_core(
        config,
        model=student_model,
        silence=silence,
        device=device,
        uncond_cache=uncond_cache,
    )

    start_step = 0
    if resume_path:
        start_step, _ = resume_full_checkpoint(
            resume_path,
            lora=student_lora,
            ema=ema,
            optimizer=optimizer,
            scheduler=scheduler,
            stream=stream,
            dp_rank=get_dp_rank(),
        )

    save_every = int(ckpt_cfg["save_every_steps"])
    save_steps = {int(s) for s in (ckpt_cfg.get("save_steps") or [])}
    save_opt = bool(ckpt_cfg.get("save_optimizer", True))
    val_every = int(val_cfg.get("validate_every_steps", 0))
    smoke_step = int(val_cfg.get("smoke_step", 0))
    grad_accum = int(train_cfg["gradient_accumulation_steps"])
    micro_bsz = int(train_cfg["micro_batch_size"])
    grad_clip = float(train_cfg["optimizer"].get("gradient_clip", 1.0))
    sp_scale = 1.0 / float(get_sp_size())

    last_record: dict[str, Any] = {"step": start_step}

    for step in range(start_step + 1, max_steps + 1):
        t0 = time.monotonic()

        assert isinstance(core, (Stage0p5Core, Stage1Core))
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        total_sub = grad_accum * micro_bsz
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_data0 = time.monotonic()
        batches = [stream.next() for _ in range(total_sub)]
        data_wait_s = max(time.monotonic() - t_data0, stream.consume_wait_time())
        t_comp0 = time.monotonic()
        extra_metrics: dict[str, float]
        packed_batches: list[PackedSampleBatch] = []
        if batches and isinstance(batches[0], PackedSampleBatch):
            packed_batches = [b for b in batches if isinstance(b, PackedSampleBatch)]
            total_samples = sum(b.num_samples for b in packed_batches)
            audio_count = sum(float(b.audio_sample_count) for b in packed_batches)
            t2va_count = sum(float(b.t2va_sample_count) for b in packed_batches)
            core.update_audio_scale = supervised_mean_scale(
                sample_count=float(total_samples), supervised_weight=audio_count
            )
            if (
                contract.sequence_packing is not None
                and contract.sequence_packing.loss_reduction == "token_mean"
            ):
                tot_toks = float(max(sum(b.target_video_tokens for b in packed_batches), 1))
                weights = [float(b.target_video_tokens) / tot_toks for b in packed_batches]
            else:
                denom = float(max(total_samples, 1))
                weights = [float(b.num_samples) / denom for b in packed_batches]
            acc_video = 0.0
            acc_audio = 0.0
            acc_sup_chunks = 0.0
            acc_active = 0
            acc_padded = 0
            rf_acc: dict[str, float] = {}
            rf_weight_acc: dict[str, float] = {}
            for sub_idx, (pack, weight) in enumerate(zip(packed_batches, weights, strict=True)):
                loss = core.forward_loss(
                    pack,
                    noise_seed=seed + step * 10007 + sub_idx * 97 + get_dp_rank(),
                )
                (loss * sp_scale * weight).backward()
                step_loss += float(loss.detach().item()) * weight
                acc_video += float(core.last_losses.get("video_loss", 0.0)) * weight
                acc_audio += float(core.last_losses.get("audio_loss", 0.0)) * weight
                acc_sup_chunks += float(core.last_losses.get("supervised_chunks", 0.0))
                acc_active += int(core.last_losses.get("packed_active_tokens", 0.0))
                acc_padded += int(core.last_losses.get("packed_padded_tokens", 0.0))
                for rf_key in (
                    "resampling_active",
                    "resampled_chunks",
                    "resampling_video_sigma",
                    "resampling_audio_sigma",
                    "resampling_video_rms_err",
                ):
                    if rf_key in core.last_losses:
                        rf_acc[rf_key] = (
                            rf_acc.get(rf_key, 0.0) + float(core.last_losses[rf_key]) * weight
                        )
                        rf_weight_acc[rf_key] = rf_weight_acc.get(rf_key, 0.0) + weight
            extra_metrics = {
                "video_loss": acc_video,
                "audio_loss": acc_audio,
                "has_audio": audio_count / float(max(total_samples, 1)),
                "packed_samples": float(total_samples),
                "packed_active_tokens": float(acc_active),
                "packed_padded_tokens": float(acc_padded),
                "packing_utilization": float(acc_active) / float(max(acc_padded, 1)),
            }
            if acc_sup_chunks > 0.0:
                extra_metrics["supervised_chunks"] = acc_sup_chunks
            for rf_key, rf_sum in rf_acc.items():
                extra_metrics[rf_key] = rf_sum / max(rf_weight_acc[rf_key], 1e-12)
        else:
            audio_count = sum(1.0 for b in batches if b.has_audio)
            t2va_count = sum(1.0 for b in batches if not b.has_anchor)
            core.update_audio_scale = supervised_mean_scale(
                sample_count=float(total_sub), supervised_weight=audio_count
            )
            for sub_idx, sample in enumerate(batches):
                loss = core.forward_loss(
                    sample,
                    noise_seed=seed + step * 10007 + sub_idx * 97 + get_dp_rank(),
                )
                scaled = (loss * sp_scale) / float(total_sub)
                scaled.backward()
                step_loss += float(loss.detach().item()) / float(total_sub)
            extra_metrics = dict(core.last_losses)
            total_samples = total_sub
        extra_metrics.update(
            _sample_metrics(
                t2va_count=t2va_count,
                total_samples=total_samples,
                resolutions=data_cfg.get("resolutions") or (),
                packs=packed_batches,
                device=device,
            )
        )
        sync_lora_gradients(student_lora.parameters)
        is_finite, grad_norm = finite_clip_norm(student_lora.parameters, grad_clip)
        if is_finite:
            optimizer.step()
        scheduler.step()
        if ema is not None:
            ema.update(step)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_mem_gb = float(torch.cuda.max_memory_allocated(device)) / float(1024**3)
        else:
            peak_mem_gb = 0.0
        compute_time_s = time.monotonic() - t_comp0
        step_time_s = time.monotonic() - t0
        active_toks_total = float(
            extra_metrics.get(
                "packed_active_tokens",
                total_sub
                * (
                    contract.encoded_latents
                    * (int(data_cfg["latent_height"]) // 2)
                    * (int(data_cfg["latent_width"]) // 2)
                ),
            )
        )
        active_toks_per_s_gpu = active_toks_total / max(step_time_s * float(get_sp_size()), 1e-9)
        last_record = {
            "step": step,
            "stage": contract.stage,
            **(
                {"forcing_mode": contract.forcing_mode} if contract.forcing_mode is not None else {}
            ),
            "loss": step_loss,
            "grad_norm": grad_norm,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "step_time_s": step_time_s,
            "data_wait_time_s": data_wait_s,
            "compute_time_s": compute_time_s,
            "active_tokens_per_s_gpu": active_toks_per_s_gpu,
            "peak_mem_gb": peak_mem_gb,
            **extra_metrics,
        }
        if rank == 0:
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(last_record, sort_keys=True) + "\n")

        should_validate = (smoke_step > 0 and step == smoke_step) or (
            val_every > 0 and step % val_every == 0
        )
        collective_val = get_sp_size() > 1 or (
            dist.is_available() and dist.is_initialized() and device.type == "cuda"
        )
        if should_validate and (collective_val or get_sp_rank() == 0):
            _run_validation_latents(
                config,
                core=core,
                ema=ema,
                assistant_ctrl=assistant_ctrl,
                output_dir=output_dir,
                step=step,
                rank=rank,
                text_encoder=text_encoder,
            )

        should_save = (
            step in save_steps or (save_every > 0 and step % save_every == 0) or step == max_steps
        )
        if should_save and get_sp_rank() == 0:
            dp_ckpt_dir = output_dir / "checkpoints" / f"step-{step:07d}"
            dp_ckpt_dir.mkdir(parents=True, exist_ok=True)
            dp_state_path = dp_ckpt_dir / f"stream_state_dp{get_dp_rank():02d}.json"
            dp_tmp = dp_state_path.with_name(f".{dp_state_path.name}.{rank}.tmp")
            dp_tmp.write_text(
                json.dumps(dict(stream.state_dict()), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            dp_tmp.replace(dp_state_path)
        if should_save and dist.is_available() and dist.is_initialized():
            dist.barrier()
        if should_save and rank == 0:
            save_checkpoint(
                output_dir,
                step=step,
                stage=contract.stage,
                causal_mode=contract.causal_mode,
                objective=contract.objective,
                lora=student_lora,
                ema=ema,
                optimizer=optimizer,
                scheduler=scheduler,
                stream_state=stream.state_dict(),
                save_optimizer=save_opt,
            )
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    stream.close()
    if assistant_ctrl is not None:
        assistant_ctrl.detach()
    return last_record


__all__ = ["run_training"]
