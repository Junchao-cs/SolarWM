"""Joint SGF outer steps, preserving the video Stage2 optimizer/EMA lifecycle."""

from __future__ import annotations

import time
from collections.abc import Mapping
from contextlib import contextmanager
from typing import Any

from solar.training.masked_objective import supervised_mean_scale
from solar.training.sgf import should_update_student

from .distributed import get_sp_rank, get_sp_size


def adaptive_warmup_enabled(train_cfg: Mapping[str, Any]) -> bool:
    return (
        int(train_cfg.get("critic_warmup_steps", 0)) == 0
        and int(train_cfg.get("critic_warmup_max", 0)) > 0
    )


def _logical_sum(runtime: Any, values: list[float]) -> Any:
    totals = runtime.torch.tensor(values, device=runtime.device, dtype=runtime.torch.float64)
    if get_sp_rank() != 0:
        totals.zero_()
    if runtime.dist.is_initialized():
        runtime.dist.all_reduce(totals)
    return totals


def _inputs(runtime: Any) -> tuple[Any, Any, float]:
    batch = runtime._next_batch_collective()
    valid = runtime.core.audio_validity(batch)
    count, supervised = _logical_sum(runtime, [1.0, float(valid.sum() > 0)]).tolist()
    scale = supervised_mean_scale(sample_count=count, supervised_weight=supervised)
    return runtime.core.prepare_inputs(batch), valid, scale


def _generated_inputs(runtime: Any, *, include_gt_video: bool) -> Any:
    return runtime.core.prepare_inputs(
        runtime._next_batch_collective(), include_gt_video=include_gt_video
    )


def _long_generated_inputs(runtime: Any) -> Any:
    long_cfg = runtime.config.get("data", {}).get("long", {})
    pal_cfg = long_cfg.get("palindrome") if isinstance(long_cfg, Mapping) else None
    phys = int((pal_cfg or {}).get("physical_latents", 282))
    return runtime.core.prepare_long_inputs(
        runtime._next_batch_collective(),
        target_latents=phys,
        palindrome_cfg=pal_cfg,
    )


def _get_long_session(runtime: Any, attr: str, role_offset: int) -> Any:
    from .long_stage2 import StatefulRolloutSession

    session = getattr(runtime, attr, None)
    if session is None:
        seed = int(runtime.config.get("data", {}).get("seed", 42))
        session = StatefulRolloutSession(
            seed=seed,
            role_offset=role_offset,
            cfg=runtime.train_cfg.get("long_rollout", {}),
        )
        setattr(runtime, attr, session)
    return session


def _metrics(runtime: Any, role: str, losses: Any, *, audio_scale: float = 1.0) -> dict[str, float]:
    _, video, audio = losses
    v, a, count = _logical_sum(
        runtime, [float(video.detach()), float(audio.detach()), 1.0]
    ).tolist()
    v, a = v / count, a / count
    return {
        f"loss_{role}": v + runtime.core.audio_loss_weight * audio_scale * a,
        f"loss_{role}_video": v,
        f"loss_{role}_audio": a,
        f"{role}_audio_supervised_fraction": 1.0,
    }


def _move_optimizer_state(torch_mod: Any, optimizer: Any, device: Any) -> None:
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch_mod.is_tensor(value) and key != "step":
                state[key] = value.to(device=device)


@contextmanager
def _offload_optimizers(runtime: Any, *optimizers: Any):
    device_type = getattr(runtime.device, "type", str(runtime.device))
    if device_type != "cuda":
        yield
        return
    torch = runtime.torch
    for opt in optimizers:
        _move_optimizer_state(torch, opt, "cpu")
    torch.cuda.empty_cache()
    try:
        yield
    finally:
        for opt in optimizers:
            for group in opt.param_groups:
                for param in group["params"]:
                    if param in opt.state:
                        for key, value in list(opt.state[param].items()):
                            if torch.is_tensor(value) and key != "step":
                                opt.state[param][key] = value.to(device=param.device)


def _observe_critic_warmup(runtime: Any, video_loss: float, audio_loss: float) -> None:
    history = getattr(runtime, "critic_warmup_history", None)
    if history is None:
        history = []
        runtime.critic_warmup_history = history
    history.append([float(video_loss), float(audio_loss)])
    if getattr(runtime, "critic_warmup_done", False):
        return
    cfg = runtime.train_cfg
    minimum = int(cfg["critic_warmup_min"])
    maximum = int(cfg["critic_warmup_max"])
    window = int(cfg.get("critic_warmup_window", 10))
    improvement = float(cfg.get("critic_warmup_improvement", 0.05))
    count = len(history)
    stable = False
    if count >= max(minimum, 2 * window):
        old = [sum(x[i] for x in history[-2 * window : -window]) / window for i in range(2)]
        new = [sum(x[i] for x in history[-window:]) / window for i in range(2)]
        stable = all(
            (a - b) / max(abs(a), 1e-12) < improvement for a, b in zip(old, new, strict=True)
        )
    if count >= maximum or stable:
        runtime.critic_warmup_done = True
        runtime.critic_warmup_end = runtime.global_step


def train_joint_sgf_step(runtime: Any) -> dict[str, float]:
    from .stage2_runtime import _critic_attention

    torch, core = runtime.torch, runtime.core
    runtime._step_started = time.monotonic()
    critic = runtime.extra_roles["critic"]
    train_cfg = runtime.train_cfg
    ratio = int(train_cfg["critic_updates_per_student"])

    adaptive = adaptive_warmup_enabled(train_cfg)
    if adaptive:
        warmup_done = bool(getattr(runtime, "critic_warmup_done", False))
        warmup_end = int(getattr(runtime, "critic_warmup_end", 0))
        update = warmup_done and (runtime.global_step - warmup_end) % ratio == 0
        in_warmup = not warmup_done
    else:
        warmup = train_cfg.get("critic_warmup_steps", ratio)
        update = should_update_student(
            runtime.global_step,
            ratio,
            critic_warmup_steps=warmup,
        )
        in_warmup = runtime.global_step < warmup

    ramp_steps = int(train_cfg.get("audio_ramp_student_steps", 0))
    ramp = min(1.0, (runtime.student_step + 1) / ramp_steps) if ramp_steps > 0 else 1.0
    gt_prefix_prob = float(train_cfg.get("gt_prefix_prob", 0.0))
    use_gt_prefix = gt_prefix_prob > 0.0
    gt_prefix_kwargs = (
        dict(
            gt_prefix_prob=gt_prefix_prob,
            gt_prefix_min_chunks=int(train_cfg.get("gt_prefix_min_chunks", 1)),
            gt_prefix_max_chunks=int(train_cfg.get("gt_prefix_max_chunks", 2)),
        )
        if use_gt_prefix
        else {}
    )

    stats: dict[str, float] = dict(
        student_updated=float(update),
        critic_warmup=float(in_warmup),
        loss_student=0.0,
        student_grad_norm=0.0,
        audio_ramp=ramp,
        student_prefix_chunks=0.0,
    )
    from .long_stage2 import long_rollout_enabled

    long_mode = long_rollout_enabled(runtime.config)
    retain_sink = bool(train_cfg.get("student_sink_video_latents", 0))
    if update:
        with _offload_optimizers(runtime, critic["optimizer"]):
            runtime._phase("student_rollout")
            if long_mode:
                stu_session = _get_long_session(runtime, "_student_long_session", 1009)
                seg = stu_session.begin_segment(lambda: _long_generated_inputs(runtime))
                exit_idx = stu_session.sample_exit_index(
                    torch_mod=torch, device=runtime.device, broadcast_fn=core._broadcast
                )
                rollout = runtime._rollout(
                    seg.inputs,
                    exit_index=exit_idx,
                    prefix_chunks=0,
                    segment_index=seg.segment_index,
                    tail_clean=seg.tail_clean,
                    **({"sink_clean": seg.sink_clean} if retain_sink else {}),
                )
                stats["student_segment_index"] = float(seg.segment_index)
                stats["student_total_segments"] = float(seg.total_segments)
                runtime._phase("student_replay_scores")
                losses = core.student_loss(
                    seg.inputs,
                    rollout,
                    runtime.teacher,
                    critic["model"],
                    audio_scale=ramp,
                    segment_index=seg.segment_index,
                    local_anchor=seg.local_anchor,
                )
            else:
                inputs = _generated_inputs(runtime, include_gt_video=use_gt_prefix)
                rollout = runtime._rollout(inputs, **gt_prefix_kwargs)
                stats["student_prefix_chunks"] = float(rollout.prefix_chunks)
                runtime._phase("student_replay_scores")
                losses = core.student_loss(
                    inputs, rollout, runtime.teacher, critic["model"], audio_scale=ramp
                )
            if not bool(torch.isfinite(losses[0])):
                raise FloatingPointError("non-finite joint SGF student loss")
            runtime._phase("student_backward")
            (losses[0] / get_sp_size()).backward()
            stats.update(_metrics(runtime, "student", losses, audio_scale=ramp))
            stats["student_grad_norm"] = runtime._finish_update(
                runtime.model, runtime.lora, runtime.optimizer, runtime.scheduler
            )
            runtime.student_step += 1
            runtime._student_ema_update()
            if long_mode:
                stu_session.finish_segment(rollout.clean, retain_sink=retain_sink)
                del rollout, losses
            else:
                del inputs, rollout, losses

    with _offload_optimizers(runtime, runtime.optimizer):
        runtime._phase("critic_rollout")
        if long_mode:
            crit_session = _get_long_session(runtime, "_critic_long_session", 2003)
            c_seg = crit_session.begin_segment(lambda: _long_generated_inputs(runtime))
            c_exit = crit_session.sample_exit_index(
                torch_mod=torch, device=runtime.device, broadcast_fn=core._broadcast
            )
            rollout = runtime._rollout(
                c_seg.inputs,
                exit_index=c_exit,
                prefix_chunks=0,
                segment_index=c_seg.segment_index,
                tail_clean=c_seg.tail_clean,
                **({"sink_clean": c_seg.sink_clean} if retain_sink else {}),
            )
            stats["critic_segment_index"] = float(c_seg.segment_index)
            stats["critic_total_segments"] = float(c_seg.total_segments)
            stats["critic_prefix_chunks"] = 0.0
            runtime._phase("critic_replay_forward")
            with _critic_attention():
                losses = core.critic_loss(
                    c_seg.inputs,
                    rollout,
                    critic["model"],
                    segment_index=c_seg.segment_index,
                    local_anchor=c_seg.local_anchor,
                )
                if not bool(torch.isfinite(losses[0])):
                    raise FloatingPointError("non-finite joint SGF critic loss")
                runtime._phase("critic_backward")
                (losses[0] / get_sp_size()).backward()
        else:
            inputs = _generated_inputs(runtime, include_gt_video=use_gt_prefix)
            rollout = runtime._rollout(inputs, **gt_prefix_kwargs)
            stats["critic_prefix_chunks"] = float(rollout.prefix_chunks)
            runtime._phase("critic_replay_forward")
            with _critic_attention():
                losses = core.critic_loss(inputs, rollout, critic["model"])
                if not bool(torch.isfinite(losses[0])):
                    raise FloatingPointError("non-finite joint SGF critic loss")
                runtime._phase("critic_backward")
                (losses[0] / get_sp_size()).backward()
        stats.update(_metrics(runtime, "critic", losses))
        stats["critic_grad_norm"] = runtime._finish_update(
            critic["model"], critic["lora"], critic["optimizer"], critic["scheduler"]
        )
        if long_mode:
            crit_session.finish_segment(rollout.clean, retain_sink=retain_sink)
            del rollout, losses
        else:
            del inputs, rollout, losses

    runtime._global_step += 1
    if adaptive:
        _observe_critic_warmup(runtime, stats["loss_critic_video"], stats["loss_critic_audio"])
        stats["critic_warmup_done"] = float(getattr(runtime, "critic_warmup_done", False))
        stats["critic_warmup_end"] = float(getattr(runtime, "critic_warmup_end", 0))

    stats.update(
        student_step=float(runtime.student_step),
        loss=stats["loss_student"] if update else stats["loss_critic"],
        lr=float(runtime.optimizer.param_groups[0]["lr"]),
        critic_lr=float(critic["optimizer"].param_groups[0]["lr"]),
        compute_time_s=time.monotonic() - runtime._step_started,
    )
    if runtime.is_main:
        print(
            f"[h3-sgf-audio] outer_step={runtime.global_step} student_step={runtime.student_step} "
            f"critic_warmup={int(stats['critic_warmup'])} ramp={ramp:.3f} "
            f"student_loss={stats['loss_student']:.6f} critic_loss={stats['loss_critic']:.6f} "
            f"critic_video={stats['loss_critic_video']:.6f} "
            f"critic_audio={stats['loss_critic_audio']:.6f} "
            f"stu_pfx={int(stats['student_prefix_chunks'])} "
            f"crit_pfx={int(stats['critic_prefix_chunks'])} "
            f"compute_time_s={stats['compute_time_s']:.2f}",
            flush=True,
        )
    return stats
