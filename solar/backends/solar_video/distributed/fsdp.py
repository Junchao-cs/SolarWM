"""FSDP sharding, selective attention activation checkpointing, and gradient clipping."""

from __future__ import annotations

import contextlib
import functools
import math
import os
from collections.abc import Iterable, Mapping
from typing import Any

SELECTIVE_AC_COUNTERS: dict[str, int] = {"saved_attention_ops": 0}


def initialize_distributed(*, sp_size: int = 1) -> tuple[int, int, Any]:
    """Initialize torch.distributed (if launched under torchrun) and Ulysses SP."""

    import torch
    import torch.distributed as dist

    from .sp import init_sequence_parallel

    if dist.is_available() and not dist.is_initialized() and "RANK" in os.environ:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend)

    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    else:
        rank = 0
        world_size = 1
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    init_sequence_parallel(sp_size)
    return rank, world_size, device


_FROZEN_BASE_GROUPS: dict[tuple[int, int], tuple[Any, Any]] = {}


def _frozen_base_groups(shard_size: int) -> tuple[Any, Any]:
    import torch.distributed as dist

    world, rank = dist.get_world_size(), dist.get_rank()
    if world % shard_size != 0:
        raise ValueError(
            f"world_size={world} must be divisible by frozen_base_shard_size={shard_size}"
        )
    key = (world, shard_size)
    if key not in _FROZEN_BASE_GROUPS:
        shard, replica = None, None
        for first in range(0, world, shard_size):
            ranks = list(range(first, first + shard_size))
            group = dist.new_group(ranks)
            if rank in ranks:
                shard = group
        for offset in range(shard_size):
            ranks = list(range(offset, world, shard_size))
            group = dist.new_group(ranks)
            if rank in ranks:
                replica = group
        _FROZEN_BASE_GROUPS[key] = (shard, replica)
    return _FROZEN_BASE_GROUPS[key]


@functools.cache
def _attention_ops() -> frozenset[Any]:
    """Collect dispatcher-registered native SDPA and FlashAttention forward operators."""

    import torch

    with contextlib.suppress(ImportError):
        import flash_attn  # noqa: F401

    aten_names = (
        "_scaled_dot_product_cudnn_attention",
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_efficient_attention",
        "_scaled_dot_product_flash_attention_for_cpu",
        "_scaled_dot_product_attention_math",
        "_varlen_attn",
    )
    ops: set[Any] = set()
    for name in aten_names:
        if hasattr(torch.ops.aten, name):
            packet = getattr(torch.ops.aten, name)
            ops.add(getattr(packet, "default", packet))

    if hasattr(torch.ops, "flash_attn"):
        flash_ns = torch.ops.flash_attn
        for name in ("_flash_attn_forward", "_flash_attn_varlen_forward"):
            if hasattr(flash_ns, name):
                packet = getattr(flash_ns, name)
                ops.add(getattr(packet, "default", packet))

    if hasattr(torch.ops, "higher_order") and hasattr(torch.ops.higher_order, "flex_attention"):
        ops.add(torch.ops.higher_order.flex_attention)

    return frozenset(ops)


def keep_attention_policy(ctx: Any, op: Any, *args: Any, **kwargs: Any) -> Any:
    """Selective activation-checkpointing policy saving SDPA attention kernel outputs."""

    from torch.utils.checkpoint import CheckpointPolicy

    del ctx, args, kwargs
    if op in _attention_ops():
        SELECTIVE_AC_COUNTERS["saved_attention_ops"] += 1
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def selective_attention_context_fn() -> Any:
    """Return a non-reentrant checkpoint ``context_fn`` that caches attention outputs."""

    from torch.utils.checkpoint import create_selective_checkpoint_contexts

    return functools.partial(create_selective_checkpoint_contexts, keep_attention_policy)


def block_checkpoint_wrapper(module: Any, *, save_attention: bool = False) -> Any:
    """Wrap one transformer block with inner non-reentrant activation checkpointing."""

    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        checkpoint_wrapper,
    )

    if not save_attention:
        return checkpoint_wrapper(module, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
    return checkpoint_wrapper(
        module,
        checkpoint_impl=CheckpointImpl.NO_REENTRANT,
        context_fn=selective_attention_context_fn(),
    )


def apply_block_activation_checkpointing(
    model: Any,
    *,
    block_types: tuple[type[Any], ...],
    ckpt_stride: int = 1,
    saved_attention_blocks: int = 0,
    no_ac_blocks: int = 0,
) -> dict[str, int]:
    """Apply inner non-reentrant AC with ``saved_attention_blocks`` and tail ``no_ac_blocks``."""

    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        apply_activation_checkpointing,
    )

    blocks_in_order = [m for m in model.modules() if isinstance(m, block_types)]
    num_blocks = len(blocks_in_order)
    clamped_no_ac = max(0, min(int(no_ac_blocks), num_blocks))
    clamped_saved = max(0, min(int(saved_attention_blocks), num_blocks))
    stride = max(1, int(ckpt_stride))

    plain_ids = (
        {id(m) for m in blocks_in_order[num_blocks - clamped_no_ac :]}
        if clamped_no_ac > 0
        else set()
    )
    keep_ids = {id(m) for m in blocks_in_order[:clamped_saved]} if clamped_saved > 0 else set()
    eligible_ids = {
        id(m)
        for idx, m in enumerate(blocks_in_order)
        if (idx % stride) == 0 and id(m) not in plain_ids
    }

    if eligible_ids:
        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=lambda submodule: block_checkpoint_wrapper(
                submodule, save_attention=id(submodule) in keep_ids
            ),
            check_fn=lambda submodule: (
                isinstance(submodule, block_types) and id(submodule) in eligible_ids
            ),
        )

    return {
        "total_blocks": num_blocks,
        "checkpointed_blocks": len(eligible_ids),
        "saved_attention_blocks": len(eligible_ids & keep_ids),
        "no_ac_blocks": len(plain_ids),
    }


def wrap_fsdp(
    model: Any,
    fsdp_cfg: Mapping[str, Any] | None,
    *,
    device: Any,
    saved_attention_blocks: int | None = None,
    no_ac_blocks: int | None = None,
    activation_checkpointing: bool | None = None,
    full: bool = False,
) -> Any:
    """Apply FSDP sharding and inner non-reentrant block activation checkpointing."""

    import torch
    import torch.distributed as dist

    if not fsdp_cfg:
        return model.to(device)

    use_ckpt = (
        bool(fsdp_cfg.get("activation_checkpointing", True))
        if activation_checkpointing is None
        else bool(activation_checkpointing)
    )
    ckpt_stride = max(1, int(fsdp_cfg.get("checkpoint_every_n_blocks", 1)))
    resolved_saved = max(
        0,
        int(fsdp_cfg.get("saved_attention_blocks", 0))
        if saved_attention_blocks is None
        else int(saved_attention_blocks),
    )
    resolved_no_ac = max(
        0,
        int(fsdp_cfg.get("no_ac_blocks", 0)) if no_ac_blocks is None else int(no_ac_blocks),
    )
    base = model.get_base_model() if hasattr(model, "get_base_model") else model

    use_dist_fsdp = (
        dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size() > 1
        and (full or getattr(device, "type", "cpu") == "cuda")
    )
    if not use_dist_fsdp:
        if use_ckpt:
            if hasattr(base, "enable_gradient_checkpointing"):
                base.enable_gradient_checkpointing()
            base._solar_video_ckpt_stride = ckpt_stride
            base._solar_video_saved_attention_blocks = resolved_saved
            base._solar_video_no_ac_blocks = resolved_no_ac
        else:
            if hasattr(base, "disable_gradient_checkpointing"):
                base.disable_gradient_checkpointing()
            elif hasattr(base, "gradient_checkpointing"):
                base.gradient_checkpointing = False
            base._solar_video_ckpt_stride = -1
            base._solar_video_saved_attention_blocks = 0
            base._solar_video_no_ac_blocks = 0
        return model.to(device)

    # Under distributed FSDP, disable outer model-loop checkpointing and instead apply
    # inner non-reentrant CheckpointWrapper inside each FSDP block unit so FSDP unshards
    # each block once during backward without corrupting _ExecOrderData on stride > 1.
    if hasattr(base, "disable_gradient_checkpointing"):
        base.disable_gradient_checkpointing()
    elif hasattr(base, "gradient_checkpointing"):
        base.gradient_checkpointing = False
    base._solar_video_ckpt_stride = -1
    base._solar_video_saved_attention_blocks = 0
    base._solar_video_no_ac_blocks = 0

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    strategy_name = str(fsdp_cfg.get("sharding_strategy", "FULL_SHARD")).upper()
    strategy = getattr(ShardingStrategy, strategy_name)
    process_group = None
    if strategy == ShardingStrategy.HYBRID_SHARD and fsdp_cfg.get("frozen_base_shard_size"):
        process_group = _frozen_base_groups(int(fsdp_cfg["frozen_base_shard_size"]))

    block_cls = set()
    if hasattr(base, "transformer_blocks") and len(base.transformer_blocks) > 0:
        block_cls.add(type(base.transformer_blocks[0]))

    wrap_policy = (
        functools.partial(transformer_auto_wrap_policy, transformer_layer_cls=block_cls)
        if block_cls
        else None
    )

    if full:
        # Mixed native dtypes cannot share a FlatParameter. Each FP32 projection
        # is a separately invoked module, so wrap it outside the BF16 block stack.
        owners = {
            id(module)
            for name, module in base.named_modules()
            if name
            in (
                "proj_in",
                "audio_proj_in",
                "proj_out",
                "audio_proj_out",
                "time_embedder",
                "delta_embedding",
                "norm_out",
            )
            and any(True for _ in module.parameters())
        }

        def full_policy(module: Any, recurse: bool, nonwrapped_numel: int) -> bool:
            return recurse or type(module) in block_cls or id(module) in owners

        wrap_policy = full_policy

    reduce_name = fsdp_cfg.get("reduce_dtype", "float32")
    reduce_dtype = getattr(torch, str(reduce_name)) if reduce_name else torch.float32
    param_name = fsdp_cfg.get("param_dtype")
    param_dtype = getattr(torch, str(param_name)) if param_name else None
    mp = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=None)

    preserve_dtype = bool(fsdp_cfg.get("preserve_checkpoint_dtype", True))
    shard_trainable = bool(fsdp_cfg.get("shard_trainable_params", False))
    named_params = list(model.named_parameters())

    def _is_lora_param(name: str) -> bool:
        return ".lora_" in f".{name}"

    frozen_base_params = [
        param
        for name, param in named_params
        if not param.requires_grad and not _is_lora_param(name)
    ]
    dominant_dtype = None
    if preserve_dtype and frozen_base_params:
        bytes_by_dtype: dict[Any, int] = {}
        for param in frozen_base_params:
            bytes_by_dtype[param.dtype] = (
                bytes_by_dtype.get(param.dtype, 0) + param.numel() * param.element_size()
            )
        dominant_dtype = max(bytes_by_dtype, key=bytes_by_dtype.__getitem__)

    ignored_list = [
        param
        for name, param in named_params
        if (not shard_trainable and (param.requires_grad or _is_lora_param(name)))
        or (dominant_dtype is not None and param.dtype != dominant_dtype)
    ]
    sharded = FSDP(
        model,
        sharding_strategy=strategy,
        process_group=process_group,
        auto_wrap_policy=wrap_policy,
        mixed_precision=mp,
        ignored_states=ignored_list or None,
        device_id=device,
        use_orig_params=True,
        sync_module_states=False,
        forward_prefetch=bool(fsdp_cfg.get("forward_prefetch", True)),
        limit_all_gathers=bool(fsdp_cfg.get("limit_all_gathers", True)),
    )

    if use_ckpt and block_cls:
        apply_block_activation_checkpointing(
            sharded,
            block_types=tuple(block_cls),
            ckpt_stride=ckpt_stride,
            saved_attention_blocks=resolved_saved,
            no_ac_blocks=resolved_no_ac,
        )

    torch.cuda.empty_cache()
    return sharded


def finite_clip_norm(parameters: Iterable[Any], max_norm: float) -> tuple[bool, float]:
    """Clip parameter gradients with an overflow-safe FP64 global L2 norm."""

    import torch

    max_norm = float(max_norm)
    if not math.isfinite(max_norm) or max_norm <= 0.0:
        raise ValueError("max_norm must be finite and positive")
    grads = [p.grad for p in parameters if getattr(p, "grad", None) is not None]
    if not grads:
        raise RuntimeError("optimizer step has no gradients to clip")
    device = grads[0].device
    squared = torch.zeros((), device=device, dtype=torch.float64)
    for grad in grads:
        detached = grad.detach()
        local_max = detached.abs().amax().double()
        safe = torch.where(local_max > 0, local_max, torch.ones_like(local_max))
        scaled = torch.linalg.vector_norm(
            (detached.float() / safe.float()), ord=2, dtype=torch.float32
        )
        squared.add_((local_max * scaled.double()).square())
    norm = squared.sqrt()
    is_finite = bool(torch.isfinite(norm).item())
    if is_finite:
        coef = min(1.0, max_norm / (float(norm.item()) + 1.0e-6))
        if coef < 1.0:
            with torch.no_grad():
                for grad in grads:
                    grad.mul_(coef)
    return is_finite, float(norm.float().item())


__all__ = [
    "SELECTIVE_AC_COUNTERS",
    "apply_block_activation_checkpointing",
    "block_checkpoint_wrapper",
    "finite_clip_norm",
    "initialize_distributed",
    "keep_attention_policy",
    "selective_attention_context_fn",
    "wrap_fsdp",
]
