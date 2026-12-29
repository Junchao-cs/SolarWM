"""DP-sharded training on the independently installed MAGI-2 transformer."""

from __future__ import annotations

import json
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import checkpoint

from .memory import pack_residual, streamed_block, unpack_residual
from .parallel import adapt_model


def expert_key(key):
    return key.endswith((".W_gate_up", ".W_down"))


def shard_span(length, world, rank):
    """Default FSDP2 Shard(0) uses torch.chunk, including empty trailing shards."""
    width = (length + world - 1) // world
    return min(length, rank * width), min(length, (rank + 1) * width)


class _Block(nn.Module):
    """Keep fp32 optimizer shards while using each native kernel's input dtype."""

    def __init__(self, block):
        super().__init__()
        self.low = {n for n, p in block.named_parameters() if p.dtype == torch.bfloat16}
        self.block = block.float()

    def forward(self, x, rope, context):
        weights = {n: p.bfloat16() for n, p in self.block.named_parameters() if n in self.low}
        return torch.func.functional_call(self.block, weights, (x, rope, context))


@torch.no_grad()
def _load_slice(root, key, target, source_dtype, mesh, owner):
    from safetensors import safe_open

    group = mesh["dp"].get_group()
    replica = mesh["dp"].get_local_rank()
    ep = mesh["sp"].get_local_rank()
    low, high = (0, target.shape[0])
    if expert_key(key):
        low = ep * target.shape[0]
        high = low + target.shape[0]
    expected = (target.shape[0] * (mesh["sp"].size() if expert_key(key) else 1), *target.shape[1:])
    if replica == owner:
        with safe_open(str(root), framework="pt", device="cpu") as file:
            matrix = file.get_slice(key)
            if tuple(matrix.get_shape()) != expected:
                raise ValueError(f"checkpoint shape mismatch for {key}")
            value = matrix[low:high]
            if value.dtype != source_dtype:
                raise ValueError(f"checkpoint dtype mismatch for {key}")
            value = value.to(device="cuda", non_blocking=False).contiguous()
    else:
        value = torch.empty(target.shape, dtype=source_dtype, device="cuda")
    # One EP-local tensor is transient. The full EP-local model never exists on device.
    dist.broadcast(value, src=dist.get_global_rank(group, owner), group=group)
    if hasattr(target, "to_local"):
        start, end = shard_span(len(value), mesh["dp"].size(), replica)
        local = target.to_local()
        if local.shape != value[start:end].shape:
            raise ValueError(f"unexpected sharding for {key}")
        local.copy_(value[start:end])
    else:
        target.copy_(value)


class Backbone(nn.Module):
    def __init__(self, mesh, config_path, root, *, stream=False):
        super().__init__()
        from inference.common.magi2_config import load_config
        from inference.infra import parallel
        from inference.model import magi2 as native
        from torch.distributed.fsdp import fully_shard

        self.stream = stream
        self.mesh = mesh
        self.sp = mesh["sp"].size()
        self.rank = mesh["sp"].get_local_rank()
        self.group = mesh["sp"].get_group()
        cfg = load_config(str(config_path)).arch_config
        if cfg.moe_config.num_heads % self.sp or cfg.num_heads_kv % self.sp:
            raise ValueError("attention and expert heads must divide evenly across SP")
        with (
            torch.device("meta"),
            patch.object(parallel, "world_size", lambda: self.sp),
            patch.object(parallel, "rank", lambda: self.rank),
        ):
            core = native.Magi2Transformer(cfg)
        adapt_model(core, native, self.group, stream=stream)
        root = Path(root)
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        if set(index) != set(core.state_dict()):
            raise ValueError("incompatible native implementation or MAGI-2 index")
        files = sorted(set(index.values()))
        owners = {name: i % mesh["dp"].size() for i, name in enumerate(files)}
        if any(Path(f).name != f for f in files):
            raise ValueError("invalid weight index filename")

        def materialize(module, prefix, transformer=False):
            state = module.state_dict()
            unit = _Block(module) if transformer else module
            fully_shard(unit, mesh=mesh["dp"], reshard_after_forward=True)
            unit.to_empty(device=torch.device("cuda", torch.cuda.current_device()))
            for name, tensor in module.state_dict(keep_vars=True).items():
                key = prefix + "." + name
                filename = index[key]
                _load_slice(root / filename, key, tensor, state[name].dtype, mesh, owners[filename])
            return unit

        if not any(k.endswith(".router.weight") for k in index) or not any(
            expert_key(k) for k in index
        ):
            raise ValueError("expected native MAGI-2 routers and experts")
        self.pre = materialize(core.pre_adapter, "pre_adapter")
        self.post = materialize(core.post_adapter, "post_adapter")
        self.pre.rope.reset_buffers()
        self.layers = nn.ModuleList()
        for i, layer in enumerate(core.block.layers):
            if stream:
                layer.forward = MethodType(streamed_block, layer)
            self.layers.append(materialize(layer, f"block.layers.{i}", True))
            if not dist.get_rank():
                print("loaded layer", i + 1, "of", len(core.block.layers), flush=True)
        fully_shard(self, mesh=mesh["dp"], reshard_after_forward=True)
        if not all(
            p.requires_grad and p.dtype == torch.float32 and hasattr(p, "to_local")
            for p in self.parameters()
        ):
            raise RuntimeError("all master parameters must be trainable FSDP shards")

    def forward(self, batch):
        from inference.model.magi2 import TEXT, ForwardContext

        lo, hi = shard_span(len(batch.x), self.sp, self.rank)
        mod = batch.mod[lo:hi]
        ctx = ForwardContext(mod, batch.ends[-1])
        ctx.text_sizes = batch.text_sizes
        ctx.ends, ctx.sp, ctx.group, ctx.rank = batch.ends, self.sp, self.group, self.rank
        start = int((batch.mod[:lo] == TEXT).sum())
        text = batch.text[start : start + ctx.sizes[TEXT]]
        rope = self.pre.rope(batch.coords[lo:hi])
        x = self.pre(batch.x[lo:hi], text, mod)
        t = batch.time[lo:hi]
        x = torch.cat((t.to(x.dtype), x[:, t.size(1) :]), dim=1)[ctx.perm]
        for layer in self.layers:
            if torch.is_grad_enabled():
                # Checkpoint inputs include all residual streams. Stage these in
                # pinned host memory, keeping GPU usage independent of depth.
                offload = (
                    torch.autograd.graph.saved_tensors_hooks(pack_residual, unpack_residual)
                    if self.stream
                    else torch.autograd.graph.save_on_cpu(pin_memory=True)
                )
                with offload:
                    x = checkpoint(
                        layer, x, rope, ctx, use_reentrant=False, preserve_rng_state=False
                    )
            else:
                x = layer(x, rope, ctx)
        return self.post(x[ctx.inv_perm], mod)


@torch.no_grad()
def synchronize_gradients(model, clip):
    """FSDP averages replicas. Sum sequence slices once for shared tensors."""
    norm = torch.zeros(3, device="cuda", dtype=torch.float64)
    for name, param in model.named_parameters():
        if param.grad is None:
            raise RuntimeError(f"missing trainable gradient: {name}")
        grad = param.grad.to_local()
        expert = expert_key(name)
        if not expert and grad.numel():
            dist.all_reduce(grad, group=model.group)
        if expert or model.rank == 0:
            sq = torch.linalg.vector_norm(grad, dtype=torch.float64).square()
            norm[0].add_(sq)
            if expert:
                norm[1].add_(sq)
            elif name.endswith(".router.weight"):
                norm[2].add_(sq)
    dist.all_reduce(norm)
    norm.sqrt_()
    if not torch.isfinite(norm).all() or (norm <= 0).any():
        raise FloatingPointError(f"invalid total/expert/router gradients {norm.tolist()}")
    factor = (clip / (norm[0] + 1e-6)).clamp(max=1)
    for p in model.parameters():
        p.grad.to_local().mul_(factor)
    return norm.tolist()
