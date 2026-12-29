"""DP-sharded training on the independently installed MAGI-2 transformer."""

from __future__ import annotations

import json
from contextlib import contextmanager, nullcontext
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


def is_router(name):
    return name.endswith(".router.weight")


def frozen_parameter(name, freeze_router, freeze_routed_experts):
    return (freeze_router and is_router(name)) or (freeze_routed_experts and expert_key(name))


def freeze_native(module, *, freeze_router, freeze_routed_experts):
    """Keep routing, weighting and expert input derivatives in the regular graph."""
    for name, param in module.named_parameters():
        if frozen_parameter(name, freeze_router, freeze_routed_experts):
            param.requires_grad_(False)


def shard_span(length, world, rank):
    """Default FSDP2 Shard(0) uses torch.chunk, including empty trailing shards."""
    width = (length + world - 1) // world
    return min(length, rank * width), min(length, (rank + 1) * width)


class _Block(nn.Module):
    """Keep fp32 optimizer shards while using each native kernel's input dtype."""

    def __init__(self, block, *, native_experts=False):
        super().__init__()
        self.low = {
            name
            for name, p in block.named_parameters()
            if p.dtype == torch.bfloat16 and not (native_experts and expert_key(name))
        }
        if not native_experts:
            self.block = block.float()
            return
        # Construct FP32 masters only for the tensors cast at the kernel boundary.
        # The frozen routed matrices are already in their native BF16 format.
        for name in sorted(self.low):
            path, _, field = name.rpartition(".")
            owner = block.get_submodule(path)
            param = getattr(owner, field)
            setattr(owner, field, nn.Parameter(param.float(), requires_grad=param.requires_grad))
        self.block = block

    @contextmanager
    def _retain_replayed_experts(self):
        routed = self.block.mlp.moe_mlp
        routed.set_reshard_after_forward(False, recurse=False)
        try:
            yield
        finally:
            routed.set_reshard_after_forward(True, recurse=False)

    def checkpoint_contexts(self):
        # The normal forward reshards. Replay loads the frozen matrices once
        # and the nested FSDP post-backward hook releases them after the VJP.
        routed = getattr(self.block.mlp, "moe_mlp", None)
        if hasattr(routed, "set_reshard_after_forward"):
            return nullcontext(), self._retain_replayed_experts()
        return nullcontext(), nullcontext()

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
    def __init__(
        self,
        mesh,
        config_path,
        root,
        *,
        stream=False,
        freeze_router=False,
        freeze_routed_experts=False,
    ):
        super().__init__()
        from inference.common.magi2_config import load_config
        from inference.infra import parallel
        from inference.model import magi2 as native
        from torch.distributed.fsdp import fully_shard

        self.stream = stream
        self.freeze_router = freeze_router
        self.freeze_routed_experts = freeze_routed_experts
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
        freeze_native(
            core, freeze_router=freeze_router, freeze_routed_experts=freeze_routed_experts
        )
        root = Path(root)
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        if set(index) != set(core.state_dict()):
            raise ValueError("incompatible native implementation or MAGI-2 index")
        files = sorted(set(index.values()))
        owners = {name: i % mesh["dp"].size() for i, name in enumerate(files)}
        if any(Path(f).name != f for f in files):
            raise ValueError("invalid weight index filename")

        native_experts = freeze_router and freeze_routed_experts

        def materialize(module, prefix, transformer=False):
            state = module.state_dict()
            unit = _Block(module, native_experts=native_experts) if transformer else module
            ignored = set()
            if native_experts and transformer and isinstance(module.mlp, native.MoELayer):
                # FSDP2 on PyTorch 2.8 requires one original dtype per group.
                # Replicate only the small, immutable FP32 gate. The nested
                # BF16 group owns both routed matrices, including their replay.
                routed = module.mlp.moe_mlp
                ignored.add(routed.router.weight)
                fully_shard(
                    routed, mesh=mesh["dp"], reshard_after_forward=True, ignored_params=ignored
                )
            fully_shard(unit, mesh=mesh["dp"], reshard_after_forward=True, ignored_params=ignored)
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
            if native_experts and isinstance(layer.mlp, native.MoELayer):
                # Replayed child calls can change FSDP's implicit backward order.
                # Prefetch the preceding block, never an already finished expert.
                previous = self.layers[i - 1] if i else self.pre
                layer.mlp.moe_mlp.set_modules_to_backward_prefetch([previous])
            if not dist.get_rank():
                print("loaded layer", i + 1, "of", len(core.block.layers), flush=True)
        ignored = {p for name, p in self.named_parameters() if native_experts and is_router(name)}
        fully_shard(self, mesh=mesh["dp"], reshard_after_forward=True, ignored_params=ignored)

        def parameter_matches(name, param):
            trainable = not frozen_parameter(name, freeze_router, freeze_routed_experts)
            dtype = torch.bfloat16 if native_experts and expert_key(name) else torch.float32
            sharded = not (native_experts and is_router(name))
            return (
                param.requires_grad == trainable
                and param.dtype == dtype
                and hasattr(param, "to_local") == sharded
            )

        if not all(parameter_matches(name, p) for name, p in self.named_parameters()):
            raise RuntimeError("unexpected master parameter dtype, sharding or training mask")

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
                        layer,
                        x,
                        rope,
                        ctx,
                        use_reentrant=False,
                        preserve_rng_state=False,
                        context_fn=layer.checkpoint_contexts,
                    )
            else:
                x = layer(x, rope, ctx)
        return self.post(x[ctx.inv_perm], mod)


@torch.no_grad()
def synchronize_gradients(model, clip):
    """FSDP averages replicas. Sum sequence slices once for shared tensors."""
    norm = torch.zeros(3, device=next(model.parameters()).device, dtype=torch.float64)
    frozen = model.freeze_router
    frozen_experts = model.freeze_routed_experts
    for name, param in model.named_parameters():
        if frozen_parameter(name, frozen, frozen_experts):
            if param.requires_grad or param.grad is not None:
                raise RuntimeError(f"unexpected gradient on frozen parameter: {name}")
            continue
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
            elif is_router(name):
                norm[2].add_(sq)
    dist.all_reduce(norm)
    norm.sqrt_()
    active = norm.new_tensor([True, not frozen_experts, not frozen], dtype=torch.bool)
    if not torch.isfinite(norm).all() or not torch.equal(norm > 0, active):
        raise FloatingPointError(f"invalid total/expert/router gradients {norm.tolist()}")
    factor = (clip / (norm[0] + 1e-6)).clamp(max=1)
    for p in model.parameters():
        if p.requires_grad:
            p.grad.to_local().mul_(factor)
    return norm.tolist()
