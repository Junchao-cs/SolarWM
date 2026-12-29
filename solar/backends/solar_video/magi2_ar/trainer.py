"""One deterministic preencoded source per DP replica and update."""

from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from .backbone import Backbone, expert_key, synchronize_gradients
from .catalog import Catalog
from .config import validate
from .memory import local as local_tensor
from .memory import move_moments
from .objective import local_losses
from .packing import AUDIO_FPS, prepare


def _empty(path):
    from safetensors.torch import load_file

    if dist.get_rank() == 0:
        prompt = load_file(path)["text"].cuda()
        if (
            prompt.ndim != 2
            or not len(prompt)
            or prompt.shape[1] != 5120
            or prompt.dtype != torch.bfloat16
            or not torch.isfinite(prompt).all()
        ):
            raise ValueError("invalid native empty prompt")
        length = torch.tensor([len(prompt)], device="cuda")
    else:
        length = torch.zeros(1, dtype=torch.long, device="cuda")
    dist.broadcast(length, 0)
    if dist.get_rank() != 0:
        prompt = torch.empty((int(length), 5120), dtype=torch.bfloat16, device="cuda")
    dist.broadcast(prompt, 0)
    return prompt


def _sample(catalog, mesh, config, step, *, validation=None):
    sp = mesh["sp"]
    position = step * mesh["dp"].size() + mesh["dp"].get_local_rank()
    src = dist.get_global_rank(sp.get_group(), 0)
    if validation:
        position %= len(validation)
    header = [None]
    if sp.get_local_rank() == 0:
        if validation:
            data, meta, epoch = catalog.validation_sample(validation[position])
        else:
            data, meta, epoch = catalog.sample(position)
        fields = {k: meta[k] for k in ("source_sha256", "shot_tokens", "prompt_tokens")}
        header[0] = (fields, epoch, {k: list(v.shape) for k, v in data.items()})
    dist.broadcast_object_list(
        header,
        src=src,
        group=sp.get_group(),
        device=torch.device("cuda", torch.cuda.current_device()),
    )
    fields, epoch, shapes = header[0]
    tensors = {}
    for key, shape in shapes.items():
        value = (
            data[key].cuda().contiguous()
            if sp.get_local_rank() == 0
            else torch.empty(shape, dtype=torch.bfloat16, device="cuda")
        )
        dist.broadcast(value, src=src, group=sp.get_group())
        tensors[key] = value
    return tensors, fields, epoch, config, config["data"]["seed"] + position


@torch.no_grad()
def _unconditional(model, batch, blank):
    pred = model(blank)
    group = model.group
    full = pred.new_empty((len(blank.x), pred.shape[1]))
    dist.all_gather_into_tensor(full, pred.contiguous(), group=group)
    av = batch.mod != 2
    av[batch.ends[-1] :] = False
    uc = blank.mod != 2
    uc[blank.ends[-1] :] = False
    aligned = pred.new_zeros(len(batch.x), pred.shape[1])
    aligned[av] = full[uc]
    return aligned.chunk(model.sp)[model.rank].contiguous()


def _signature(config, fingerprint):
    cfg = {
        **config,
        "checkpoint": None,
        "runtime": None,
        "train": {**config["train"], "max_steps": None},
    }
    for flag in ("freeze_router", "freeze_routed_experts"):
        if not cfg["train"].get(flag):
            # Older all-trainable snapshots predate these flags.
            cfg["train"].pop(flag, None)
    return hashlib.sha256((json.dumps(cfg, sort_keys=True) + fingerprint).encode()).hexdigest()


def _checkpoint(folder, model, optimizer, step, signature):
    """Save local weights and Adam state, then publish completion after all ranks sync."""
    rank = dist.get_rank()
    directory = folder / f"step-{step:08d}"
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / f"rank-{rank:05d}.pt"
    if path.exists() or (directory / "COMPLETE.json").exists():
        raise FileExistsError(path)
    state = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            state[name] = (local_tensor(param),)
            continue
        slot = optimizer.state[param]
        state[name] = (
            param.to_local(),
            local_tensor(slot["exp_avg"]),
            local_tensor(slot["exp_avg_sq"]),
            slot["step"],
        )
    tmp = path.with_suffix(".partial")
    torch.save({"state": state, "step": step, "signature": signature, "rank": rank}, tmp)
    tmp.replace(path)
    dist.barrier()
    if model.rank == 0:
        record = {"world": dist.get_world_size(), "step": step, "signature": signature}
        tmp = directory / f".complete-{rank}"
        tmp.write_text(json.dumps(record))
        # Every node-local filesystem needs a receipt. On shared storage
        # converge on the first atomic publication without replacing it.
        marker = directory / "COMPLETE.json"
        try:
            os.link(tmp, marker)
        except FileExistsError:
            if json.loads(marker.read_text()) != record:
                raise ValueError("conflicting checkpoint receipts") from None
        finally:
            tmp.unlink()
    dist.barrier()


@torch.no_grad()
def _restore(folder, model, optimizer, signature):
    folder = Path(folder)
    rank = dist.get_rank()
    record = json.loads((folder / "COMPLETE.json").read_text())
    if record["world"] != dist.get_world_size() or record["signature"] != signature:
        raise ValueError("incompatible training state")
    saved = torch.load(
        folder / f"rank-{rank:05d}.pt", map_location="cpu", weights_only=True, mmap=True
    )
    if saved["rank"] != rank or saved["signature"] != signature or saved["step"] != record["step"]:
        raise ValueError("incompatible checkpoint rank")
    if set(saved["state"]) != {name for name, _ in model.named_parameters()}:
        raise ValueError("checkpoint parameter names disagree")
    for name, p in model.named_parameters():
        entry = saved["state"][name]
        if len(entry) != (4 if p.requires_grad else 1):
            raise ValueError(f"checkpoint trainable mask mismatch for {name}")
        if not p.requires_grad:
            target = local_tensor(p)
            if entry[0].shape != target.shape or entry[0].dtype != p.dtype:
                raise ValueError("invalid frozen parameter shard")
            target.copy_(entry[0])
            continue
        master, m1, m2, t = entry
        if int(t) != record["step"] or any(v.shape != p.to_local().shape for v in (master, m1, m2)):
            raise ValueError("invalid Adam state")
        p.to_local().copy_(master)
        slot = optimizer.state[p]
        slot["step"] = t.to(p.device)
        for key, value in (("exp_avg", m1), ("exp_avg_sq", m2)):
            slot[key] = torch.empty_like(p)
            slot[key].to_local().copy_(value)
    dist.barrier()
    return record["step"]


def step_config(config, index):
    """Optional per-step memory probes. Preserve the signed configuration for resume."""
    train = config["train"]
    packing = train["sequence_packing"]
    budgets = packing.get("initial_token_budgets", [])
    if index >= len(budgets):
        return config
    effective = {**packing, "max_tokens_per_rank": budgets[index]}
    return {**config, "train": {**train, "sequence_packing": effective}}


def _history_norm(batch, group):
    end = batch.ends[batch.history - 1] if batch.history else 0
    grad = batch.x.grad[:end]
    value = grad.norm().double().square()
    dist.all_reduce(value, group=group)
    return value.sqrt().item()


def _record_windows(batch, mesh, grad):
    if mesh["sp"].get_local_rank():
        return None
    # Both the index in the source and the clean/noisy boundary are zero based.
    steps = int((batch.mod == 1).sum())
    frames = int((batch.mod[: batch.ends[-1]] == 0).sum())
    spatial = int(batch.coords[0, 5] * batch.coords[0, 6])
    video_frames = 4 * (frames // spatial) - (3 if batch.start == 0 else 0)
    info = torch.tensor(
        [batch.ends[-1], len(batch.ends), batch.history, batch.start, steps, video_frames, grad],
        device="cuda",
        dtype=torch.float64,
    )
    windows = torch.empty(mesh["dp"].size() * len(info), device="cuda", dtype=info.dtype)
    dist.all_gather_into_tensor(windows, info, group=mesh["dp"].get_group())
    return windows.view(-1, len(info))


@torch.no_grad()
def _validate(model, catalog, mesh, config, keys, step):
    """Score fixed held-out windows without advancing the training sampler or RNG."""
    replicas = mesh["dp"].size()
    rank = mesh["sp"].get_local_rank()
    group = mesh["sp"].get_group()
    model.eval()
    try:
        for window in range((len(keys) + replicas - 1) // replicas):
            # All DP replicas participate in the same FSDP collectives. The last
            # round can have repeated inputs, which are excluded from reporting.
            args = _sample(catalog, mesh, config, window, validation=keys)
            batch = prepare(*args)
            pred = model(batch)
            losses = local_losses(pred, None, batch, rank, config["train"]["inverse_cfg"])
            dist.all_reduce(losses, group=group)
            if not torch.isfinite(losses).all():
                raise FloatingPointError("non-finite validation loss")
            if rank == 0:
                info = torch.cat(
                    (
                        losses.double(),
                        losses.new_tensor(
                            [batch.start, len(batch.ends), batch.history, batch.ends[-1]],
                            dtype=torch.float64,
                        ),
                    )
                )
                values = info.new_empty(replicas * len(info))
                dist.all_gather_into_tensor(values, info, group=mesh["dp"].get_group())
                if dist.get_rank() == 0:
                    for i, (v, a, start, n, h, tokens) in enumerate(
                        values.view(replicas, -1).tolist()
                    ):
                        index = window * replicas + i
                        if index < len(keys):
                            result = dict(
                                step=step,
                                case=keys[index],
                                video=v,
                                audio=a,
                                start=int(start),
                                chunks=int(n),
                                history=int(h),
                                tokens=int(tokens),
                            )
                            print("validation", json.dumps(result), flush=True)
    finally:
        model.train()


def run_training(config):
    validate(config)
    train = config["train"]
    opt = train["optimizer"]
    sp = config["distributed"]["sequence_parallel_size"]
    if int(os.getenv("WORLD_SIZE", 1)) != config["distributed"]["world_size"]:
        raise ValueError("torchrun world size must match the resolved configuration")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=15))
    try:
        dp = dist.get_world_size() // sp
        mesh = init_device_mesh("cuda", (dp, sp), mesh_dim_names=("dp", "sp"))
        local = mesh["sp"].get_local_rank()
        catalog = (
            Catalog(
                config["data"]["index_root"],
                config["data"]["seed"],
                config["data"].get("holdout_manifest"),
            )
            if local == 0
            else None
        )
        fingerprint = [
            catalog.fingerprint if catalog else None,
            list(catalog.validation) if catalog else None,
        ]
        group = mesh["sp"].get_group()
        dist.broadcast_object_list(fingerprint, src=dist.get_global_rank(group, 0), group=group)
        signature = _signature(config, fingerprint[0])
        hashes = [None] * dist.get_world_size()
        dist.all_gather_object(hashes, signature)
        if len(set(hashes)) != 1:
            raise ValueError("configuration or dataset disagrees across ranks")
        cfg = train["inverse_cfg"]
        empty = _empty(config["data"]["empty_text_path"]) if cfg["enabled"] else None
        stream = train.get("stream_activations", False)
        model = Backbone(
            mesh,
            config["model"]["architecture_config"],
            config["model"]["checkpoint_path"],
            stream=stream,
            freeze_router=train.get("freeze_router", False),
            freeze_routed_experts=train.get("freeze_routed_experts", False),
        )
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not dist.get_rank():
            # All native trainable tensors except routed experts are replicated
            # across SP. DTensor numel includes the full DP-sharded dimension.
            count = sum(
                p.numel() * (sp if expert_key(name) else 1)
                for name, p in model.named_parameters()
                if p.requires_grad
            )
            print("trainable parameters", count, flush=True)
        optimizer = torch.optim.AdamW(
            trainable,
            lr=opt["learning_rate"],
            betas=tuple(opt["betas"]),
            eps=opt["epsilon"],
            weight_decay=opt["weight_decay"],
            fused=True,
        )
        ckpt = config["checkpoint"]
        start = _restore(ckpt["resume"], model, optimizer, signature) if ckpt["resume"] else 0
        if stream and start:
            move_moments(optimizer, to_cpu=True)
        if start >= train["max_steps"]:
            raise ValueError("no remaining updates")
        # Materialize the world communicator's reduction buffers before activation
        # and gradient memory reach their high-water marks on the first step.
        dist.all_reduce(torch.zeros(3, device="cuda", dtype=torch.float64))
        dist.all_reduce(torch.zeros(3, device="cuda"))
        dist.barrier()
        for index in range(start, train["max_steps"]):
            torch.cuda.reset_peak_memory_stats()
            timer = time.monotonic()
            step = index + 1
            optimizer.zero_grad(set_to_none=True)
            actual = step_config(config, index)
            args = _sample(catalog, mesh, actual, index)
            batch = prepare(*args, empty_length=len(empty) if empty is not None else 0)
            if (index == start or stream) and not local:
                print("window", batch.ends, "history", batch.history, flush=True)
            blank = (
                _unconditional(model, batch, prepare(*args, empty=empty))
                if empty is not None
                else None
            )
            del args
            if stream:
                batch.x.requires_grad_(True)
            if stream and not dist.get_rank():
                print("conditional", step, flush=True)
            pred = model(batch)
            forward_peak = torch.cuda.max_memory_allocated()
            losses = local_losses(pred, blank, batch, local, cfg)
            weight = train["audio_loss_weight"]
            loss = losses[0] + weight * losses[1]
            if (index == start or stream) and not dist.get_rank():
                print("backward", step, flush=True)
            loss.backward()
            backward_peak = torch.cuda.max_memory_allocated()
            history_grad = _history_norm(batch, group) if stream else 0.0
            if stream and index == start:
                # NCCL also allocates memory outside the PyTorch caching allocator.
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            norms = synchronize_gradients(model, opt["gradient_clip"])
            stats = torch.cat((loss.detach()[None], losses.detach())) / dp
            dist.all_reduce(stats)
            if not torch.isfinite(stats).all():
                raise FloatingPointError("non-finite training loss")
            lr = opt["learning_rate"] * min(1.0, step / max(1, opt["warmup_steps"]))
            optimizer.param_groups[0]["lr"] = lr
            if (index == start or stream) and not dist.get_rank():
                print("optimizer", step, norms, flush=True)
            if stream:
                move_moments(optimizer, to_cpu=False)
            optimizer.step()
            if stream:
                move_moments(optimizer, to_cpu=True)
            mem = torch.tensor(
                [
                    forward_peak,
                    backward_peak,
                    torch.cuda.max_memory_allocated(),
                    torch.cuda.max_memory_reserved(),
                ],
                device="cuda",
            )
            peaks = torch.empty(dist.get_world_size() * len(mem), device="cuda", dtype=mem.dtype)
            dist.all_gather_into_tensor(peaks, mem)
            windows = _record_windows(batch, mesh, history_grad)
            torch.cuda.synchronize()
            dist.barrier()
            if dist.get_rank() == 0:
                tokens, chunks, histories, starts, audio_steps, video_frames = (
                    windows[:, :6].long().T.tolist()
                )
                by_rank = (peaks.reshape(-1, 4).double() / 2**30).T.tolist()
                elapsed = time.monotonic() - timer
                print(
                    json.dumps(
                        dict(
                            step=step,
                            loss=stats[0].item(),
                            video=stats[1].item(),
                            audio=stats[2].item(),
                            grad=norms[0],
                            experts=norms[1],
                            router=norms[2],
                            lr=lr,
                            seconds=elapsed,
                            peak_gib=max(by_rank[2]),
                            tokens_per_second=sum(tokens) / elapsed,
                            per_rank_limit=actual["train"]["sequence_packing"][
                                "max_tokens_per_rank"
                            ],
                            replica_starts=starts,
                            replica_video_frames=video_frames,
                            history_grad=windows[:, 6].tolist() if stream else None,
                            rank_peak_gib={
                                key: [round(x, 3) for x in values]
                                for key, values in zip(
                                    ["forward", "backward", "step", "reserved"],
                                    by_rank,
                                    strict=True,
                                )
                            },
                            replica_tokens=tokens,
                            replica_chunks=chunks,
                            replica_histories=histories,
                            replica_seconds=[round(x / AUDIO_FPS, 3) for x in audio_steps],
                            history=batch.history,
                            window_start=batch.start,
                            chunks=len(batch.ends),
                            tokens=batch.ends[-1],
                        )
                    ),
                    flush=True,
                )
            del pred, blank, batch, loss, losses
            if step % ckpt["interval"] == 0 or step == train["max_steps"]:
                _checkpoint(
                    Path(config["runtime"]["output_dir"]), model, optimizer, step, signature
                )
                if fingerprint[1]:
                    _validate(model, catalog, mesh, config, fingerprint[1], step)
    except Exception:
        # Report the originating rank before teardown can block on peer work.
        traceback.print_exc()
        print(
            "failed rank",
            dist.get_rank(),
            "peak bytes",
            torch.cuda.max_memory_allocated(),
            flush=True,
        )
        raise
    finally:
        dist.destroy_process_group()
