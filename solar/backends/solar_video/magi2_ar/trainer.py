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

from .backbone import Backbone, synchronize_gradients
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


def _sample(catalog, mesh, config, step):
    sp = mesh["sp"]
    position = step * mesh["dp"].size() + mesh["dp"].get_local_rank()
    src = dist.get_global_rank(sp.get_group(), 0)
    header = [None]
    if sp.get_local_rank() == 0:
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
    return hashlib.sha256((json.dumps(cfg, sort_keys=True) + fingerprint).encode()).hexdigest()


def _checkpoint(folder, model, optimizer, step, signature):
    """Write only local FP32 shards. Publish completion after every rank has synced."""
    rank = dist.get_rank()
    directory = folder / f"step-{step:08d}"
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / f"rank-{rank:05d}.pt"
    if path.exists() or (directory / "COMPLETE.json").exists():
        raise FileExistsError(path)
    state = {}
    for name, param in model.named_parameters():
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
    for name, p in model.named_parameters():
        master, m1, m2, t = saved["state"][name]
        if int(t) != record["step"] or any(v.shape != p.to_local().shape for v in (master, m1, m2)):
            raise ValueError("invalid Adam state")
        p.to_local().copy_(master)
        slot = optimizer.state[p]
        slot["step"] = t.cuda()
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
            Catalog(config["data"]["index_root"], config["data"]["seed"]) if local == 0 else None
        )
        fingerprint = [catalog.fingerprint if catalog else None]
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
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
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
            if step % ckpt["interval"] == 0 or step == train["max_steps"]:
                _checkpoint(
                    Path(config["runtime"]["output_dir"]), model, optimizer, step, signature
                )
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
