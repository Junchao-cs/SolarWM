import faulthandler
import json
import os
import time

import torch
import torch.distributed as dist
from safetensors.torch import save_file

from .runtime.engine import inputs, load


def run(cfg, args):
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    if args.gpu_limit_gib:
        free, total = torch.cuda.mem_get_info()
        limit = int(args.gpu_limit_gib * 2**30)
        if limit <= 0 or free < limit + 2**30 * 3:
            raise RuntimeError(f"Insufficient free memory on rank {local}: {free / 2**30:.1f} GiB")
        torch.cuda.set_per_process_memory_fraction(limit / total)
    dist.init_process_group("nccl")
    core = decoder = None
    try:
        from solar.backends.minimax_h3.distributed import init_sequence_parallel
        from solar.backends.minimax_h3.speedup import activate_speedup_modules
        from solar.backends.minimax_h3.stage2_conditions import H3ConditionedSGFCore

        init_sequence_parallel(8)
        activate_speedup_modules(cfg)
        if local == 0:
            args.out.mkdir(parents=True, exist_ok=False)
            print("Loading SP8", args.mode, flush=True)
        dist.barrier(device_ids=[local])
        if args.streamrender or args.native_vae:
            from ...shared.runtime.decoder import Decoder

            decoder = Decoder(cfg, args, device)
        if args.decode_only:
            from safetensors.torch import load_file

            for i, path in enumerate(args.decode_only):
                pair = load_file(str(path), device=str(device))
                decoder.start(args.out / str(i))
                for j, latent in enumerate(pair["video"].split(5, 2)):
                    decoder.push(j, latent, pair["audio"][:, :, j * 85 // 3 : (j + 1) * 85 // 3])
                meta = decoder.finish(pair["audio"])
                if local == 0:
                    meta["video_ms"] = decoder.decode_ms
                    (args.out / f"{i}.json").write_text(json.dumps(meta))
                    print(meta, flush=True)
            return
        model, receipt = load(cfg, device, args.fusion)
        if local == 0:
            print("Loaded", receipt, torch.cuda.memory_allocated() / 2**30, flush=True)
        core = H3ConditionedSGFCore(
            model, None, device, cfg["train"], camera_translation_transform="linear_d32"
        )
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream(device=device)):
            dist.barrier()
            torch.cuda.synchronize()
            if args.mode == "lite":
                from .runtime.acceleration import accelerate

                core = accelerate(core, args)
            faulthandler.dump_traceback_later(180, repeat=True)
            if args.compare_memory:
                from copy import copy

                from safetensors import safe_open

                path = args.condition[0]
                with safe_open(str(path), framework="pt", device="cpu") as f:
                    tensor_names = f.keys()
                    if "viewmats" in tensor_names:
                        raise ValueError("Use a scene without baked poses for the +/- comparison")
                # The first two StreamRender sessions can use a different
                # decode path. Prime both before timing either cache policy.
                warm = [(True, 1)] * (2 if args.streamrender else 1)
                compare = [(False, 1), (True, 1), (True, -1), (False, -1)]
                if args.short_pair:
                    compare = [(True, 1), (True, -1)]
                for index, (reuse, direction) in enumerate(warm + compare, 1 - len(warm)):
                    request = copy(args)
                    if index <= 0:
                        request.chunks = 10
                    request.camera_step *= direction
                    core.share_memory = reuse
                    measure(index, path, request, device, core, receipt, decoder)
            else:
                for index, path in enumerate(args.condition):
                    measure(index, path, args, device, core, receipt, decoder)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        if getattr(core, "bank", None) is not None:
            core.bank.close()
        if decoder:
            decoder.video.close()
        dist.destroy_process_group()


def measure(index, path, args, device, core, receipt, decoder):
    rank = dist.get_rank()
    rng = torch.Generator(device=device).manual_seed(args.seed)
    condition = inputs(path, args.chunks, rng, device, args.camera_step)
    marks, durations, serial = [], [], []
    original = core.student_forward
    if decoder:
        decoder.start(args.out / str(index))
    pending = []
    before = dict(getattr(core, "stats", {}))

    def timed(*a, **kw):
        if kw.get("commit_cache"):
            if decoder:
                pending.append(a[1])
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            marks.append(event)
        return original(*a, **kw)

    def progress(chunk):
        nonlocal last
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        marks.append(event)
        torch.cuda.synchronize()
        now = time.perf_counter()
        durations.append((now - last) * 1000)
        if decoder:
            decoder.push(chunk - 1, *pending.pop())
        serial.append(1000 * (time.perf_counter() - last))
        if rank == 0:
            print(f"case={index} chunk={chunk} ms={durations[-1]:.2f}", flush=True)
        last = time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        marks.append(event)

    core.student_forward = timed
    dist.barrier()
    torch.cuda.synchronize()
    last = time.perf_counter()
    first = torch.cuda.Event(enable_timing=True)
    first.record()
    marks.append(first)
    try:
        result = core.rollout(
            condition,
            generator=rng,
            exit_index=3,
            progress=progress,
            total_chunks=args.chunks,
            inference_full_length=True,
        )
    finally:
        core.student_forward = original
    if len(marks) != args.chunks * 3 + 1:
        raise RuntimeError("Missing refresh")
    rows = [
        [marks[i].elapsed_time(marks[i + 1]), marks[i + 1].elapsed_time(marks[i + 2]), ms]
        for i, ms in zip(range(0, 3 * args.chunks, 3), durations, strict=True)
    ]
    times = torch.tensor(rows, device=device)
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    serial_max = torch.tensor(serial, device=device)
    dist.all_reduce(serial_max, op=dist.ReduceOp.MAX)
    records = condition.memory.records
    if len(records) != args.chunks:
        raise RuntimeError("One Memory commit required per clean chunk")
    ids = [r["memory_latent_indices"] for r in records]
    for j, selected in enumerate(ids):
        limit = (j - 5) * 5
        if (
            len(selected) != min(5, max(0, limit - 3))
            or len(set(selected)) != len(selected)
            or any(not 3 <= i < limit for i in selected)
        ):
            raise RuntimeError(f"Invalid Memory retrieval at {j}: {selected}")
    peers = [None] * dist.get_world_size()
    dist.all_gather_object(peers, ids)
    if any(v != ids for v in peers):
        raise RuntimeError("SP ranks have different Memory selections")
    diagnostics = dict(retrieval=records)
    if args.mode == "lite":
        delta = {k: v - before[k] for k, v in core.stats.items()}
        if (
            delta["denoise"] != args.chunks * 4
            or delta["refresh"] != args.chunks
            or delta["prefixes"] != 1
            or delta["bank_passes"] != max(0, args.chunks - 6) * (1 if core.share_memory else 5)
        ):
            raise RuntimeError(f"Unexpected work: {delta}")
        if args.compare_memory and index > 0 and (delta["captures"] or delta["inductor_graphs"]):
            raise RuntimeError(f"Unexpected recompilation: {delta}")
        diagnostics.update(
            shared_memory=core.share_memory,
            calls=delta,
            sink_installs=core.window.sink_installs,
            restored=core.window.restored,
        )
    video, audio = result.clean
    if decoder:
        media = decoder.finish(audio)
    if not all(torch.isfinite(x).all() for x in result.clean):
        raise FloatingPointError("Invalid joint output")
    if rank == 0:
        data = dict(
            mode=args.mode,
            fusion=args.fusion,
            tokens=len(condition.tags),
            weights=receipt,
            seed=args.seed,
            camera_step=args.camera_step,
            condition=str(path),
            serial_ms=serial_max.tolist(),
            columns=["denoise_ms", "refresh_ms", "wall_ms"],
            rows=times.tolist(),
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            stats=getattr(core, "stats", {}),
            **diagnostics,
        )
        if decoder:
            data.update(video_ms=decoder.decode_ms, **media)
        (args.out / f"{index}.json").write_text(json.dumps(data, indent=2))
        save_file(
            dict(video=video.cpu().contiguous(), audio=audio.cpu().contiguous()),
            str(args.out / f"{index}.safetensors"),
        )
        print("saved", index, data["peak_gib"], data.get("calls"), flush=True)
    dist.barrier()
