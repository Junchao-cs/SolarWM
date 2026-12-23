"""Local interactive SP8 service. One persistent distributed model per process group."""

import argparse
import json
import os
import time
import uuid
from pathlib import Path

import torch
import torch.distributed as dist

from ..shared.state import State
from .http import serve


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=("standard", "memory"), required=True)
    for name in ("base", "checkpoint", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--memory", type=Path)
    p.add_argument("--streamrender", type=Path)
    p.add_argument("--scene")
    p.add_argument("--smoke", action="store_true")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--features", type=Path)
    source.add_argument("--config", type=Path)
    p.add_argument("--port", type=int, default=8916)
    p.add_argument("--media-port", type=int, default=8917)
    p.add_argument("--gpu-limit-gib", type=float, default=92.0)
    p.add_argument(
        "--native-vae-ranks",
        type=int,
        choices=(7, 8),
        default=int(os.environ.get("LITE_NATIVE_VAE_RANKS", "8")),
    )
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(
        stream_audio=True, decode_only=False, no_graph=False, no_compile=False, fusion="once"
    )
    a = p.parse_args()
    if (a.backend == "memory") != bool(a.memory):
        p.error("Supply --memory only for Memory")
    if int(os.environ["LOCAL_WORLD_SIZE"]) != 8 or int(os.environ["WORLD_SIZE"]) != 8:
        p.error("Launch a single SP8 group")
    a.out = a.out.resolve()
    return a


def prepare(state, scene):
    """Only rank zero starts an isolated encoder. Broadcast the final path, not user input."""
    from ..shared.scene_inputs import PreparationCancelled, prepare_isolated

    try:
        row = state.scene_snapshot()[scene]
        result = prepare_isolated(
            state.options, row, lambda: state.snapshot()["stop_requested"], state.prepare_progress
        )
        from safetensors.torch import load_file

        data = load_file(result["path"], device="cpu")
        tags, embeds = data["text_token_tags"], data["prompt_embeds"]
        if (
            not 1000 <= len(tags) <= 1300
            or tags.ndim != 1
            or not set(tags.tolist()) <= {0, 1}
            or embeds.shape[-2:] != (len(tags), 5120)
            or embeds.ndim not in (2, 3)
            or (embeds.ndim == 3 and embeds.size(0) != 1)
            or data["anchor_latents"].shape not in ((24, 1, 48, 84), (1, 24, 1, 48, 84))
            or data["K"].shape[0] < 80
            or data["K"].shape[1:] != (3, 3)
            or "viewmats" in data
            or not all(torch.isfinite(t).all() for t in data.values())
        ):
            raise ValueError("Invalid interactive scene features")
        state.prepare_progress("initializing")
        return result["path"]
    except PreparationCancelled:
        state.prepare_progress("cancelled")
    except Exception as exc:
        print("scene error:", repr(exc), flush=True)
        state.prepare_progress("failed", error=str(exc).split("; log:")[0])
    state.update(phase="idle", stop_requested=False)
    return None


def load(args, device):
    if args.memory:
        from solar.backends.minimax_h3.stage2_conditions import H3ConditionedSGFCore as Core

        from ..backends.memory.configure import configure
        from ..backends.memory.runtime.acceleration import accelerate
        from ..backends.memory.runtime.engine import load as load_model

        cfg = configure(args)
    else:
        from solar.backends.minimax_h3.stage2_audio import H3JointSGFCore as Core

        from ..backends.standard.configure import configure
        from ..backends.standard.runtime.acceleration import accelerate
        from ..backends.standard.runtime.engine import load as load_model

        cfg = configure(args.base)
    from solar.backends.minimax_h3.speedup import (
        activate_speedup_modules,
        apply_speedup_environment,
    )

    from ..shared.runtime.decoder import Decoder

    apply_speedup_environment(cfg)
    activate_speedup_modules(cfg)
    decoder = Decoder(cfg, args, device)
    if args.memory:
        model, receipt = load_model(cfg, device, args.fusion)
    else:
        model, receipt = load_model(cfg, args.checkpoint, device)
    core = accelerate(
        Core(model, None, device, cfg["train"], camera_translation_transform="linear_d32"), args
    )
    if core.stats["merged"] != 300:
        raise RuntimeError("Expected all 300 main projections to be folded")
    if not dist.get_rank():
        print("model ready", args.backend, core.stats, flush=True)
        (args.out / "weights.json").write_text(json.dumps(receipt, default=str))
    return core, decoder


def play(args, device, control, scenes, state, core, decoder):
    from solar.inference.audio import _ffmpeg_executable, encode_wav, mux_audio_file

    from ..shared.media.pipeline import Pipeline
    from ..shared.runtime.live import Session

    owner = dist.get_rank() == 0
    ffmpeg = _ffmpeg_executable() if owner else None
    default = next(iter(scenes), None)
    scene = default
    session = pipe = None
    seq = 0
    stats = {}
    warm = False
    first = True
    active_shape = None
    warmed = set()
    prepared = None
    retained = []
    warm_n = 10
    if owner:
        state.update(
            ready=True,
            phase="warming",
            merged=core.stats["merged"],
            memory=bool(args.memory),
            source_fps=24,
        )
        state.request("/prepare", dict(scene_id=default))

    def command():
        nonlocal prepared
        if (args.out / "shutdown").exists():
            return dict(op="shutdown" if session is None else "stop")
        if warm:
            if state.snapshot()["stop_requested"]:
                return dict(op="cancel")
            if session.index == warm_n:
                return dict(op="warm_end")
            return dict(
                op="chunk", actions=[["w"]] * (4 if session.index == 0 else 5), move=1.0, turn=1.0
            )
        until = time.monotonic() + 1
        while True:
            item = state.next_command(session.index if session else 0)
            if item["op"] == "prepare":
                prepared = prepare(state, item["scene_id"])
                if prepared is None:
                    if args.smoke:
                        return dict(op="failed")
                    return dict(op="idle")
            if item["op"] in ("start", "prepare"):
                item["condition"] = prepared
            if item["op"] != "idle" or time.monotonic() >= until:
                return item
            time.sleep(0.01)

    while True:
        cmd = [command() if owner else None]
        dist.broadcast_object_list(cmd, src=0, group=control, device=torch.device("cpu"))
        req = cmd[0]
        op = req["op"]
        if op == "idle":
            continue
        if op == "failed":
            raise RuntimeError("Scene preparation failed")
        if op == "shutdown":
            return
        if op in ("start", "prepare"):
            warm = op == "prepare"
            scene = req["scene_id"]
            if warm:
                if owner:
                    state.update(phase="warming", warmup_verified=False)
                    state.prepare_progress("warming")
                from safetensors import safe_open

                with safe_open(req["condition"], framework="pt", device="cpu") as contents:
                    shape = contents.get_slice("text_token_tags").get_shape()[0]
                if not first and active_shape != shape:
                    core.bank.close()
                    torch.cuda.empty_cache()
                first = False
                active_shape = shape
            else:
                seq += 1
                if owner:
                    with state.lock:
                        state.produced.clear()
                        state.held.clear()
                        state.update(
                            active=True,
                            phase="generating",
                            start_pending=False,
                            stream_sequence=seq,
                            frames=0,
                            chunk=0,
                            paused=False,
                            dit_ms=None,
                            vae_ms=None,
                            stream_ready=False,
                            stream_frames=0,
                            video_ready=False,
                        )
            session = Session(core, req["condition"], bool(args.memory), args.seed)
            decoder.backend = "current" if warm and not warmed else req["backend"]
            retained.clear()
            stats = dict(core.stats)
            stem = args.out / f"{scene}-upgraded-streaming-session-{seq}"
            decoder.start(stem)
            if owner and not warm:
                pipe = Pipeline(
                    stem.with_name(stem.name + "-live.mp4"),
                    state=state,
                    ffmpeg=ffmpeg,
                    sequence=seq,
                    resolution=req["resolution"],
                )
            continue
        if op == "chunk":
            i = session.index
            began = time.monotonic()
            pose = session.pose(req)
            v, a = session.step()
            torch.cuda.synchronize()
            dit = (time.monotonic() - began) * 1000
            if pipe:
                decoder.receive = pipe.push
            else:
                decoder.receive = lambda *_: None
            if warm and args.streamrender and "streamrender" not in warmed:
                retained.append(v.detach().cpu())
            decoder.push(i, v, a)
            elapsed = (time.monotonic() - began) * 1000
            if owner:
                if warm:
                    state.prepare_progress("capturing" if i >= 6 else "warming", i + 1)
                else:
                    state.generated(i + 1, dit, decoder.decode_ms[-1])
                    state.update(audio_ms=decoder.stereo_ms[-1], pose=pose)
                rec = dict(
                    session=seq,
                    scene=scene,
                    warm=warm,
                    chunk=i + 1,
                    pose=pose,
                    actions=req["actions"],
                    dit=dit,
                    vae=decoder.decode_ms[-1],
                    audio=decoder.stereo_ms[-1],
                    serial=elapsed,
                    stats=dict(core.stats),
                )
                if args.memory:
                    rec["retrieval"] = session.inputs.memory.records[-1]
                with (args.out / "live.jsonl").open("a") as log:
                    print(json.dumps(rec), file=log)
                print(
                    "warm" if warm else "live",
                    scene,
                    seq,
                    i + 1,
                    round(dit, 2),
                    round(elapsed, 2),
                    flush=True,
                )
            continue
        if op not in ("stop", "warm_end", "cancel"):
            raise ValueError(op)
        n = session.index
        delta = {k: core.stats[k] - v for k, v in stats.items()}
        if (delta["denoise"], delta["refresh"]) != (4 * n, n):
            raise RuntimeError("Incorrect SGF step count")
        if args.memory and delta["bank_passes"] != max(0, n - 6):
            raise RuntimeError("Incorrect Memory retrieval work")
        decoder.video.finish()
        if op == "warm_end":
            warmed.add(decoder.backend)
            if retained:
                if owner:
                    state.prepare_progress("decoder", n)
                decoder.video.start("streamrender")
                for index, latent in enumerate(retained):
                    decoder.video.push(index, latent.to(device), lambda *_: None)
                decoder.video.finish()
                warmed.add("streamrender")
            print(
                "warmed",
                dist.get_rank(),
                sorted(warmed),
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
                flush=True,
            )
        retained.clear()
        if owner:
            if warm:
                success = op == "warm_end" and n == warm_n
                state.prepare_progress("ready" if success else "cancelled", n, ready=success)
                state.update(
                    phase="ready" if success else "idle",
                    vae_options_ready=success,
                    stop_requested=False,
                    graph_stats=dict(core.stats),
                )
            else:
                state.update(phase="finishing", stop_requested=True)
                if n:
                    wav = decoder.stereo.finish()
                    pipe.finish()
                    if pipe.frames != 17 * n or wav.shape != (2, n * 85 // 3 * 800):
                        raise RuntimeError("Incomplete video or audio")
                    audio = stem.with_suffix(".wav")
                    audio.write_bytes(encode_wav(waveform=wav, sample_rate=32000))
                    mux_audio_file(video_path=stem.with_suffix(".mp4"), wav_path=audio)
                else:
                    pipe.abort()
                pipe = None
                state.update(
                    active=False,
                    phase="ready",
                    paused=False,
                    stop_requested=False,
                    video_ready=bool(n),
                    last_calls=delta,
                )
            print("done", seq, n, delta, flush=True)
        decoder.receive = lambda *_: None
        decoder.stereo = None
        session = None
        warm = False
        dist.barrier(group=control)
        if args.smoke and op == "warm_end":
            return


def main():
    args = parse()
    from solar.backends.minimax_h3.speedup import apply_speedup_environment

    if args.memory:
        from ..backends.memory.configure import configure

        apply_speedup_environment(configure(args))
    else:
        from ..backends.standard.configure import configure

        apply_speedup_environment(configure(args.base))
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    limit = int(args.gpu_limit_gib * 2**30)
    free, total = torch.cuda.mem_get_info()
    if args.native_vae_ranks not in (7, 8):
        raise ValueError("Native VAE requires seven or eight ranks")
    if rank >= args.native_vae_ranks:
        limit = min(limit, free - 3 * 2**30)
        if limit <= 0:
            raise RuntimeError(f"Insufficient memory rank {rank}")
    if free < limit + 3 * 2**30:
        raise RuntimeError(f"Insufficient memory rank {rank}: {free / 2**30:.1f} GiB")
    torch.cuda.set_per_process_memory_fraction(limit / total)
    dist.init_process_group("nccl")
    servers = []
    core = decoder = None
    try:
        from solar.backends.minimax_h3.distributed import init_sequence_parallel

        init_sequence_parallel(8)
        control = dist.new_group(backend="gloo")
        scenes = {}
        state = None
        if not rank:
            args.out.mkdir(parents=True, exist_ok=False)
            from ..shared.configuration import load_scenes

            if args.config:
                config = json.loads(args.config.read_text())
            else:
                from ..shared.scene_inputs import write_json
                from .deployment import prepared_examples

                config = dict(
                    scenes=str(args.out / "scenes.json"),
                    state_directory=str(args.out / "runtime"),
                    base=str(args.base.resolve()),
                )
                write_json(config["scenes"], list(prepared_examples(args.features).values()))
            scenes = load_scenes(config["scenes"])
            if args.scene:
                scenes = {args.scene: scenes[args.scene], **scenes}
            opts = dict(
                config,
                vae_backend="streamrender" if args.streamrender else "current",
                vae_ranks=args.native_vae_ranks,
                streamrender_weights=str(args.streamrender) if args.streamrender else None,
                acceleration=args.backend.title(),
                host="127.0.0.1",
                port=args.port,
                media_port=args.media_port,
                media_origin=f"http://127.0.0.1:{args.media_port}",
            )
            state = State(scenes, uuid.uuid4().hex, opts, warmup_total=10, fixed_vae_backend=False)
            if not args.smoke:
                servers = serve(state, args.out)
            print("loading", args.backend, list(scenes), args.port, args.media_port, flush=True)
        dist.barrier(device_ids=[rank])
        core, decoder = load(args, dev)
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream(device=dev)):
            dist.barrier()
            torch.cuda.synchronize()
            play(args, dev, control, scenes, state, core, decoder)
    except BaseException:
        # A peer may still be in a collective while the groups shut down.
        import traceback

        traceback.print_exc()
        raise
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
        if core is not None:
            core.bank.close()
        if decoder is not None:
            decoder.video.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
