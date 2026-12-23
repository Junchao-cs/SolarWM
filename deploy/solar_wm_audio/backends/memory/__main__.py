import argparse
import os
from pathlib import Path

from .configure import configure


def main():
    parser = argparse.ArgumentParser(description="SP8 H3 joint AV Memory inference")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--memory", type=Path, help="Stage1 AV Memory EMA directory")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--condition", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["native", "lite"], default="lite")
    parser.add_argument(
        "--fusion", choices=["live", "once"], help="Lite defaults to joint FP32 fusion"
    )
    parser.add_argument("--short-pair", action="store_true")
    parser.add_argument("--chunks", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--camera-step", type=float)
    parser.add_argument("--gpu-limit-gib", type=float)
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument(
        "--compare-memory",
        action="store_true",
        help="Compare recomputed and shared bank features with matched camera tracks",
    )
    parser.add_argument("--streamrender", type=Path)
    parser.add_argument("--native-vae", action="store_true")
    parser.add_argument("--stream-audio", action="store_true")
    parser.add_argument("--decode-only", type=Path, nargs="+")
    args = parser.parse_args()
    if args.fusion is None:
        args.fusion = "once" if args.mode == "lite" and not args.decode_only else "live"
    if args.fusion != "live" and (args.mode != "lite" or args.decode_only):
        parser.error("Fusion requires Lite inference")
    if args.short_pair:
        if args.compare_memory:
            parser.error("Use one comparison at a time")
        args.compare_memory = True
    if args.compare_memory and (
        args.mode != "lite"
        or args.decode_only
        or len(args.condition or []) != 1
        or not args.camera_step
        or args.chunks < 12
        or args.no_graph
    ):
        parser.error("Comparison needs Lite Graphs, one scene, a nonzero step and >=12 chunks")
    if args.streamrender and args.native_vae:
        parser.error("Select a single video decoder")
    if args.decode_only and not (args.streamrender or args.native_vae):
        parser.error("Select --streamrender WEIGHTS or --native-vae")
    if args.stream_audio and not (args.streamrender or args.native_vae):
        parser.error("Streaming audio requires video decode")
    if not args.decode_only and not (args.condition and args.checkpoint and args.memory):
        parser.error("Inference requires --condition and --checkpoint and --memory")
    if (args.streamrender or args.native_vae) and not args.decode_only and args.chunks < 2:
        parser.error("Audio export needs at least two chunks")
    if args.chunks <= 0 or any(
        int(os.environ.get(k, "0")) != 8 for k in ("WORLD_SIZE", "LOCAL_WORLD_SIZE")
    ):
        parser.error("Need positive --chunks and one local SP8 group")
    cfg = configure(args)
    from solar.backends.minimax_h3.speedup import apply_speedup_environment

    apply_speedup_environment(cfg)
    from .worker import run

    run(cfg, args)


if __name__ == "__main__":
    main()
