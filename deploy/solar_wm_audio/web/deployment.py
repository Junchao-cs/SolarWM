"""Configure/check/prepare the same gallery and runtime for Standard and Memory."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from ..shared.configuration import load_scenes
from ..shared.scene_inputs import encode_cached, write_json

ROOT = Path(__file__).resolve().parents[3]


def setup(args):
    weights = args.weights.resolve(strict=True)
    data = args.output.resolve()
    base = weights / "SolarWM-h3-33B-base"
    sr = args.streamrender or next(
        (
            p
            for p in (
                weights / "causal_vit24_step6000.safetensors",
                weights / "causal_decoder/causal_vit24_step6000.safetensors",
            )
            if p.is_file()
        ),
        None,
    )
    cfg = dict(
        backend=args.backend,
        base=str(base),
        checkpoint=str(
            (args.checkpoint or weights / "SolarWM-Lite-h3-33B-sgf-stage2-158f").resolve()
        ),
        streamrender=str(sr.resolve()) if sr else None,
        scenes=str(data / "scenes.json"),
        state_directory=str(data / "runtime"),
        cache_directory=str((args.cache or data / "cache").resolve()),
        port=args.port,
        media_port=args.media_port,
    )
    if args.backend == "memory":
        cfg["memory"] = str(
            (args.memory_lora or weights / "SolarWM-Lite-h3-33B-memory-stage1-158f").resolve()
        )
    validate_files(cfg)
    if args.features:
        rows = prepared_examples(args.features)
    else:
        from ..shared.examples import bundled_cases

        rows = bundled_cases(args.examples or ROOT / "examples/solar_wm")
    data.mkdir(parents=True, exist_ok=True)
    if Path(cfg["scenes"]).exists() or (data / "deployment.json").exists():
        raise FileExistsError("choose a fresh data directory, or use the existing deployment.json")
    write_json(cfg["scenes"], list(rows.values()))
    write_json(data / "deployment.json", cfg)
    print(data / "deployment.json")


def prepared_examples(root):
    from safetensors import safe_open

    rows = {}
    for folder in sorted(root.resolve().iterdir()):
        path = folder / "condition.safetensors"
        if not path.is_file() or not (folder / "first.png").is_file():
            continue
        item = json.loads((folder / "scene.json").read_text())
        key = item["scene_id"]
        if key in rows:
            raise ValueError(f"duplicate scene: {key}")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            tensor_names = f.keys()
            if (
                "viewmats" in tensor_names
                or not 1000 <= f.get_slice("text_token_tags").get_shape()[0] <= 1300
            ):
                continue
        rows[key] = dict(
            scene_id=key,
            title=item.get("title", key),
            prompt=item["prompt"],
            path=str(path),
            first=str(folder / "first.png"),
        )
    if not rows:
        raise ValueError("no interactive scenes")
    return dict(sorted(rows.items(), key=lambda r: r[0] != "snow"))


def validate_files(cfg):
    if not (
        0 < cfg["port"] < 65536
        and 0 < cfg["media_port"] < 65536
        and cfg["port"] != cfg["media_port"]
    ):
        raise ValueError("use distinct control and media ports")
    for name in ("transformer", "text_encoder", "tokenizer", "processor", "vae", "audio_vae"):
        if not (Path(cfg["base"]) / name).is_dir():
            raise FileNotFoundError(name)
    for root in ["checkpoint", "memory"] if cfg["backend"] == "memory" else ["checkpoint"]:
        for name in ("COMPLETE.json", "checkpoint-manifest.json", "ema.pt"):
            f = Path(cfg[root]) / name
            if not f.is_file():
                raise FileNotFoundError(f)
    if cfg.get("streamrender") and not Path(cfg["streamrender"]).is_file():
        raise FileNotFoundError(cfg["streamrender"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=("standard", "memory"), required=True)
    sub = p.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("configure")
    for name in ("weights", "output", "checkpoint", "memory-lora", "streamrender", "cache"):
        c.add_argument("--" + name, type=Path, required=name in {"weights", "output"})
    selection = c.add_mutually_exclusive_group()
    selection.add_argument("--examples", type=Path)
    selection.add_argument("--features", type=Path)
    c.add_argument("--port", type=int, default=8916)
    c.add_argument("--media-port", type=int, default=8917)
    for op in ("check", "serve", "smoke", "prepare"):
        cmd = sub.add_parser(op)
        cmd.add_argument("--config", required=True, type=Path)
        cmd.add_argument("--scene")
        cmd.add_argument("--out", type=Path)
        cmd.add_argument("--gpu-limit-gib", type=float, default=92.0)
    a = p.parse_args()
    if a.mode == "configure":
        return setup(a)
    cfg = json.loads(a.config.read_text())
    if cfg["backend"] != a.backend:
        p.error("choose the backend used during configure")
    validate_files(cfg)
    scenes = load_scenes(cfg["scenes"])
    selected = a.scene or next(iter(scenes))
    if selected not in scenes:
        p.error("unknown scene")
    if a.mode == "check":
        print(
            json.dumps(
                dict(backend=a.backend, scenes=list(scenes), streamrender=bool(cfg["streamrender"]))
            )
        )
        return
    if a.mode == "prepare":
        print(json.dumps(encode_cached(cfg, scenes[selected], "auto")))
        return
    output = a.out or Path(cfg["state_directory"]) / ("run-" + str(time.time_ns()))
    os.environ.setdefault("LITE_CACHE", cfg["cache_directory"])
    os.environ["PYTHON"] = sys.executable
    cmd = [
        "bash",
        str(Path(__file__).resolve().parents[1] / "launch_live.sh"),
        "--backend",
        a.backend,
        "--scene",
        selected,
        "--config",
        str(a.config.resolve()),
        "--out",
        str(output.resolve()),
        "--gpu-limit-gib",
        str(a.gpu_limit_gib),
    ]
    for k in ("base", "checkpoint", "memory", "streamrender", "port", "media_port"):
        if cfg.get(k):
            cmd.extend(["--" + k.replace("_", "-"), str(cfg[k])])
    if a.mode == "smoke":
        cmd.append("--smoke")
    os.execvp("bash", cmd)


if __name__ == "__main__":
    main()
