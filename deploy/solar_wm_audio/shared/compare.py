"""Read-only short A/B and per-component throughput reports."""

import argparse
import json
import statistics
from pathlib import Path

import torch
from safetensors.torch import load_file


def report(path, first):
    data = json.loads(path.with_suffix(".json").read_text())
    rows = data["rows"][first:]
    if not rows:
        raise ValueError("Not enough steady chunks")
    decode = data.get("video_ms", [0] * len(data["rows"]))[first:]
    metrics = dict(
        zip(data["columns"], (statistics.mean(v) for v in zip(*rows, strict=False)), strict=True)
    )
    metrics["dit_fps"] = 17000 / metrics["wall_ms"]
    if "video_ms" in data:
        metrics.update(video_ms=statistics.mean(decode))
        if "serial_ms" in data:
            metrics["supply_fps"] = 17000 / statistics.mean(data["serial_ms"][first:])
        else:
            metrics["serial_estimate_fps"] = 17000 / (metrics["wall_ms"] + statistics.mean(decode))
    return data, metrics


def compare(a, b):
    if a.shape != b.shape or not all(torch.isfinite(t).all() for t in (a, b)):
        raise RuntimeError("Invalid comparison")
    x, y = a.double().flatten(), b.double().flatten()
    return dict(
        max_abs=(x - y).abs().max().item(),
        rmse=(x - y).square().mean().sqrt().item(),
        relative_l2=((x - y).norm() / x.norm()).item(),
        cosine=torch.nn.functional.cosine_similarity(x, y, 0).item(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--first", default=9, type=int, help="zero-based first steady chunk")
    args = parser.parse_args()
    torch.set_num_threads(2)
    ref = None
    for path in args.results:
        meta, perf = report(path, args.first)
        config = [meta[k] for k in ("weights", "seed", "tokens")]
        values = load_file(str(path.with_suffix(".safetensors")))
        if ref is None:
            ref, identity, base = values, config, meta
        elif config != identity:
            raise ValueError("Weights, seed or token count differs")
        else:
            for key in ("condition", "camera_step"):
                if key not in base or key not in meta:
                    print(f"Legacy trace: check {key} manually")
                elif base[key] != meta[key]:
                    raise ValueError(f"Different {key}")
        print(path, json.dumps(perf))
        if values is not ref:
            for name, latent in values.items():
                print(name, json.dumps(compare(ref[name], latent)))
