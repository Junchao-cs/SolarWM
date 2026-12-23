"""Encode a first image and prompt with the Standard H3 codec."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from ..backends.standard.configure import configure
from .configuration import file_sha256


def encode_scene(model_config, image_path, prompt_text, scene_id, output, device="cuda:0"):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", scene_id):
        raise ValueError("invalid scene-id")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("use a fresh scene directory")
    image_path = Path(image_path).resolve(strict=True)
    prompt_text = prompt_text.strip()
    if not prompt_text:
        raise ValueError("nonempty prompt required")
    config = configure(model_config)
    import numpy as np
    import torch
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    from PIL import Image, ImageOps
    from safetensors.torch import save_file

    from solar.backends.minimax_h3.official_codec import encode_joint_prompt_condition
    from solar.backends.minimax_h3.optional import load_conditioners

    started = time.perf_counter()
    if device == "auto":
        best = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0])
        device = f"cuda:{best}"
    device = torch.device(device)
    torch.cuda.set_device(device)
    # Keep inference resident. For a tight GPU, move only the language layers
    # being evaluated, retaining the same encoder weights, dtype and codec.
    low_memory = torch.cuda.mem_get_info(device)[0] < 80 * 1024**3
    components = load_conditioners(
        config["model"], device="cpu" if low_memory else device, audio_vae=False, schedulers=False
    )
    if low_memory:
        from accelerate import cpu_offload

        encoder = components.text_encoder.model
        encoder.visual.to(device)
        cpu_offload(encoder.language_model, execution_device=device)
        components.video_vae.encoder.to(device)
        components.video_vae.quant_conv.to(device)
    components.video_vae.set_attention_backend("native")
    with Image.open(image_path) as original:
        image = (
            ImageOps.exif_transpose(original)
            .convert("RGB")
            .resize((1344, 768), Image.Resampling.LANCZOS)
        )
    with torch.random.fork_rng(devices=[device.index]), torch.inference_mode():
        prompt, tags = encode_joint_prompt_condition(
            image,
            prompt_text,
            processor=components.processor,
            tokenizer=components.tokenizer,
            text_encoder=components.text_encoder,
            device=device,
        )
        if not 1000 <= prompt.shape[-2] <= 1300:
            raise ValueError(
                "actual prompt length outside current dynamic compiler domain; no padding applied"
            )
        pixels = (
            torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)[None, :, None].to(device)
        )
        anchor = encode_vae_condition(
            components.video_vae,
            pixels,
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225),
            encode_seed=42,
        )
    values = dict(
        prompt_embeds=prompt.cpu().contiguous(),
        text_token_tags=tags.cpu().contiguous(),
        anchor_latents=anchor.cpu().contiguous(),
        K=torch.tensor([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
        .expand(290, -1, -1)
        .contiguous(),
    )
    if not all(bool(torch.isfinite(t).all()) for t in values.values()):
        raise FloatingPointError("nonfinite native conditions")
    output.mkdir(parents=True, exist_ok=False)
    image.save(output / "first.png")
    save_file(values, str(output / "condition.safetensors"))

    row = dict(
        scene_id=scene_id,
        title=scene_id,
        prompt=prompt_text,
        first=str(output / "first.png"),
        path=str(output / "condition.safetensors"),
        sha256=file_sha256(output / "condition.safetensors"),
    )
    with (output / "scene.json").open("x") as f:
        json.dump(row, f, indent=2, ensure_ascii=False)
    receipt = dict(
        image_sha256=file_sha256(image_path),
        prompt_sha256=hashlib.sha256(prompt_text.encode()).hexdigest(),
        condition_sha256=row["sha256"],
        prompt_padding=False,
        shapes={k: list(v.shape) for k, v in values.items()},
        elapsed_s=time.perf_counter() - started,
    )
    with (output / "encoding.json").open("x") as f:
        json.dump(receipt, f, indent=2)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--job", type=Path)
    p.add_argument("--scene-id", default="scene")
    p.add_argument("--base", type=Path)
    p.add_argument("--image", type=Path)
    p.add_argument("--prompt-file", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.job:
        from .scene_inputs import encode_job

        encode_job(args.job)
    elif all((args.base, args.image, args.prompt_file, args.out)):
        encode_scene(
            args.base, args.image, args.prompt_file.read_text(), args.scene_id, args.out, "auto"
        )
    else:
        p.error("provide --base --image --prompt-file --out")
