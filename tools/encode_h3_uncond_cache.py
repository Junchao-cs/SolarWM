#!/usr/bin/env python3
"""Encode and save a musubi-tuner-style empty-text unconditional probe for MiniMax-H3.

Example:
    python3 tools/encode_h3_uncond_cache.py \
      --checkpoint-path /path/to/models/MiniMax-H3 \
      --output /path/to/uncond/h3-uncond-empty.safetensors
"""

from __future__ import annotations

import argparse
from pathlib import Path

from solar.backends.minimax_h3.official_codec import (
    H3_TEXT_ENCODER_LAYER,
    H3_UNCOND_DEFAULT_TEXT,
    H3_UNCOND_SCHEMA,
    encode_uncond_prompt_condition,
    load_uncond_prompt_cache,
)
from solar.backends.minimax_h3.optional import load_conditioners


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-path",
        required=True,
        help="Path to the MiniMax-H3 model directory containing Qwen3-VL text encoder.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Destination .safetensors file for the unconditional probe cache.",
    )
    parser.add_argument(
        "--text",
        default=H3_UNCOND_DEFAULT_TEXT,
        help=(
            'Unconditional probe text (default: " ", matching musubi-tuner --uncond_text; '
            'empty "" falls back to " " if tokenizer yields 0 tokens).'
        ),
    )
    parser.add_argument("--device", default="cuda", help="Torch device (default: cuda).")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    import torch
    from safetensors.torch import save_file

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cond = load_conditioners(
        {
            "checkpoint_path": str(args.checkpoint_path),
            "local_files_only": bool(args.local_files_only),
        },
        device=device,
        video_vae=False,
        audio_vae=False,
        schedulers=False,
    )
    with torch.inference_mode():
        embeds, tags = encode_uncond_prompt_condition(
            text=args.text,
            processor=cond.processor,
            tokenizer=cond.tokenizer,
            text_encoder=cond.text_encoder,
            device=device,
        )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema": H3_UNCOND_SCHEMA,
        "uncond_text": str(args.text),
        "qwen_hidden_state": str(H3_TEXT_ENCODER_LAYER),
        "checkpoint_path": str(args.checkpoint_path),
    }
    save_file({"prompt_embeds": embeds, "text_token_tags": tags}, str(out), metadata=metadata)
    _, _, profile = load_uncond_prompt_cache(str(out))
    print(f"Wrote {out}: {profile}")


if __name__ == "__main__":
    main()
