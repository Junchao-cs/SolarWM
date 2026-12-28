"""Base transformer, silence and prompt cache loaders."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from solar.errors import BackendContractError, DataContractError

from .transformer import wrap_diffusers_minimax_h3_class


def _patch_diffusers_parameter_dtype() -> None:
    """Fix Python 3.10 ``get_parameter_dtype`` UnboundLocalError under FSDP leaf tensors."""

    try:
        import diffusers.models.transformers.transformer_minimax_h3 as module
    except ImportError:
        return

    current = getattr(module, "get_parameter_dtype", None)
    if current is None or getattr(current, "_solar_video_compat", False):
        return

    import torch

    def _compatible(owner: Any) -> Any:
        try:
            return current(owner)
        except UnboundLocalError:
            for val in owner.__dict__.values():
                if torch.is_tensor(val) and val.is_floating_point():
                    return val.dtype
            return torch.bfloat16

    _compatible._solar_video_compat = True  # type: ignore[attr-defined]
    module.get_parameter_dtype = _compatible


def load_base_transformer(model_cfg: Mapping[str, Any], *, device: Any = "cpu") -> Any:
    """Strict-load MiniMax-H3 33B transformer from ``model.checkpoint_path``."""

    import torch

    _patch_diffusers_parameter_dtype()
    try:
        cls = wrap_diffusers_minimax_h3_class()
    except ImportError as exc:
        raise BackendContractError(
            "Loading MiniMax-H3 base weights requires a diffusers build providing "
            "MiniMaxH3Transformer3DModel."
        ) from exc

    root = Path(str(model_cfg["checkpoint_path"]))
    subfolder = str(model_cfg.get("transformer_subfolder", "transformer"))
    dtype_str = str(model_cfg.get("torch_dtype", "bfloat16"))
    dtype = getattr(torch, dtype_str)

    model = cls.strict_from_pretrained(
        str(root),
        subfolder=subfolder,
        torch_dtype=dtype,
        device_map=model_cfg.get("transformer_device_map"),
    )
    model.requires_grad_(False)
    model.eval()

    attn_backend = str(model_cfg.get("attention_backend", "flash")).lower()
    if hasattr(model, "set_attention_backend") and attn_backend in {"flash", "native"}:
        import contextlib

        with contextlib.suppress(Exception):
            model.set_attention_backend(attn_backend)
    return model.to(device)


def load_silence_latents(
    path: str | Path | None,
    *,
    expected_steps: int = 263,
) -> Any:
    """Load preencoded ``[2, 32, 263]`` stereo silence latents (or zero fallback if unset)."""

    import torch

    if path is None:
        return torch.zeros((2, 32, expected_steps), dtype=torch.bfloat16)
    resolved = Path(path)
    if not resolved.is_file():
        raise DataContractError(f"silence latents file does not exist: {resolved}")
    from safetensors.torch import load_file

    tensors = load_file(str(resolved), device="cpu")
    key = "silence_158f" if "silence_158f" in tensors else next(iter(tensors))
    latent = tensors[key]
    if tuple(latent.shape) != (2, 32, expected_steps):
        raise DataContractError(
            f"silence latents shape {tuple(latent.shape)} != (2, 32, {expected_steps})"
        )
    if not bool(torch.isfinite(latent).all().item()):
        raise DataContractError("silence latents contain non-finite values")
    return latent.to(torch.bfloat16).contiguous()


def load_uncond_prompt_cache(path: str | Path) -> tuple[Any, Any]:
    """Load preencoded empty-text unconditional Qwen3-VL prompt ``[L, D]`` and tags ``[L]``."""

    import torch
    from safetensors.torch import load_file

    resolved = Path(path)
    if not resolved.is_file():
        raise DataContractError(f"unconditional prompt cache does not exist: {resolved}")
    tensors = load_file(str(resolved), device="cpu")
    if "prompt_embeds" not in tensors:
        raise DataContractError("unconditional prompt cache missing 'prompt_embeds'")
    embeds = tensors["prompt_embeds"]
    if embeds.ndim == 3 and embeds.shape[0] == 1:
        embeds = embeds[0]
    if embeds.ndim != 2 or embeds.shape[0] < 1:
        raise DataContractError(f"invalid unconditional prompt_embeds shape {tuple(embeds.shape)}")
    if not bool(torch.isfinite(embeds).all().item()):
        raise DataContractError("unconditional prompt_embeds contain non-finite values")
    tags = tensors.get("text_token_tags")
    if tags is None:
        tags = torch.ones((embeds.shape[0],), dtype=torch.long)
    else:
        tags = tags.to(torch.long).reshape(-1)
        if tuple(tags.shape) != (embeds.shape[0],) or not bool((tags == 1).all().item()):
            raise DataContractError("unconditional text_token_tags must be all TEXT_TAG (1)")
    return embeds.to(torch.bfloat16).contiguous(), tags.contiguous()


__all__ = [
    "load_base_transformer",
    "load_silence_latents",
    "load_uncond_prompt_cache",
]
