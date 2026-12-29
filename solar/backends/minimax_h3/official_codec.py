"""Official Qwen/VisualVAE/AudioVAE codec shared by online and preencode paths."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from solar.errors import DataContractError
from solar.preencode import EncoderContract, validate_encoded_tensors

from .artifacts import h3_encoder_contract, h3_silence_profile
from .codec import H3Codec, H3RawSample, validate_raw_sample

H3_TEXT_ENCODER_LAYER = 50
H3_VIDEO_VAE_SEED = 42
H3_AUDIO_HOP_LENGTH = 800
H3_AUDIO_LATENTS = 263
H3_SILENCE_METADATA = {"artifact": "official-audiovae-encoded-stereo-zero-waveform"}
H3_UNCOND_SCHEMA = "solarwm.minimax-h3-uncond.v1"
H3_UNCOND_DEFAULT_TEXT = " "


def _pixels(value: Any, *, device: Any) -> Any:
    import torch

    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if tensor.ndim == 4 and tensor.shape[-1] == 3:
        tensor = tensor.permute(3, 0, 1, 2).unsqueeze(0)
    elif tensor.ndim == 5 and tensor.shape[1] == 3:
        pass
    else:
        raise DataContractError("H3 pixels must be [T,H,W,3] or [B,3,T,H,W]")
    if tuple(tensor.shape) != (1, 3, 158, 768, 1344):
        raise DataContractError(f"H3 pixels must be [1,3,158,768,1344], got {tuple(tensor.shape)}")
    return tensor.to(device=device, non_blocking=True).contiguous()


def encode_joint_prompt_condition(
    keyframe: Any, caption: str, *, processor: Any, tokenizer: Any, text_encoder: Any, device: Any
) -> tuple[Any, Any]:
    import torch
    from PIL import Image

    if not isinstance(keyframe, Image.Image):
        array = np.asarray(keyframe, dtype=np.uint8)
        keyframe = Image.fromarray(array, mode="RGB")
    vision = processor.image_processor(images=[keyframe], return_tensors="pt")
    grid = vision["image_grid_thw"]
    merge = processor.image_processor.merge_size**2
    image_tokens = int(grid[0].prod()) // merge
    label_ids = tokenizer("<Picture 1>: ", add_special_tokens=False)["input_ids"]
    vision_ids = (
        [tokenizer.convert_tokens_to_ids("<|vision_start|>")]
        + [tokenizer.convert_tokens_to_ids("<|image_pad|>")] * image_tokens
        + [tokenizer.convert_tokens_to_ids("<|vision_end|>")]
    )
    caption_ids = tokenizer(str(caption), add_special_tokens=False)["input_ids"]
    token_ids = label_ids + vision_ids + caption_ids
    tags = [1] * len(label_ids) + [0] * len(vision_ids) + [1] * len(caption_ids)
    if not token_ids:
        raise DataContractError("H3 Qwen presentation produced no tokens")
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    token_types = torch.tensor(
        processor.create_mm_token_type_ids([token_ids]),
        dtype=torch.long,
        device=device,
    )
    outputs = text_encoder.model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        mm_token_type_ids=token_types,
        use_cache=False,
        output_hidden_states=True,
        pixel_values=vision["pixel_values"].to(device, text_encoder.dtype),
        image_grid_thw=grid.to(device),
    )
    if len(outputs.hidden_states) <= H3_TEXT_ENCODER_LAYER:
        raise DataContractError("H3 Qwen has no hidden state 50")
    hidden = outputs.hidden_states[H3_TEXT_ENCODER_LAYER][0].to(torch.bfloat16).contiguous().cpu()
    tags_tensor = torch.tensor(tags, dtype=torch.long)
    if tuple(hidden.shape) != (len(token_ids), 5120):
        raise DataContractError("H3 Qwen hidden state has the wrong shape")
    return hidden, tags_tensor


def encode_uncond_prompt_condition(
    *,
    text: str = H3_UNCOND_DEFAULT_TEXT,
    processor: Any,
    tokenizer: Any,
    text_encoder: Any,
    device: Any,
) -> tuple[Any, Any]:
    """Encode an unconditional empty-text probe via Qwen3-VL layer 50 (musubi-tuner style).

    Unlike joint image+caption conditioning, the unconditional probe carries no
    ``<Picture 1>`` vision tokens and defaults to a single space ``" "`` (falling
    back to ``" "`` if ``""`` tokenizes to zero IDs under ``add_special_tokens=False``).
    """

    import torch

    probe_text = str(text)
    token_ids = tokenizer(probe_text, add_special_tokens=False)["input_ids"]
    if not token_ids and probe_text == "":
        token_ids = tokenizer(H3_UNCOND_DEFAULT_TEXT, add_special_tokens=False)["input_ids"]
    if not token_ids:
        raise DataContractError("H3 unconditional probe text produced no tokens")
    tags = [1] * len(token_ids)
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "use_cache": False,
        "output_hidden_states": True,
    }
    if hasattr(processor, "create_mm_token_type_ids"):
        kwargs["mm_token_type_ids"] = torch.tensor(
            processor.create_mm_token_type_ids([token_ids]),
            dtype=torch.long,
            device=device,
        )
    outputs = text_encoder.model(**kwargs)
    if len(outputs.hidden_states) <= H3_TEXT_ENCODER_LAYER:
        raise DataContractError("H3 Qwen has no hidden state 50")
    hidden = outputs.hidden_states[H3_TEXT_ENCODER_LAYER][0].to(torch.bfloat16).contiguous().cpu()
    tags_tensor = torch.tensor(tags, dtype=torch.long)
    if tuple(hidden.shape) != (len(token_ids), 5120):
        raise DataContractError("H3 unconditional Qwen hidden state has the wrong shape")
    return hidden, tags_tensor


def load_uncond_prompt_cache(path: str) -> tuple[Any, Any, dict[str, Any]]:
    """Load and validate a pre-encoded empty-text unconditional probe safetensors file."""

    import hashlib
    from pathlib import Path

    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    resolved = Path(str(path))
    if not resolved.is_file():
        raise DataContractError(f"H3 unconditional prompt cache does not exist: {resolved}")
    tensors = load_file(str(resolved), device="cpu")
    with safe_open(str(resolved), framework="pt", device="cpu") as handle:
        raw_meta = dict(handle.metadata() or {})
    if "prompt_embeds" not in tensors:
        raise DataContractError("H3 unconditional prompt cache is missing 'prompt_embeds'")
    embeds = tensors["prompt_embeds"]
    if embeds.ndim == 3 and embeds.shape[0] == 1:
        embeds = embeds[0]
    if embeds.ndim != 2 or embeds.shape[0] < 1 or embeds.shape[1] != 5120:
        raise DataContractError(
            f"H3 unconditional prompt_embeds must be [L, 5120] with L>=1, got {tuple(embeds.shape)}"
        )
    if embeds.dtype not in {torch.bfloat16, torch.float32}:
        raise DataContractError(
            f"H3 unconditional prompt_embeds must be BF16 or FP32, got {embeds.dtype}"
        )
    if not bool(torch.isfinite(embeds).all().item()):
        raise DataContractError("H3 unconditional prompt_embeds contains non-finite values")
    embeds = embeds.to(torch.bfloat16).contiguous()
    if "text_token_tags" in tensors:
        tags = tensors["text_token_tags"].to(torch.long).reshape(-1)
        if tuple(tags.shape) != (embeds.shape[0],):
            raise DataContractError("H3 unconditional text_token_tags length differs from embeds")
        if not bool((tags == 1).all().item()):
            raise DataContractError(
                "H3 unconditional text_token_tags must contain only TEXT_TAG (1)"
            )
    else:
        tags = torch.ones((embeds.shape[0],), dtype=torch.long)
    sha256 = hashlib.sha256(resolved.read_bytes()).hexdigest()
    profile = {
        "schema": raw_meta.get("schema", H3_UNCOND_SCHEMA),
        "tokens": int(embeds.shape[0]),
        "sha256": sha256,
        "uncond_text": raw_meta.get("uncond_text", H3_UNCOND_DEFAULT_TEXT),
        "qwen_hidden_state": int(raw_meta.get("qwen_hidden_state", H3_TEXT_ENCODER_LAYER)),
    }
    return embeds, tags.contiguous(), profile


class OfficialH3Codec(H3Codec):
    """Concrete official H3 encoder implementation."""

    def __init__(
        self,
        *,
        text_encoder: Any,
        tokenizer: Any,
        processor: Any,
        video_vae: Any,
        audio_vae: Any,
        device: Any,
        encoder_identity: str,
    ) -> None:
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.processor = processor
        self.video_vae = video_vae
        self.audio_vae = audio_vae
        self.video_vae.set_attention_backend("native")
        self.audio_vae.set_attention_backend("native")
        self.device = device
        self.identity = str(encoder_identity).strip()
        if not self.identity:
            raise DataContractError("official H3 codec requires encoder identity")
        self._contract = h3_encoder_contract(encoder_identity=self.identity)
        self._silence: Any = None
        self._encoders_active = True

    @property
    def contract(self) -> EncoderContract:
        return self._contract

    def bind_silence_profile(self) -> None:
        """Freeze readable silence semantics into every row contract."""

        self._contract = h3_encoder_contract(
            encoder_identity=self.identity,
            silence_artifact_profile=h3_silence_profile(),
        )

    def silence_artifact_bytes(self) -> bytes:
        """Serialize the online/offline global silence artifact identically."""

        from safetensors.torch import save

        return save(
            {"silence_158f": self._silence_latents()},
            metadata=H3_SILENCE_METADATA,
        )

    def activate_encoders(self) -> None:
        """Move the per-sample video and prompt encoders onto their CUDA device."""

        if self._encoders_active:
            return
        self.text_encoder.to(self.device)
        self.video_vae.to(self.device)
        self._encoders_active = True

    def offload_encoders(self) -> None:
        """Release conditioner memory before the 33B training forward."""

        import torch

        self.text_encoder.to("cpu")
        self.video_vae.to("cpu")
        self.audio_vae.to("cpu")
        self._encoders_active = False
        if getattr(self.device, "type", str(self.device)) == "cuda":
            torch.cuda.empty_cache()

    def _video_latents(self, pixels: Any, *, seed: int) -> Any:
        import torch

        mean = torch.tensor(self.video_vae.config.latents_mean).view(1, -1, 1, 1, 1)
        std = torch.tensor(self.video_vae.config.latents_std).view(1, -1, 1, 1, 1)
        pixel_mean = torch.tensor((0.485, 0.456, 0.406), device=pixels.device).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor((0.229, 0.224, 0.225), device=pixels.device).view(1, -1, 1, 1, 1)
        normalized = (pixels.float().div(255.0) - pixel_mean) / pixel_std
        posterior = self.video_vae.encode(normalized, return_dict=False)[0]
        latent = posterior.sample(generator=torch.Generator().manual_seed(int(seed)))
        # This fp16 round before mean/std normalization is part of the required
        # cache identity, despite the final BF16 storage.
        latent = latent.to(torch.float16).float().cpu()
        return ((latent - mean) / std).to(torch.bfloat16).contiguous()

    def _joint_prompt(self, keyframe: Any, caption: str) -> tuple[Any, Any]:
        return encode_joint_prompt_condition(
            keyframe,
            caption,
            processor=self.processor,
            tokenizer=self.tokenizer,
            text_encoder=self.text_encoder,
            device=self.device,
        )

    def _silence_latents(self) -> Any:
        import torch

        if self._silence is not None:
            return self._silence
        waveform = torch.zeros(
            (2, 1, H3_AUDIO_LATENTS * H3_AUDIO_HOP_LENGTH),
            dtype=torch.float32,
            device=self.device,
        )
        posterior = self.audio_vae.encode(waveform, return_dict=False)[0]
        latent = posterior.mode().float().cpu()
        mean = torch.tensor(self.audio_vae.config.latents_mean).view(1, -1, 1)
        std = torch.tensor(self.audio_vae.config.latents_std).view(1, -1, 1)
        self._silence = ((latent - mean) / std).to(torch.bfloat16).contiguous()
        if tuple(self._silence.shape) != (2, 32, H3_AUDIO_LATENTS):
            raise DataContractError("official AudioVAE silence is not [2,32,263]")
        return self._silence

    # H3Codec protocol -------------------------------------------------
    def encode_target_video(self, sample: H3RawSample) -> Any:
        validate_raw_sample(sample)
        return self._video_latents(
            _pixels(sample.frames, device=self.device), seed=H3_VIDEO_VAE_SEED
        )[0]

    def encode_rgb_anchor(self, frame: Any, *, seed: int = H3_VIDEO_VAE_SEED) -> Any:
        """Independently encode one uint8 RGB frame on a variable-size canvas."""
        import torch

        frame = torch.as_tensor(frame)
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != torch.uint8:
            raise DataContractError("Expected a single HWC uint8 RGB frame")
        pixels = frame.permute(2, 0, 1)[None, :, None].to(self.device)
        with torch.inference_mode():
            return self._video_latents(pixels, seed=seed)[0]

    def encode_visual_anchor(self, sample: H3RawSample) -> Any:
        validate_raw_sample(sample)
        pixels = _pixels(sample.frames, device=self.device)[:, :, :1]
        return self._video_latents(pixels, seed=H3_VIDEO_VAE_SEED)[0]

    def encode_joint_prompt(self, sample: H3RawSample) -> tuple[Any, Any]:
        validate_raw_sample(sample)
        return self._joint_prompt(np.asarray(sample.frames)[0], sample.caption)

    def encode_silence_audio(self, sample: H3RawSample) -> Any:
        validate_raw_sample(sample)
        return self._silence_latents()

    # offline preencode protocol --------------------------------------
    def encode(
        self,
        *,
        sample_id: str,
        pixels: Any,
        caption: str,
        camera: Any,
        seed: int,
    ) -> Mapping[str, Any]:
        import torch

        if not isinstance(camera, Mapping):
            raise DataContractError("H3 preencode camera must be a mapping")
        c2w = torch.as_tensor(camera.get("camera_c2w"), dtype=torch.float32)
        K = torch.as_tensor(camera.get("camera_K"), dtype=torch.float32)
        source_indices = torch.as_tensor(camera.get("source_frame_indices"), dtype=torch.long)
        prepared = _pixels(pixels, device=self.device)
        with torch.inference_mode():
            target = self._video_latents(prepared, seed=int(seed))[0]
            anchor = self._video_latents(prepared[:, :, :1], seed=int(seed))[0]
            prompt, tags = self._joint_prompt(np.asarray(pixels)[0], str(caption))
        values = {
            "target_latents": target,
            "anchor_latents": anchor,
            "prompt_embeds": prompt,
            "text_token_tags": tags,
            "source_frame_indices": source_indices.contiguous(),
            "camera_c2w": c2w.contiguous(),
            "camera_K": K.contiguous(),
        }
        validate_encoded_tensors(values, self.contract)
        return values


__all__ = [
    "H3_AUDIO_HOP_LENGTH",
    "H3_AUDIO_LATENTS",
    "H3_SILENCE_METADATA",
    "H3_TEXT_ENCODER_LAYER",
    "H3_UNCOND_DEFAULT_TEXT",
    "H3_UNCOND_SCHEMA",
    "H3_VIDEO_VAE_SEED",
    "OfficialH3Codec",
    "encode_uncond_prompt_condition",
    "load_uncond_prompt_cache",
]
