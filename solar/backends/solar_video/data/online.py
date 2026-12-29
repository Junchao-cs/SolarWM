"""Process-local, frozen Qwen3-VL conditioning for preencoded audio and video."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from solar.errors import BackendContractError, DataContractError


def _rgb_frame(value: Any) -> Any:
    """Normalize the raw first frame without rescaling, decoding or sampling pixels."""
    import torch
    from PIL import Image

    frame = torch.as_tensor(value)
    if frame.dtype != torch.uint8 or frame.ndim != 3 or min(frame.shape) == 0:
        raise DataContractError("first_frame must be a nonempty uint8 RGB tensor in HWC or CHW")
    if frame.shape[-1] != 3:
        if frame.shape[0] != 3:
            raise DataContractError("first_frame must have three RGB channels")
        frame = frame.permute(1, 2, 0)
    return Image.fromarray(frame.cpu().contiguous().numpy())


class OnlineTextEncoder:
    """Run Qwen locally so each data replica may encode a different number of prompts."""

    def __init__(self, *, text_encoder: Any, tokenizer: Any, processor: Any, device: Any):
        self.text_encoder = text_encoder.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.processor = processor
        self.device = device
        self._empty: tuple[Any, Any] | None = None
        self._image_lengths: dict[tuple[int, int], int] = {}

    @classmethod
    def from_config(cls, model_cfg: Mapping[str, Any], device: Any) -> OnlineTextEncoder:
        """Load only the local text, vision and tokenization components of H3."""
        import torch

        from solar.backends.minimax_h3.official_codec import H3_TEXT_ENCODER_LAYER

        try:
            from transformers import (
                Qwen2TokenizerFast,
                Qwen3VLForConditionalGeneration,
                Qwen3VLProcessor,
            )
        except ImportError as exc:
            raise BackendContractError("Online prompt encoding requires Qwen3-VL support") from exc

        root = Path(model_cfg["checkpoint_path"])
        tokenizer = Qwen2TokenizerFast.from_pretrained(
            str(root / "tokenizer"), local_files_only=True
        )
        processor = Qwen3VLProcessor.from_pretrained(str(root / "processor"), local_files_only=True)
        if not hasattr(processor, "create_mm_token_type_ids"):
            raise BackendContractError("Qwen3-VL processor must support multimodal token type IDs")
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(root / "text_encoder"),
            local_files_only=True,
            dtype=getattr(torch, model_cfg.get("torch_dtype", "bfloat16")),
        )
        # At the final layer Transformers returns a post-normalization state.
        # H3 consumes the intermediate (pre-normalization) hidden state instead.
        depth = model.config.text_config.num_hidden_layers
        if depth <= H3_TEXT_ENCODER_LAYER:
            raise BackendContractError(
                f"H3 requires more than {H3_TEXT_ENCODER_LAYER} Qwen text layers, got {depth}"
            )
        return cls(
            text_encoder=model.to(device), tokenizer=tokenizer, processor=processor, device=device
        )

    def empty_prompt(self) -> tuple[Any, Any]:
        """Cache the native one-space text conditioning for inverse guidance."""
        if self._empty is None:
            self._empty = self.encode(" ")
        return self._empty

    def count_tokens(self, text: str, image: Any | None = None) -> int:
        """Count the native H3 presentation without running the Qwen model."""
        length = len(self.tokenizer(text, add_special_tokens=False)["input_ids"])
        if image is None:
            return length
        if image.ndim != 3 or 3 not in (image.shape[0], image.shape[-1]):
            raise DataContractError("Expected a HWC or CHW RGB image")
        size = tuple(image.shape[:2] if image.shape[-1] == 3 else image.shape[1:])
        if size not in self._image_lengths:
            processor = self.processor.image_processor
            if hasattr(processor, "get_number_of_image_patches"):
                patches = processor.get_number_of_image_patches(*size)
            else:
                grid = processor(images=[_rgb_frame(image)], return_tensors="pt")["image_grid_thw"]
                patches = int(grid[0].prod())
            # Same label, vision start/end, and merged visual rows as encode_joint_prompt_condition.
            label = self.tokenizer("<Picture 1>: ", add_special_tokens=False)["input_ids"]
            self._image_lengths[size] = len(label) + 2 + patches // processor.merge_size**2
        return length + self._image_lengths[size]

    def encode(self, text: str, image: Any | None = None) -> tuple[Any, Any]:
        """Return CPU BF16 [tokens, 5120] states and [tokens] modality tags."""
        import torch

        from solar.backends.minimax_h3.official_codec import (
            encode_joint_prompt_condition,
            encode_uncond_prompt_condition,
        )

        kwargs = {
            "text_encoder": self.text_encoder,
            "tokenizer": self.tokenizer,
            "processor": self.processor,
            "device": self.device,
        }
        with torch.no_grad():
            if image is None:
                # The native text-only path uses the supplied text verbatim without chat framing.
                return encode_uncond_prompt_condition(text=text, **kwargs)
            return encode_joint_prompt_condition(_rgb_frame(image), text, **kwargs)
