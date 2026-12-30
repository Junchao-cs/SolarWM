"""Camera-free preencoded audio-video sample and encoder contracts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from solar.backends.solar_video.modeling.geometry import (
    audio_latents_for_video,
    latent_frames_to_pixel_frames,
)
from solar.errors import DataContractError

if TYPE_CHECKING:
    from solar.backends.solar_video.modeling.layout import SegmentSpec


@dataclass(frozen=True)
class PreencodedSample:
    """One pure audio-video preencoded training or inference sample."""

    sample_id: str
    prompt_embeds: Any
    text_token_tags: Any
    anchor_latents: Any | None = None
    target_latents: Any | None = None
    has_audio: bool = False
    audio_latents: Any | None = None
    audio_valid_fraction: Any | None = None
    caption: str = ""
    cond_mode: str = "i2va"
    t2va_embeds: Any | None = None
    t2va_tags: Any | None = None
    i2va_embeds: Any | None = None
    i2va_tags: Any | None = None
    i2va_anchor_latents: Any | None = None
    segments: SegmentSpec | None = None
    clip_frame_count: int | None = None

    @property
    def has_anchor(self) -> bool:
        return self.cond_mode != "t2va" and self.anchor_latents is not None

    def causal_segments(self, chunks: int) -> SegmentSpec | None:
        """Legacy prompts use five-latent blocks, including when the anchor is absent."""
        if self.segments is not None or self.has_anchor:
            return self.segments
        from solar.backends.solar_video.modeling.geometry import audio_edge
        from solar.backends.solar_video.modeling.layout import SegmentSpec

        return SegmentSpec(
            tuple(range(5, 5 * chunks + 1, 5)),
            tuple(audio_edge(i + 1) for i in range(chunks)),
            has_anchor=False,
        )

    def as_cond_mode(self, mode: str) -> PreencodedSample:
        """Return a view of this sample active in ``'i2va'`` or ``'t2va'`` conditioning mode."""

        norm = str(mode).strip().lower()
        if norm not in {"i2va", "t2va"}:
            raise DataContractError(f"unsupported cond_mode={mode!r}; expected 'i2va' or 't2va'")
        if norm == self.cond_mode and (
            (norm == "t2va" and self.anchor_latents is None)
            or (norm == "i2va" and self.anchor_latents is not None)
        ):
            return self

        if self.segments is not None:
            raise DataContractError(
                "Re-read the source with the requested online conditioning mode"
            )
        orig_i2_emb = (
            self.i2va_embeds
            if self.i2va_embeds is not None
            else (self.prompt_embeds if self.cond_mode == "i2va" else None)
        )
        orig_i2_tag = (
            self.i2va_tags
            if self.i2va_tags is not None
            else (self.text_token_tags if self.cond_mode == "i2va" else None)
        )
        orig_anc = (
            self.i2va_anchor_latents
            if self.i2va_anchor_latents is not None
            else self.anchor_latents
        )
        orig_t2_emb = (
            self.t2va_embeds
            if self.t2va_embeds is not None
            else (self.prompt_embeds if self.cond_mode == "t2va" else None)
        )
        orig_t2_tag = (
            self.t2va_tags
            if self.t2va_tags is not None
            else (self.text_token_tags if self.cond_mode == "t2va" else None)
        )

        if norm == "t2va":
            if orig_t2_emb is None or orig_t2_tag is None:
                raise DataContractError(
                    f"sample {self.sample_id!r} cannot switch to cond_mode='t2va' "
                    "without t2va_embeds/t2va_tags"
                )
            return PreencodedSample(
                sample_id=self.sample_id,
                prompt_embeds=orig_t2_emb,
                text_token_tags=orig_t2_tag,
                anchor_latents=None,
                target_latents=self.target_latents,
                has_audio=self.has_audio,
                audio_latents=self.audio_latents,
                audio_valid_fraction=self.audio_valid_fraction,
                caption=self.caption,
                cond_mode="t2va",
                t2va_embeds=orig_t2_emb,
                t2va_tags=orig_t2_tag,
                i2va_embeds=orig_i2_emb,
                i2va_tags=orig_i2_tag,
                i2va_anchor_latents=orig_anc,
            )

        if orig_i2_emb is None or orig_i2_tag is None or orig_anc is None:
            raise DataContractError(
                f"sample {self.sample_id!r} cannot switch to cond_mode='i2va' "
                "without i2va_embeds/i2va_tags/anchor_latents"
            )
        return PreencodedSample(
            sample_id=self.sample_id,
            prompt_embeds=orig_i2_emb,
            text_token_tags=orig_i2_tag,
            anchor_latents=orig_anc,
            target_latents=self.target_latents,
            has_audio=self.has_audio,
            audio_latents=self.audio_latents,
            audio_valid_fraction=self.audio_valid_fraction,
            caption=self.caption,
            cond_mode="i2va",
            t2va_embeds=orig_t2_emb,
            t2va_tags=orig_t2_tag,
            i2va_embeds=orig_i2_emb,
            i2va_tags=orig_i2_tag,
            i2va_anchor_latents=orig_anc,
        )


def sample_latent_frames(sample: PreencodedSample, *, default: int = 47) -> int:
    """Return temporal video latent length ``T`` of ``sample`` (or ``default`` if missing)."""

    if sample.target_latents is None:
        return int(default)
    return int(sample.target_latents.shape[1])


def sample_audio_steps(sample: PreencodedSample, *, default_latents: int = 47) -> int:
    """Return per-channel AudioVAE step count ``A`` aligned with ``sample``."""

    if sample.segments is not None:
        return sample.segments.audio_ends[-1]
    if sample.audio_latents is not None:
        return int(sample.audio_latents.shape[-1])
    t_lat = sample_latent_frames(sample, default=default_latents)
    return audio_latents_for_video(latent_frames_to_pixel_frames(t_lat))


def build_encoder_contract(
    *,
    pixel_frames: int = 158,
    encoded_latents: int = 47,
    height: int = 768,
    width: int = 1344,
    latent_channels: int = 24,
    audio_enabled: bool = True,
    audio_steps: int = 263,
    preencode_version: str = "solar_video.varlen.audio.v1",
    variable_length: bool = True,
) -> dict[str, Any]:
    """Build portable JSON metadata describing preencoded shard geometry."""

    payload: dict[str, Any] = {
        "schema": "solar_video.encoder-contract.v1",
        "preencode_version": preencode_version,
        "pixel_frames": int(pixel_frames),
        "encoded_latents": int(encoded_latents),
        "height": int(height),
        "width": int(width),
        "latent_channels": int(latent_channels),
        "latent_height": int(height) // 16,
        "latent_width": int(width) // 16,
        "audio_enabled": bool(audio_enabled),
        "audio_channels": 2 if audio_enabled else 0,
        "audio_features": 32 if audio_enabled else 0,
        "audio_steps": int(audio_steps) if audio_enabled else 0,
    }
    if variable_length:
        payload["variable_length"] = True
    return payload


def verify_encoder_contract_file(
    path: str | Path | None,
    *,
    data_cfg: Mapping[str, Any],
) -> dict[str, Any] | None:
    if path is None:
        return None
    contract_path = Path(path)
    if not contract_path.is_file():
        raise DataContractError(f"encoder contract file not found: {contract_path}")
    payload = json.loads(contract_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise DataContractError("encoder contract JSON must be an object")
    varlen = bool(data_cfg.get("variable_length", False)) or bool(
        payload.get("variable_length", False)
    )
    checked_fields = (
        ("height", "width", "latent_channels")
        if varlen
        else ("pixel_frames", "encoded_latents", "height", "width", "latent_channels")
    )
    for field in checked_fields:
        if field in payload and int(payload[field]) != int(data_cfg[field]):
            raise DataContractError(
                f"encoder contract {field}={payload[field]} != "
                f"config data.{field}={data_cfg[field]}"
            )
    return dict(payload)


def parse_sample_tensors(
    sample_id: str,
    tensors: Mapping[str, Any],
    meta: Mapping[str, Any] | None = None,
    *,
    latent_channels: int = 24,
    encoded_latents: int = 47,
    latent_height: int = 48,
    latent_width: int = 84,
    audio_steps: int = 263,
    allow_condition_only: bool = False,
    allow_variable_length: bool = False,
    min_encoded_latents: int = 2,
    max_encoded_latents: int | None = None,
    cond_mode: str = "i2va",
    segments: SegmentSpec | None = None,
) -> PreencodedSample:
    """Validate and materialize a :class:`PreencodedSample` from shard tensors.

    Any legacy camera/event/memory tensors present in older shards are ignored cleanly.
    """

    import torch

    norm_mode = str(cond_mode).strip().lower()
    if norm_mode not in {"i2va", "t2va"}:
        raise DataContractError(f"unsupported cond_mode={cond_mode!r}; expected 'i2va' or 't2va'")

    meta_map = dict(meta or {})
    has_i2_prompt = "prompt_embeds" in tensors and tensors["prompt_embeds"] is not None
    has_t2_prompt = "t2va_embeds" in tensors and tensors["t2va_embeds"] is not None
    has_anchor_t = "anchor_latents" in tensors and tensors["anchor_latents"] is not None

    if norm_mode == "i2va" and (not has_i2_prompt or not has_anchor_t):
        raise DataContractError(
            f"sample {sample_id!r} requires 'prompt_embeds' and 'anchor_latents'"
        )
    if norm_mode == "t2va" and not has_t2_prompt and not has_i2_prompt:
        raise DataContractError(f"sample {sample_id!r} requires 't2va_embeds' or 'prompt_embeds'")

    i2_prompt = None
    i2_tags = None
    if has_i2_prompt:
        p_raw = torch.as_tensor(tensors["prompt_embeds"])
        if p_raw.ndim == 3 and p_raw.shape[0] == 1:
            p_raw = p_raw[0]
        if p_raw.ndim != 2 or p_raw.shape[0] < 1:
            raise DataContractError(
                f"sample {sample_id!r} invalid prompt_embeds shape {tuple(p_raw.shape)}"
            )
        i2_prompt = p_raw.to(torch.bfloat16).contiguous()
        if "text_token_tags" in tensors and tensors["text_token_tags"] is not None:
            i2_tags = torch.as_tensor(tensors["text_token_tags"]).to(torch.long).reshape(-1)
        else:
            i2_tags = torch.ones((i2_prompt.shape[0],), dtype=torch.long)
        if tuple(i2_tags.shape) != (i2_prompt.shape[0],):
            raise DataContractError(f"sample {sample_id!r} text_token_tags length mismatch")

    t2_prompt = None
    t2_tags = None
    if has_t2_prompt:
        t2_raw = torch.as_tensor(tensors["t2va_embeds"])
        if t2_raw.ndim == 3 and t2_raw.shape[0] == 1:
            t2_raw = t2_raw[0]
        if t2_raw.ndim != 2 or t2_raw.shape[0] < 1:
            raise DataContractError(
                f"sample {sample_id!r} invalid t2va_embeds shape {tuple(t2_raw.shape)}"
            )
        t2_prompt = t2_raw.to(torch.bfloat16).contiguous()
        if "t2va_tags" in tensors and tensors["t2va_tags"] is not None:
            t2_tags = torch.as_tensor(tensors["t2va_tags"]).to(torch.long).reshape(-1)
        else:
            t2_tags = torch.ones((t2_prompt.shape[0],), dtype=torch.long)
        if tuple(t2_tags.shape) != (t2_prompt.shape[0],):
            raise DataContractError(f"sample {sample_id!r} t2va_tags length mismatch")

    anchor = None
    if has_anchor_t:
        anc_raw = torch.as_tensor(tensors["anchor_latents"])
        if anc_raw.ndim == 5 and anc_raw.shape[0] == 1:
            anc_raw = anc_raw[0]
        expected_anchor = (latent_channels, 1, latent_height, latent_width)
        if tuple(anc_raw.shape) != expected_anchor:
            raise DataContractError(
                f"sample {sample_id!r} anchor_latents shape {tuple(anc_raw.shape)} != "
                f"{expected_anchor}"
            )
        anchor = anc_raw.to(torch.bfloat16).contiguous()

    if norm_mode == "t2va":
        if t2_prompt is not None and t2_tags is not None:
            active_prompt = t2_prompt
            active_tags = t2_tags
        elif (
            str(meta_map.get("cond_mode", "")).lower() == "t2va"
            and i2_prompt is not None
            and i2_tags is not None
        ):
            active_prompt = i2_prompt
            active_tags = i2_tags
            t2_prompt = i2_prompt
            t2_tags = i2_tags
        else:
            raise DataContractError(
                f"sample {sample_id!r} requested cond_mode='t2va' without 't2va_embeds'"
            )
        active_anchor = None
    else:
        assert i2_prompt is not None and i2_tags is not None and anchor is not None
        active_prompt = i2_prompt
        active_tags = i2_tags
        active_anchor = anchor

    target = None
    expected_audio_steps = int(audio_steps)
    if "target_latents" in tensors and tensors["target_latents"] is not None:
        target_t = torch.as_tensor(tensors["target_latents"])
        if target_t.ndim == 5 and target_t.shape[0] == 1:
            target_t = target_t[0]
        if allow_variable_length:
            if (
                target_t.ndim != 4
                or int(target_t.shape[0]) != latent_channels
                or int(target_t.shape[2]) != latent_height
                or int(target_t.shape[3]) != latent_width
            ):
                raise DataContractError(
                    f"sample {sample_id!r} variable-length target_latents shape "
                    f"{tuple(target_t.shape)} != "
                    f"({latent_channels}, T, {latent_height}, {latent_width})"
                )
            obs_latents = int(target_t.shape[1])
            if obs_latents < int(min_encoded_latents) or (obs_latents - 2) % 5 != 0:
                raise DataContractError(
                    f"sample {sample_id!r} target_latents temporal length {obs_latents} "
                    f"must satisfy 5n+2 and >= {min_encoded_latents}"
                )
            if max_encoded_latents is not None and obs_latents > int(max_encoded_latents):
                raise DataContractError(
                    f"sample {sample_id!r} target_latents temporal length {obs_latents} "
                    f"exceeds max_encoded_latents={max_encoded_latents}"
                )
            expected_audio_steps = audio_latents_for_video(
                latent_frames_to_pixel_frames(obs_latents)
            )
        else:
            expected_target = (latent_channels, encoded_latents, latent_height, latent_width)
            if tuple(target_t.shape) != expected_target:
                raise DataContractError(
                    f"sample {sample_id!r} target_latents shape {tuple(target_t.shape)} "
                    f"!= {expected_target}"
                )
        target = target_t.to(torch.bfloat16).contiguous()
    elif not allow_condition_only:
        raise DataContractError(f"sample {sample_id!r} missing required 'target_latents'")

    has_audio = False
    if "has_audio" in tensors:
        has_audio = bool(torch.as_tensor(tensors["has_audio"]).reshape(-1)[0].item())
    elif "has_audio" in meta_map:
        has_audio = bool(meta_map["has_audio"])
    elif "audio_latents" in tensors:
        has_audio = True

    audio_latents = None
    audio_valid = None
    if has_audio:
        if "audio_latents" not in tensors:
            raise DataContractError(
                f"sample {sample_id!r} marked has_audio=True without audio_latents"
            )
        al = torch.as_tensor(tensors["audio_latents"])
        if al.ndim == 4 and al.shape[0] == 1:
            al = al[0]
        if tuple(al.shape) != (2, 32, expected_audio_steps):
            raise DataContractError(
                f"sample {sample_id!r} audio_latents shape {tuple(al.shape)} "
                f"!= (2, 32, {expected_audio_steps})"
            )
        audio_latents = al.to(torch.bfloat16).contiguous()
        if "audio_valid_fraction" in tensors:
            av = torch.as_tensor(tensors["audio_valid_fraction"]).to(torch.float32).reshape(-1)
            if tuple(av.shape) != (expected_audio_steps,):
                raise DataContractError(
                    f"sample {sample_id!r} audio_valid_fraction length "
                    f"{av.numel()} != {expected_audio_steps}"
                )
            audio_valid = av.clamp(0.0, 1.0).contiguous()
        else:
            audio_valid = torch.ones((expected_audio_steps,), dtype=torch.float32)

    if segments is not None and target is not None:
        # Validate the complete codec record above. Interior windows need not
        # end on a full 5n+2 VisualVAE cycle or contain its initial padding.
        v0, a0 = segments.video_offset, segments.audio_offset
        v1 = v0 + segments.video_ends[-1]
        a1 = a0 + segments.audio_ends[-1]
        if v1 > target.shape[1] or a1 > expected_audio_steps:
            raise DataContractError(f"sample {sample_id!r} window exceeds source bounds")
        if v0 or v1 < target.shape[1]:
            target = target[:, v0:v1].clone(memory_format=torch.contiguous_format)
        if audio_latents is not None and (a0 or a1 < expected_audio_steps):
            audio_latents = audio_latents[..., a0:a1].clone(memory_format=torch.contiguous_format)
            audio_valid = audio_valid[a0:a1].clone()

    return PreencodedSample(
        sample_id=str(sample_id),
        segments=segments,
        prompt_embeds=active_prompt,
        text_token_tags=active_tags,
        anchor_latents=active_anchor,
        target_latents=target,
        has_audio=has_audio,
        audio_latents=audio_latents,
        audio_valid_fraction=audio_valid,
        caption=str(meta_map.get("caption", "")),
        clip_frame_count=meta_map.get("clip_frame_count"),
        cond_mode=norm_mode,
        t2va_embeds=t2_prompt,
        t2va_tags=t2_tags,
        i2va_embeds=i2_prompt,
        i2va_tags=i2_tags,
        i2va_anchor_latents=anchor,
    )


__all__ = [
    "PreencodedSample",
    "build_encoder_contract",
    "parse_sample_tensors",
    "sample_audio_steps",
    "sample_latent_frames",
    "verify_encoder_contract_file",
]
