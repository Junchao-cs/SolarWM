"""Stage 0.5 bidirectional joint audio-video Flow Matching, Inverse CFG, and Euler sampling."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from solar.backends.solar_video.data.contracts import PreencodedSample
from solar.backends.solar_video.data.packing import PackedSampleBatch
from solar.backends.solar_video.distributed.sp import (
    broadcast_sp_tensor,
    is_sequence_parallel_enabled,
)
from solar.backends.solar_video.modeling.flow import euler_step, make_shifted_schedule, shift_sigma
from solar.backends.solar_video.modeling.geometry import (
    audio_latents_for_video,
    latent_frames_to_pixel_frames,
)
from solar.backends.solar_video.modeling.layout import (
    BidirectionalLayout,
    PackedBidirectionalLayout,
    SegmentSpec,
    build_bidirectional_layout,
    build_packed_bidirectional_layout,
    build_packed_row_timesteps,
    build_row_timesteps,
    estimate_bidirectional_tokens,
    patchify_video,
    unpatchify_video,
)

from .geometry import use_packed_grid
from .objectives import masked_feature_mse, scheduled_inverse_cfg, unconditional_prompt


@dataclass(frozen=True)
class GeneratedLatents:
    """Generated normalized video ``[1, C, T, H, W]`` and stereo audio ``[2, 32, A]`` latents."""

    video: torch.Tensor
    audio: torch.Tensor


def audio_latents_to_rows(latent: torch.Tensor) -> torch.Tensor:
    """Convert ``[2, 32, A]`` stereo AudioVAE latents into ``[1, 2*A, 32]`` channel-major rows."""

    if latent.ndim == 4 and latent.shape[0] == 1:
        latent = latent[0]
    if latent.ndim != 3 or latent.shape[0] != 2 or latent.shape[1] != 32:
        raise ValueError(f"audio latents must be [2, 32, A], got {tuple(latent.shape)}")
    return latent.float().permute(0, 2, 1).reshape(1, -1, 32).contiguous()


def rows_to_audio_latents(rows: torch.Tensor, audio_steps: int) -> torch.Tensor:
    """Convert ``[1, 2*A, 32]`` channel-major rows back into ``[2, 32, A]`` AudioVAE latents."""

    return rows.reshape(2, audio_steps, 32).permute(0, 2, 1).contiguous()


class Stage0p5Core:
    """Stage 0.5 bidirectional flow-matching trainer and NFE Euler sampler."""

    def __init__(
        self,
        model: Any,
        silence_latents: torch.Tensor,
        device: Any,
        *,
        encoded_latents: int = 47,
        latent_channels: int = 24,
        latent_height: int = 48,
        latent_width: int = 84,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        audio_enabled: bool = True,
        audio_loss_weight: float = 0.3,
        audio_loss_normalization: str = "supervised_mean",
        video_timestep_shift: float = 12.0,
        audio_timestep_shift: float = 3.0,
        keyframe_noise_augmentation: float = 0.999,
        coupled_av_timesteps: bool = False,
        timestep_min_sigma: float = 0.0,
        timestep_max_sigma: float = 1.0,
        inverse_cfg_enabled: bool = False,
        inverse_cfg_scale: float = 3.5,
        inverse_cfg_audio_scale: float | None = None,
        inverse_cfg_sigma_min: float = 0.15,
        inverse_cfg_schedule: str = "constant",
        inverse_cfg_drop_text_prob: float = 0.0,
        inverse_cfg_uncond_mode: str = "image_only",
        uncond_prompt_embeds: torch.Tensor | None = None,
        uncond_text_token_tags: torch.Tensor | None = None,
        loss_reduction: str = "sample_mean",
    ) -> None:
        self.model = model
        self.device = device
        self.silence = silence_latents
        self.encoded_latents = int(encoded_latents)
        self.latent_channels = int(latent_channels)
        self.latent_height = int(latent_height)
        self.latent_width = int(latent_width)
        self.patch_size = patch_size
        self.audio_steps = int(silence_latents.shape[-1])

        self.audio_enabled = bool(audio_enabled)
        self.audio_loss_weight = float(audio_loss_weight)
        self.audio_loss_normalization = str(audio_loss_normalization)
        self.video_timestep_shift = float(video_timestep_shift)
        self.audio_timestep_shift = float(audio_timestep_shift)
        self.keyframe_noise_augmentation = float(keyframe_noise_augmentation)
        self.coupled_av_timesteps = bool(coupled_av_timesteps)
        self.timestep_min_sigma = float(timestep_min_sigma)
        self.timestep_max_sigma = float(timestep_max_sigma)

        self.inverse_cfg_enabled = bool(inverse_cfg_enabled)
        self.inverse_cfg_scale = float(inverse_cfg_scale)
        self.inverse_cfg_audio_scale = (
            self.inverse_cfg_scale
            if inverse_cfg_audio_scale is None
            else float(inverse_cfg_audio_scale)
        )
        self.inverse_cfg_sigma_min = float(inverse_cfg_sigma_min)
        self.inverse_cfg_schedule = str(inverse_cfg_schedule).strip().lower()
        if self.inverse_cfg_schedule not in {"constant", "sigma"}:
            raise ValueError(f"unsupported inverse CFG schedule {inverse_cfg_schedule!r}")
        self.inverse_cfg_drop_text_prob = float(inverse_cfg_drop_text_prob)
        self.inverse_cfg_uncond_mode = str(inverse_cfg_uncond_mode).strip().lower()
        self.uncond_prompt_embeds = uncond_prompt_embeds
        self.uncond_text_token_tags = uncond_text_token_tags
        if (
            self.inverse_cfg_enabled
            and self.inverse_cfg_uncond_mode == "cached_empty"
            and (self.uncond_prompt_embeds is None or self.uncond_text_token_tags is None)
        ):
            raise ValueError("cached_empty inverse_cfg requires preencoded uncond prompt cache")
        if loss_reduction not in {"sample_mean", "token_mean"}:
            raise ValueError(f"unsupported loss_reduction {loss_reduction!r}")

        self.loss_reduction = str(loss_reduction)
        self.update_audio_scale: float = 1.0
        self.pack_audio_factor = 1.0
        self.last_losses: dict[str, float] = {}
        self._layouts: OrderedDict[str, BidirectionalLayout] = OrderedDict()
        self._packed_layouts: OrderedDict[str, PackedBidirectionalLayout] = OrderedDict()

    @staticmethod
    def _broadcast(*tensors: torch.Tensor) -> None:
        if is_sequence_parallel_enabled():
            for tensor in tensors:
                broadcast_sp_tensor(tensor)

    def layout(
        self,
        tags: torch.Tensor,
        *,
        num_latents: int | None = None,
        audio_steps: int | None = None,
        has_anchor: bool = True,
        segments: SegmentSpec | None = None,
    ) -> BidirectionalLayout:
        t_lat = self.encoded_latents if num_latents is None else int(num_latents)
        a_steps = self.audio_steps if audio_steps is None else int(audio_steps)
        anc_flag = int(bool(has_anchor))
        tags_np = tags.detach().cpu().long().numpy()
        key = hashlib.blake2s(
            tags_np.tobytes()
            + f":{self.latent_height}:{self.latent_width}".encode()
            + f":{t_lat}:{a_steps}:{anc_flag}:{segments}".encode()
        ).hexdigest()
        if key not in self._layouts:
            built = build_bidirectional_layout(
                tags_np,
                t_lat,
                self.latent_height,
                self.latent_width,
                a_steps,
                patch_size=self.patch_size,
                has_anchor=bool(has_anchor),
                segments=segments,
            ).to(self.device)
            self._layouts[key] = built
            while len(self._layouts) > 16:
                self._layouts.popitem(last=False)
        self._layouts.move_to_end(key)
        return self._layouts[key]

    def packed_layout(
        self,
        specs: Sequence[
            tuple[torch.Tensor, int, int]
            | tuple[torch.Tensor, int, int, bool]
            | tuple[torch.Tensor, int, int, bool, SegmentSpec | None]
        ],
        *,
        pad_to_length: int | None = None,
    ) -> PackedBidirectionalLayout:
        hasher = hashlib.blake2s()
        hasher.update(f"grid={self.latent_height}x{self.latent_width}|".encode())
        hasher.update(f"pad={pad_to_length}|n={len(specs)}|".encode())
        np_specs: list[tuple[Any, int, int, bool, SegmentSpec | None]] = []
        for item in specs:
            segments = None
            if len(item) == 5:
                tags, num_latents, audio_steps, item_has_anchor, segments = item
            elif len(item) == 4:
                tags, num_latents, audio_steps, item_has_anchor = item
            else:
                tags, num_latents, audio_steps = item
                item_has_anchor = True
            tags_np = tags.detach().cpu().long().numpy()
            t_lat = int(num_latents)
            a_steps = int(audio_steps)
            anc_flag = bool(item_has_anchor)
            hasher.update(tags_np.tobytes())
            hasher.update(f":{t_lat}:{a_steps}:{int(anc_flag)}:{segments};".encode())
            np_specs.append((tags_np, t_lat, a_steps, anc_flag, segments))
        key = hasher.hexdigest()
        if key not in self._packed_layouts:
            built = build_packed_bidirectional_layout(
                np_specs,
                self.latent_height,
                self.latent_width,
                patch_size=self.patch_size,
                pad_to_length=pad_to_length,
            ).to(self.device)
            self._packed_layouts[key] = built
            while len(self._packed_layouts) > 32:
                self._packed_layouts.popitem(last=False)
        self._packed_layouts.move_to_end(key)
        return self._packed_layouts[key]

    def silence_for_steps(self, audio_steps: int | None = None) -> torch.Tensor:
        steps = self.audio_steps if audio_steps is None else int(audio_steps)
        base = self.silence.to(device=self.device, dtype=torch.float32)
        cur = int(base.shape[-1])
        if steps <= cur:
            return base[:, :, :steps].contiguous()
        return F.pad(base, (0, steps - cur), mode="replicate").contiguous()

    def silence_rows(self, audio_steps: int | None = None) -> torch.Tensor:
        return audio_latents_to_rows(self.silence_for_steps(audio_steps))

    def _resolve_sample_geometry(self, sample: PreencodedSample) -> tuple[int, int]:
        if sample.target_latents is None:
            raise ValueError(
                f"Stage 0.5 training sample {sample.sample_id!r} missing target_latents"
            )
        t_lat = int(sample.target_latents.shape[1])
        if sample.has_audio and sample.audio_latents is not None:
            a_steps = int(sample.audio_latents.shape[-1])
        elif sample.segments is not None:
            a_steps = sample.segments.audio_ends[-1]
        elif t_lat == self.encoded_latents:
            a_steps = self.audio_steps
        else:
            a_steps = audio_latents_for_video(latent_frames_to_pixel_frames(t_lat))
        return t_lat, a_steps

    def _sample_timesteps(
        self, generator: torch.Generator | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        def _draw() -> torch.Tensor:
            u = torch.rand((), generator=generator, device=self.device, dtype=torch.float32)
            if self.timestep_min_sigma > 0.0 or self.timestep_max_sigma < 1.0:
                u = (
                    self.timestep_min_sigma
                    + (self.timestep_max_sigma - self.timestep_min_sigma) * u
                )
            return u

        if self.coupled_av_timesteps:
            base = _draw()
            return (
                1.0 - shift_sigma(base, self.video_timestep_shift),
                1.0 - shift_sigma(base, self.audio_timestep_shift),
            )
        u_a = _draw()
        u_v = _draw()
        return (
            1.0 - shift_sigma(u_v, self.video_timestep_shift),
            1.0 - shift_sigma(u_a, self.audio_timestep_shift),
        )

    def _uncond_tokens(
        self,
        prompt: torch.Tensor,
        tags: torch.Tensor,
        sample: PreencodedSample,
    ) -> tuple[torch.Tensor, torch.Tensor, SegmentSpec | None]:
        return unconditional_prompt(
            prompt,
            tags,
            sample.segments,
            image_only=sample.has_anchor and self.inverse_cfg_uncond_mode == "image_only",
            empty_prompt=self.uncond_prompt_embeds,
            empty_tags=self.uncond_text_token_tags,
        )

    def _training_velocity(
        self,
        pred: torch.Tensor,
        uncond: torch.Tensor | None,
        timestep: torch.Tensor,
        *,
        scale: float,
        dropped: bool,
    ) -> torch.Tensor:
        if uncond is None or dropped:
            return pred.float()
        return scheduled_inverse_cfg(
            pred,
            uncond,
            1.0 - timestep,
            scale=scale,
            sigma_min=self.inverse_cfg_sigma_min,
            schedule=self.inverse_cfg_schedule,
        )

    def _forward(
        self,
        *,
        video_rows: torch.Tensor,
        audio_rows: torch.Tensor,
        prompt: torch.Tensor,
        layout: BidirectionalLayout,
        video_t: torch.Tensor,
        audio_t: torch.Tensor,
        return_audio: bool = False,
    ) -> Any:
        times, indices = build_row_timesteps(
            layout,
            video_t,
            audio_t,
            condition_video_timestep=self.keyframe_noise_augmentation,
            device=self.device,
        )
        video_out, audio_out = self.model(
            hidden_states=video_rows,
            audio_hidden_states=audio_rows,
            encoder_hidden_states=prompt,
            timestep=times,
            timestep_indices=indices,
            attention_mask=None,
            packed_sequence_parallel=is_sequence_parallel_enabled(),
            return_dict=False,
            **layout.transformer_kwargs(),
        )
        pred_v = video_out[:, layout.target_video_output_slice]
        return (pred_v, audio_out) if return_audio else pred_v

    def _forward_packed(
        self,
        *,
        video_rows: torch.Tensor,
        audio_rows: torch.Tensor,
        prompt: torch.Tensor,
        layout: PackedBidirectionalLayout,
        video_timesteps: Sequence[torch.Tensor],
        audio_timesteps: Sequence[torch.Tensor],
        return_audio: bool = False,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
        times, indices = build_packed_row_timesteps(
            layout,
            video_timesteps,
            audio_timesteps,
            condition_video_timestep=self.keyframe_noise_augmentation,
            device=self.device,
        )
        video_out, audio_out = self.model(
            hidden_states=video_rows,
            audio_hidden_states=audio_rows,
            encoder_hidden_states=prompt,
            timestep=times,
            timestep_indices=indices,
            packed_sequence_parallel=is_sequence_parallel_enabled(),
            return_dict=False,
            **layout.transformer_kwargs(),
        )
        pred_v = [video_out[:, sl] for sl in layout.target_video_output_slices]
        if not return_audio:
            return pred_v, None
        pred_a = [audio_out[:, sl] for sl in layout.audio_output_slices]
        return pred_v, pred_a

    def _training_audio(
        self, batch: PreencodedSample, *, audio_steps: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        steps = self.audio_steps if audio_steps is None else int(audio_steps)
        if not batch.has_audio or batch.audio_latents is None:
            return self.silence_rows(steps), None
        rows = audio_latents_to_rows(batch.audio_latents).to(
            device=self.device, dtype=torch.float32
        )
        valid = (
            batch.audio_valid_fraction.to(device=self.device, dtype=torch.float32)
            if batch.audio_valid_fraction is not None
            else torch.ones((steps,), device=self.device, dtype=torch.float32)
        )
        valid_2ch = valid.repeat(2).reshape(1, -1, 1)
        self._broadcast(rows, valid_2ch)
        return rows, valid_2ch

    @use_packed_grid
    def forward_packed_loss(
        self,
        batch: PackedSampleBatch | Sequence[PreencodedSample],
        *,
        noise_seed: int | None = None,
        sample_noise_seeds: Sequence[int] | None = None,
        pad_to_tokens: int | None = None,
        loss_reduction: str | None = None,
    ) -> torch.Tensor:
        """Compute Stage 0.5 Flow Matching loss over a packed multi-video variable-length batch."""

        if isinstance(batch, PackedSampleBatch):
            samples = batch.samples
            resolved_pad = batch.pad_to_tokens if pad_to_tokens is None else pad_to_tokens
        else:
            samples = tuple(batch)
            resolved_pad = pad_to_tokens
        if sample_noise_seeds is not None and len(sample_noise_seeds) != len(samples):
            raise ValueError("sample_noise_seeds length must match number of packed samples")

        reduction = self.loss_reduction if loss_reduction is None else str(loss_reduction)
        if reduction not in {"sample_mean", "token_mean"}:
            raise ValueError(f"unsupported loss_reduction {reduction!r}")

        shared_gen = (
            None
            if (noise_seed is None or sample_noise_seeds is not None)
            else torch.Generator(device=self.device).manual_seed(int(noise_seed))
        )

        kna = self.keyframe_noise_augmentation
        video_row_parts: list[torch.Tensor] = []
        target_row_parts: list[torch.Tensor] = []
        audio_noisy_parts: list[torch.Tensor] = []
        audio_clean_parts: list[torch.Tensor] = []
        audio_noise_parts: list[torch.Tensor] = []
        audio_valid_parts: list[torch.Tensor | None] = []
        supervise_audio_flags: list[bool] = []
        prompts: list[torch.Tensor] = []
        tags_list: list[torch.Tensor] = []
        uc_prompts: list[torch.Tensor] = []
        uc_tags_list: list[torch.Tensor] = []
        uc_segments: list[SegmentSpec | None] = []
        geometries: list[tuple[int, int]] = []
        anchor_flags: list[bool] = []
        video_ts: list[torch.Tensor] = []
        audio_ts: list[torch.Tensor] = []
        drop_flags: list[bool] = []

        for idx, sample in enumerate(samples):
            t_lat, a_steps = self._resolve_sample_geometry(sample)
            assert sample.target_latents is not None
            gen = (
                torch.Generator(device=self.device).manual_seed(int(sample_noise_seeds[idx]))
                if sample_noise_seeds is not None
                else shared_gen
            )

            has_anchor = sample.has_anchor
            clean = sample.target_latents.to(device=self.device, dtype=torch.float32).unsqueeze(0)
            prompt = sample.prompt_embeds.to(device=self.device, dtype=torch.bfloat16).unsqueeze(0)
            tags = sample.text_token_tags.to(device=self.device, dtype=torch.long)
            if has_anchor:
                assert sample.anchor_latents is not None
                anchor: torch.Tensor | None = sample.anchor_latents.to(
                    device=self.device, dtype=torch.float32
                ).unsqueeze(0)
                self._broadcast(tags, clean, anchor, prompt)
            else:
                anchor = None
                self._broadcast(tags, clean, prompt)

            valid = None
            supervise_audio = False
            if self.audio_enabled:
                audio_clean, valid = self._training_audio(sample, audio_steps=a_steps)
                supervise_audio = valid is not None and float(valid.sum().item()) > 0.0
            else:
                audio_clean = self.silence_rows(a_steps)

            anchor_noise = (
                torch.randn(anchor.shape, generator=gen, device=self.device, dtype=torch.float32)
                if anchor is not None
                else None
            )
            audio_noise = torch.randn(
                audio_clean.shape, generator=gen, device=self.device, dtype=torch.float32
            )
            video_noise = torch.randn(
                clean.shape, generator=gen, device=self.device, dtype=torch.float32
            )
            vt, at = self._sample_timesteps(gen)

            drop_flag = torch.zeros((), device=self.device, dtype=torch.int64)
            if self.inverse_cfg_enabled and self.inverse_cfg_drop_text_prob > 0.0:
                drop_flag = (
                    torch.rand((), generator=gen, device=self.device, dtype=torch.float32)
                    < self.inverse_cfg_drop_text_prob
                ).to(torch.int64)
            if anchor_noise is not None:
                self._broadcast(anchor_noise, audio_noise, video_noise, vt, at, drop_flag)
            else:
                self._broadcast(audio_noise, video_noise, vt, at, drop_flag)

            audio_noisy = at * audio_clean + (1.0 - at) * audio_noise
            video_noisy = vt * clean + (1.0 - vt) * video_noise

            if anchor is not None and anchor_noise is not None:
                anchor_noisy = kna * anchor + (1.0 - kna) * anchor_noise
                v_rows = torch.cat(
                    (
                        patchify_video(anchor_noisy, patch_size=self.patch_size),
                        patchify_video(video_noisy, patch_size=self.patch_size),
                    ),
                    dim=1,
                )
            else:
                v_rows = patchify_video(video_noisy, patch_size=self.patch_size)
            t_rows = patchify_video(clean - video_noise, patch_size=self.patch_size)

            video_row_parts.append(v_rows)
            target_row_parts.append(t_rows)
            audio_noisy_parts.append(audio_noisy)
            audio_clean_parts.append(audio_clean)
            audio_noise_parts.append(audio_noise)
            audio_valid_parts.append(valid)
            supervise_audio_flags.append(supervise_audio)
            prompts.append(prompt)
            tags_list.append(tags)
            geometries.append((t_lat, a_steps))
            anchor_flags.append(has_anchor)
            video_ts.append(vt)
            audio_ts.append(at)
            drop_flags.append(bool(drop_flag.item()))

            if self.inverse_cfg_enabled:
                uc_p, uc_t, uc_spec = self._uncond_tokens(prompt, tags, sample)
                uc_prompts.append(uc_p)
                uc_tags_list.append(uc_t)
                uc_segments.append(uc_spec)

        packed_video_rows = torch.cat(video_row_parts, dim=1)
        packed_audio_rows = torch.cat(audio_noisy_parts, dim=1)
        any_supervise_audio = any(supervise_audio_flags)

        uncond_v_list: list[torch.Tensor] | None = None
        uncond_a_list: list[torch.Tensor] | None = None
        if self.inverse_cfg_enabled:
            uc_specs = [
                (uc_tags_list[i], *geometries[i], anchor_flags[i], uc_segments[i])
                for i in range(len(samples))
            ]
            uc_active = sum(
                estimate_bidirectional_tokens(
                    int(uc_t.numel()),
                    t_lat,
                    self.latent_height,
                    self.latent_width,
                    a_steps,
                    patch_size=self.patch_size,
                    has_anchor=has_anc,
                )
                for uc_t, t_lat, a_steps, has_anc, _ in uc_specs
            )
            uc_pad = max(int(resolved_pad), uc_active) if resolved_pad is not None else None
            uc_layout = self.packed_layout(uc_specs, pad_to_length=uc_pad)
            with torch.no_grad():
                uncond_v_list, uncond_a_list = self._forward_packed(
                    video_rows=packed_video_rows,
                    audio_rows=packed_audio_rows,
                    prompt=torch.cat(uc_prompts, dim=1),
                    layout=uc_layout,
                    video_timesteps=video_ts,
                    audio_timesteps=audio_ts,
                    return_audio=any_supervise_audio,
                )

        main_prompts = [
            uc_prompts[i] if (self.inverse_cfg_enabled and drop_flags[i]) else prompts[i]
            for i in range(len(samples))
        ]
        main_specs = [
            (
                uc_tags_list[i] if (self.inverse_cfg_enabled and drop_flags[i]) else tags_list[i],
                *geometries[i],
                anchor_flags[i],
                uc_segments[i] if drop_flags[i] else samples[i].segments,
            )
            for i in range(len(samples))
        ]
        main_active = sum(
            estimate_bidirectional_tokens(
                int(t.numel()),
                t_lat,
                self.latent_height,
                self.latent_width,
                a_steps,
                patch_size=self.patch_size,
                has_anchor=has_anc,
            )
            for t, t_lat, a_steps, has_anc, _ in main_specs
        )
        main_pad = max(int(resolved_pad), main_active) if resolved_pad is not None else None
        main_layout = self.packed_layout(main_specs, pad_to_length=main_pad)

        pred_v_list, pred_a_list = self._forward_packed(
            video_rows=packed_video_rows,
            audio_rows=packed_audio_rows,
            prompt=torch.cat(main_prompts, dim=1),
            layout=main_layout,
            video_timesteps=video_ts,
            audio_timesteps=audio_ts,
            return_audio=any_supervise_audio,
        )

        per_sample_v_losses: list[torch.Tensor] = []
        per_sample_v_tokens: list[int] = []
        supervised_a_losses: list[torch.Tensor] = []

        for i in range(len(samples)):
            eff_v = self._training_velocity(
                pred_v_list[i],
                uncond_v_list[i] if uncond_v_list is not None else None,
                video_ts[i],
                scale=self.inverse_cfg_scale,
                dropped=drop_flags[i],
            )
            per_sample_v_losses.append(F.mse_loss(eff_v, target_row_parts[i].float()))
            per_sample_v_tokens.append(int(target_row_parts[i].shape[1]))

            if self.audio_enabled and supervise_audio_flags[i] and pred_a_list is not None:
                eff_a = self._training_velocity(
                    pred_a_list[i],
                    uncond_a_list[i] if uncond_a_list is not None else None,
                    audio_ts[i],
                    scale=self.inverse_cfg_audio_scale,
                    dropped=drop_flags[i],
                )
                a_target = (audio_clean_parts[i] - audio_noise_parts[i]).float()
                supervised_a_losses.append(
                    masked_feature_mse(
                        prediction=eff_a,
                        target=a_target,
                        weights=audio_valid_parts[i],
                    )
                )

        num_samples = len(samples)
        if reduction == "token_mean":
            tot_v_toks = float(max(sum(per_sample_v_tokens), 1))
            video_loss = sum(
                vl * (float(nt) / tot_v_toks)
                for vl, nt in zip(per_sample_v_losses, per_sample_v_tokens, strict=True)
            )
        else:
            video_loss = sum(per_sample_v_losses) / float(num_samples)

        active_toks = main_layout.active_tokens
        padded_toks = main_layout.padded_tokens
        util = float(active_toks) / float(max(padded_toks, 1))
        t2va_cnt = sum(1 for has_anc in anchor_flags if not has_anc)
        t2va_ratio = float(t2va_cnt) / float(max(num_samples, 1))

        if not self.audio_enabled or not supervised_a_losses:
            self.last_losses = {
                "video_loss": float(video_loss.detach().item()),
                "audio_loss": 0.0,
                "has_audio": 0.0,
                "t2va_ratio": t2va_ratio,
                "packed_samples": float(num_samples),
                "packed_active_tokens": float(active_toks),
                "packed_padded_tokens": float(padded_toks),
                "packing_utilization": util,
            }
            return video_loss

        pack_audio_sample_mean = sum(supervised_a_losses) / float(num_samples)
        supervised_audio_mean = sum(supervised_a_losses) / float(len(supervised_a_losses))
        scale = 1.0 if self.audio_loss_normalization == "sample_mean" else self.update_audio_scale
        total = (
            video_loss
            + self.audio_loss_weight * scale * self.pack_audio_factor * pack_audio_sample_mean
        )
        self.last_losses = {
            "video_loss": float(video_loss.detach().item()),
            "audio_loss": float(supervised_audio_mean.detach().item()),
            "has_audio": float(len(supervised_a_losses)) / float(num_samples),
            "t2va_ratio": t2va_ratio,
            "packed_samples": float(num_samples),
            "packed_active_tokens": float(active_toks),
            "packed_padded_tokens": float(padded_toks),
            "packing_utilization": util,
        }
        return total

    def forward_loss(
        self,
        batch: PreencodedSample | PackedSampleBatch | Sequence[PreencodedSample],
        *,
        noise_seed: int | None = None,
    ) -> torch.Tensor:
        if isinstance(batch, PackedSampleBatch) or (
            isinstance(batch, Sequence) and not isinstance(batch, PreencodedSample)
        ):
            return self.forward_packed_loss(batch, noise_seed=noise_seed)
        if batch.target_latents is None:
            raise ValueError("Stage 0.5 training requires target_latents")
        t_lat, a_steps = self._resolve_sample_geometry(batch)
        generator = (
            None
            if noise_seed is None
            else torch.Generator(device=self.device).manual_seed(int(noise_seed))
        )
        has_anchor = batch.has_anchor
        clean = batch.target_latents.to(device=self.device, dtype=torch.float32).unsqueeze(0)
        prompt = batch.prompt_embeds.to(device=self.device, dtype=torch.bfloat16).unsqueeze(0)
        tags = batch.text_token_tags.to(device=self.device, dtype=torch.long)
        if has_anchor:
            assert batch.anchor_latents is not None
            anchor: torch.Tensor | None = batch.anchor_latents.to(
                device=self.device, dtype=torch.float32
            ).unsqueeze(0)
            self._broadcast(tags, clean, anchor, prompt)
        else:
            anchor = None
            self._broadcast(tags, clean, prompt)
        layout = self.layout(
            tags,
            num_latents=t_lat,
            audio_steps=a_steps,
            has_anchor=has_anchor,
            segments=batch.segments,
        )

        supervise_audio = False
        valid = None
        if self.audio_enabled:
            audio_clean, valid = self._training_audio(batch, audio_steps=a_steps)
            supervise_audio = valid is not None and float(valid.sum().item()) > 0.0
        else:
            audio_clean = self.silence_rows(a_steps)

        anchor_noise = (
            torch.randn(anchor.shape, generator=generator, device=self.device, dtype=torch.float32)
            if anchor is not None
            else None
        )
        audio_noise = torch.randn(
            audio_clean.shape, generator=generator, device=self.device, dtype=torch.float32
        )
        video_noise = torch.randn(
            clean.shape, generator=generator, device=self.device, dtype=torch.float32
        )
        video_t, audio_t = self._sample_timesteps(generator)

        drop_flag = torch.zeros((), device=self.device, dtype=torch.int64)
        if self.inverse_cfg_enabled and self.inverse_cfg_drop_text_prob > 0.0:
            drop_flag = (
                torch.rand((), generator=generator, device=self.device, dtype=torch.float32)
                < self.inverse_cfg_drop_text_prob
            ).to(torch.int64)
        if anchor_noise is not None:
            self._broadcast(anchor_noise, audio_noise, video_noise, video_t, audio_t, drop_flag)
        else:
            self._broadcast(audio_noise, video_noise, video_t, audio_t, drop_flag)

        kna = self.keyframe_noise_augmentation
        audio_noisy = audio_t * audio_clean + (1.0 - audio_t) * audio_noise
        video_noisy = video_t * clean + (1.0 - video_t) * video_noise

        if anchor is not None and anchor_noise is not None:
            anchor_noisy = kna * anchor + (1.0 - kna) * anchor_noise
            video_rows = torch.cat(
                (
                    patchify_video(anchor_noisy, patch_size=self.patch_size),
                    patchify_video(video_noisy, patch_size=self.patch_size),
                ),
                dim=1,
            )
        else:
            video_rows = patchify_video(video_noisy, patch_size=self.patch_size)
        target_rows = patchify_video(clean - video_noise, patch_size=self.patch_size)

        drop_text = bool(drop_flag.item())
        uncond_prompt = None
        uncond_layout = None
        uncond_v = None
        uncond_a = None
        if self.inverse_cfg_enabled:
            uncond_prompt, uc_tags, uc_segments = self._uncond_tokens(prompt, tags, batch)
            uncond_layout = self.layout(
                uc_tags,
                num_latents=t_lat,
                audio_steps=a_steps,
                has_anchor=has_anchor,
                segments=uc_segments,
            )
            with torch.no_grad():
                uc_out = self._forward(
                    video_rows=video_rows,
                    audio_rows=audio_noisy,
                    prompt=uncond_prompt,
                    layout=uncond_layout,
                    video_t=video_t,
                    audio_t=audio_t,
                    return_audio=supervise_audio,
                )
            if supervise_audio:
                uncond_v, uncond_a = uc_out
            else:
                uncond_v = uc_out

        main_prompt = uncond_prompt if (self.inverse_cfg_enabled and drop_text) else prompt
        main_layout = uncond_layout if (self.inverse_cfg_enabled and drop_text) else layout
        assert main_prompt is not None and main_layout is not None

        pred = self._forward(
            video_rows=video_rows,
            audio_rows=audio_noisy,
            prompt=main_prompt,
            layout=main_layout,
            video_t=video_t,
            audio_t=audio_t,
            return_audio=supervise_audio,
        )
        pred_a = None
        if supervise_audio:
            pred_v, pred_a = pred
        else:
            pred_v = pred

        eff_v = self._training_velocity(
            pred_v, uncond_v, video_t, scale=self.inverse_cfg_scale, dropped=drop_text
        )

        video_loss = F.mse_loss(eff_v, target_rows.float())
        t2va_val = 0.0 if has_anchor else 1.0
        if not self.audio_enabled or not supervise_audio or pred_a is None:
            self.last_losses = {
                "video_loss": float(video_loss.detach().item()),
                "audio_loss": 0.0,
                "has_audio": 0.0,
                "t2va_ratio": t2va_val,
            }
            return video_loss

        eff_a = self._training_velocity(
            pred_a, uncond_a, audio_t, scale=self.inverse_cfg_audio_scale, dropped=drop_text
        )
        audio_target = (audio_clean - audio_noise).float()
        audio_loss = masked_feature_mse(prediction=eff_a, target=audio_target, weights=valid)
        scale = 1.0 if self.audio_loss_normalization == "sample_mean" else self.update_audio_scale
        total = video_loss + self.audio_loss_weight * scale * audio_loss
        self.last_losses = {
            "video_loss": float(video_loss.detach().item()),
            "audio_loss": float(audio_loss.detach().item()),
            "has_audio": 1.0,
            "t2va_ratio": t2va_val,
        }
        return total

    @torch.no_grad()
    def generate(
        self,
        batch: PreencodedSample,
        *,
        noise_seed: int = 42,
        num_inference_steps: int = 30,
        decode_latents: int | None = None,
    ) -> GeneratedLatents:
        """Sample bidirectional joint video/audio latents via shifted Euler integration."""

        if batch.segments is not None:
            t_lat = batch.segments.video_ends[-1]
            a_steps = batch.segments.audio_ends[-1]
            if decode_latents is not None and t_lat != int(decode_latents):
                raise ValueError("decode_latents must match the final video segment boundary")
        else:
            t_lat = self.encoded_latents if decode_latents is None else int(decode_latents)
            p_frames = latent_frames_to_pixel_frames(t_lat)
            a_steps = (
                audio_latents_for_video(p_frames)
                if t_lat != self.encoded_latents
                else self.audio_steps
            )

        generator = torch.Generator(device=self.device).manual_seed(int(noise_seed))
        has_anchor = batch.has_anchor
        prompt = batch.prompt_embeds.to(device=self.device, dtype=torch.bfloat16).unsqueeze(0)
        tags = batch.text_token_tags.to(device=self.device, dtype=torch.long)
        if has_anchor:
            assert batch.anchor_latents is not None
            anchor: torch.Tensor | None = batch.anchor_latents.to(
                device=self.device, dtype=torch.float32
            ).unsqueeze(0)
            self._broadcast(tags, anchor, prompt)
        else:
            anchor = None
            self._broadcast(tags, prompt)
        layout = self.layout(
            tags,
            num_latents=t_lat,
            audio_steps=a_steps,
            has_anchor=has_anchor,
            segments=batch.segments,
        )

        anchor_noise = (
            torch.randn(anchor.shape, generator=generator, device=self.device, dtype=torch.float32)
            if anchor is not None
            else None
        )
        cur_v = torch.randn(
            (1, self.latent_channels, t_lat, self.latent_height, self.latent_width),
            generator=generator,
            device=self.device,
            dtype=torch.float32,
        )
        cur_a = torch.randn(
            (1, 2 * a_steps, 32), generator=generator, device=self.device, dtype=torch.float32
        )
        if anchor is not None and anchor_noise is not None:
            self._broadcast(anchor_noise, cur_v, cur_a)
            kna = self.keyframe_noise_augmentation
            anchor_rows: torch.Tensor | None = patchify_video(
                kna * anchor + (1.0 - kna) * anchor_noise, patch_size=self.patch_size
            )
        else:
            self._broadcast(cur_v, cur_a)
            anchor_rows = None

        v_sched = make_shifted_schedule(
            num_inference_steps + 1, shift=self.video_timestep_shift, device=self.device
        )
        a_sched = make_shifted_schedule(
            num_inference_steps + 1, shift=self.audio_timestep_shift, device=self.device
        )

        for step in range(num_inference_steps):
            vt = v_sched.timesteps[step]
            at = a_sched.timesteps[step]
            patched_v = patchify_video(cur_v, patch_size=self.patch_size)
            v_rows = (
                torch.cat((anchor_rows, patched_v), dim=1) if anchor_rows is not None else patched_v
            )
            vel_v_rows, vel_a_rows = self._forward(
                video_rows=v_rows,
                audio_rows=cur_a if self.audio_enabled else self.silence_rows(a_steps),
                prompt=prompt,
                layout=layout,
                video_t=vt,
                audio_t=at,
                return_audio=True,
            )
            vel_v = unpatchify_video(
                vel_v_rows, t_lat, self.latent_height, self.latent_width, patch_size=self.patch_size
            )
            cur_v = euler_step(
                cur_v, vel_v.float(), vt, v_sched.sigmas[step], v_sched.sigmas[step + 1]
            )
            if self.audio_enabled:
                cur_a = euler_step(
                    cur_a, vel_a_rows.float(), at, a_sched.sigmas[step], a_sched.sigmas[step + 1]
                )

        audio_out = (
            rows_to_audio_latents(cur_a, a_steps)
            if self.audio_enabled
            else self.silence_for_steps(a_steps)
        )
        return GeneratedLatents(video=cur_v.contiguous(), audio=audio_out.contiguous())


__all__ = [
    "GeneratedLatents",
    "Stage0p5Core",
    "audio_latents_to_rows",
    "rows_to_audio_latents",
]
