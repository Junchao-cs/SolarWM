"""Exact Stage0.5 data-ward flow-matching forward, Inverse CFG, and Euler sampler."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from .artifacts import H3ArtifactBatch
from .camera import H3_CAMERA_TRANSLATION_TRANSFORM, normalize_camera_translation_transform
from .distributed import (
    broadcast_sp_tensor,
    is_sequence_parallel_enabled,
)
from .flow import make_shifted_schedule
from .layout import (
    H3PackedLayout,
    build_row_timesteps,
    build_stage0p5_layout,
    patchify_video,
    unpatchify_video,
)


@dataclass(frozen=True)
class H3TorchLayout:
    source: H3PackedLayout
    position_ids: Any
    token_tags: Any
    video_indices: Any
    audio_indices: Any
    text_indices: Any
    camera_video_indices: Any
    camera_frame_ids: Any

    @property
    def target_video_output_slice(self) -> slice:
        return self.source.target_video_output_slice


def slice_image_only_prompt(prompt: Any, tags: Any) -> tuple[Any, Any]:
    """Keep ``<Picture 1>: `` + Qwen3-VL vision tokens and drop trailing caption text.

    Because Qwen3-VL uses strictly causal self-attention and sequential 3D
    position IDs, hidden states up through ``<|vision_end|>`` (the final token
    with ``tag == 0``) are invariant to trailing caption tokens, yielding the
    exact empty-text image-conditioned ``uc`` without re-running Qwen3-VL.
    """

    import torch

    if tags.ndim != 1:
        raise ValueError(f"text_token_tags must be 1D, got shape {tuple(tags.shape)}")
    if prompt.ndim not in (2, 3) or prompt.shape[-2] != tags.shape[0]:
        raise ValueError(
            f"prompt shape {tuple(prompt.shape)} does not align with tags {tuple(tags.shape)}"
        )
    vision_indices = torch.nonzero(tags == 0, as_tuple=False).reshape(-1)
    if vision_indices.numel() == 0:
        raise ValueError("image_only inverse_cfg requires vision tokens (tag == 0) in prompt")
    first_vision = int(vision_indices[0].item())
    last_vision = int(vision_indices[-1].item())
    if last_vision - first_vision + 1 != int(vision_indices.numel()):
        raise ValueError("vision token span (tag == 0) must be contiguous for image_only uc")
    end = last_vision + 1
    if prompt.ndim == 2:
        return prompt[:end, :].contiguous(), tags[:end].contiguous()
    return prompt[:, :end, :].contiguous(), tags[:end].contiguous()


def inverse_cfg_velocity(
    cond_velocity: Any,
    uncond_velocity: Any,
    *,
    scale: float,
) -> Any:
    """Apply Inverse CFG in FP32: ``v_tilde = (v_c + (s - 1) * sg(v_uc)) / s``.

    The stop-gradient on ``uncond_velocity`` prevents pushing the unconditional
    branch while dividing by ``s`` keeps loss magnitude and gradient scaling
    aligned with standard unguided flow matching.
    """

    scale_f = float(scale)
    cond_f = cond_velocity.float()
    if scale_f <= 1.0:
        return cond_f
    return (cond_f + (scale_f - 1.0) * uncond_velocity.detach().float()) / scale_f


class H3Stage0p5Core:
    """One model/silence/device implementation shared by train and inference."""

    def __init__(
        self,
        model: Any,
        silence_latents: Any,
        device: Any,
        *,
        audio_enabled: bool = False,
        audio_loss_weight: float = 0.0,
        camera_translation_transform: str = H3_CAMERA_TRANSLATION_TRANSFORM,
        video_timestep_shift: float = 12.0,
        audio_timestep_shift: float = 3.0,
        keyframe_noise_augmentation: float = 0.999,
        coupled_av_timesteps: bool = False,
        timestep_min_sigma: float = 0.0,
        timestep_max_sigma: float = 1.0,
        inverse_cfg_enabled: bool = False,
        inverse_cfg_scale: float = 1.0,
        inverse_cfg_audio_scale: float | None = None,
        inverse_cfg_sigma_min: float = 0.15,
        inverse_cfg_drop_text_prob: float = 0.0,
        inverse_cfg_uncond_mode: str | None = None,
        uncond_prompt_embeds: Any | None = None,
        uncond_text_token_tags: Any | None = None,
    ) -> None:
        self.audio_enabled = bool(audio_enabled)
        self.audio_loss_weight = float(audio_loss_weight)
        self.camera_translation_transform = normalize_camera_translation_transform(
            camera_translation_transform
        )
        self.video_timestep_shift = float(video_timestep_shift)
        self.audio_timestep_shift = float(audio_timestep_shift)
        self.keyframe_noise_augmentation = float(keyframe_noise_augmentation)
        self.coupled_av_timesteps = bool(coupled_av_timesteps)
        self.timestep_min_sigma = float(timestep_min_sigma)
        self.timestep_max_sigma = float(timestep_max_sigma)
        if not (0.0 <= self.timestep_min_sigma < self.timestep_max_sigma <= 1.0):
            raise ValueError(
                "timestep_min_sigma / timestep_max_sigma must satisfy 0 <= min < max <= 1"
            )
        self.inverse_cfg_enabled = bool(inverse_cfg_enabled)
        self.inverse_cfg_scale = float(inverse_cfg_scale)
        self.inverse_cfg_audio_scale = (
            self.inverse_cfg_scale
            if inverse_cfg_audio_scale is None
            else float(inverse_cfg_audio_scale)
        )
        self.inverse_cfg_sigma_min = float(inverse_cfg_sigma_min)
        self.inverse_cfg_drop_text_prob = float(inverse_cfg_drop_text_prob)
        if inverse_cfg_uncond_mode is None:
            resolved_uncond_mode = (
                "cached_empty"
                if (uncond_prompt_embeds is not None or uncond_text_token_tags is not None)
                else "image_only"
            )
        else:
            resolved_uncond_mode = str(inverse_cfg_uncond_mode).strip().lower()
        self.inverse_cfg_uncond_mode = resolved_uncond_mode
        self.uncond_prompt_embeds = uncond_prompt_embeds
        self.uncond_text_token_tags = uncond_text_token_tags
        if self.inverse_cfg_enabled:
            if self.inverse_cfg_scale <= 1.0:
                raise ValueError("inverse_cfg_scale must be > 1.0 when inverse_cfg is enabled")
            if self.inverse_cfg_audio_scale < 1.0:
                raise ValueError("inverse_cfg_audio_scale must be >= 1.0")
            if not (0.0 <= self.inverse_cfg_sigma_min < 1.0):
                raise ValueError("inverse_cfg_sigma_min must lie in [0, 1)")
            if not (0.0 <= self.inverse_cfg_drop_text_prob < 1.0):
                raise ValueError("inverse_cfg_drop_text_prob must lie in [0, 1)")
            if self.inverse_cfg_uncond_mode not in {"image_only", "cached_empty"}:
                raise ValueError(
                    "inverse_cfg_uncond_mode must be 'image_only' or 'cached_empty'"
                )
            if self.inverse_cfg_uncond_mode == "cached_empty" and (
                self.uncond_prompt_embeds is None or self.uncond_text_token_tags is None
            ):
                raise ValueError(
                    "cached_empty inverse_cfg requires pre-encoded uncond_prompt_embeds "
                    "and uncond_text_token_tags"
                )
        self.update_audio_scale = 1.0
        self.last_losses: dict[str, float] = {}
        self.model = model
        self.device = device
        self.silence = silence_latents
        self._layouts: dict[str, H3TorchLayout] = {}

    def layout(self, tags: Any) -> H3TorchLayout:
        import torch

        tags_cpu = tags.detach().cpu().long().numpy()
        key = hashlib.blake2s(tags_cpu.tobytes()).hexdigest()
        cached = self._layouts.get(key)
        if cached is not None:
            return cached
        source = build_stage0p5_layout(tags_cpu, 47, 48, 84, 263)
        layout = H3TorchLayout(
            source=source,
            position_ids=torch.from_numpy(source.position_ids).to(self.device),
            token_tags=torch.from_numpy(source.token_tags).long().to(self.device),
            video_indices=torch.from_numpy(source.video_indices).long().to(self.device),
            audio_indices=torch.from_numpy(source.audio_indices).long().to(self.device),
            text_indices=torch.from_numpy(source.text_indices).long().to(self.device),
            camera_video_indices=torch.from_numpy(source.camera_video_indices)
            .long()
            .to(self.device),
            camera_frame_ids=torch.from_numpy(source.camera_frame_ids).long().to(self.device),
        )
        self._layouts[key] = layout
        while len(self._layouts) > 16:
            self._layouts.pop(next(iter(self._layouts)))
        return layout

    def audio_rows(self) -> Any:
        audio = self.silence.to(
            device=self.device, dtype=__import__("torch").float32, non_blocking=True
        ).unsqueeze(0)
        return audio.permute(0, 1, 3, 2).reshape(1, -1, 32).contiguous()

    @staticmethod
    def _broadcast_logical_sample(*values: Any) -> None:
        """Make SP rank zero authoritative for every model input tensor."""

        if is_sequence_parallel_enabled():
            for value in values:
                broadcast_sp_tensor(value)

    def _camera(self, batch: H3ArtifactBatch, layout: H3TorchLayout) -> tuple[Any, Any, Any]:
        import torch

        views = batch.camera_viewmats.to(
            self.device, dtype=torch.float32, non_blocking=True
        ).unsqueeze(0)
        K = batch.camera_K.to(self.device, dtype=torch.float32, non_blocking=True).unsqueeze(0)
        if views.shape[1] == 47:
            return views, K, layout.camera_frame_ids
        if views.shape[1] == 47 * 1008:
            anchor_views = views[:, :1008]
            anchor_K = K[:, :1008]
            return (
                torch.cat((anchor_views, views), dim=1),
                torch.cat((anchor_K, K), dim=1),
                None,
            )
        raise RuntimeError("H3 camera artifact is neither latent nor token aligned")

    @staticmethod
    def _shift_base_sigma(base_sigma: Any, *, shift: float) -> Any:
        shifted = float(shift) * base_sigma / (1.0 + (float(shift) - 1.0) * base_sigma)
        return 1.0 - shifted

    @staticmethod
    def shifted_timestep(
        generator: Any | None,
        *,
        shift: float,
        device: Any,
        min_sigma: float = 0.0,
        max_sigma: float = 1.0,
    ) -> Any:
        import torch

        sigma = torch.rand((), generator=generator, device=device, dtype=torch.float32)
        if min_sigma > 0.0 or max_sigma < 1.0:
            sigma = float(min_sigma) + (float(max_sigma) - float(min_sigma)) * sigma
        return H3Stage0p5Core._shift_base_sigma(sigma, shift=shift)

    def _sample_timesteps(self, generator: Any | None) -> tuple[Any, Any]:
        """Draw training (video_t, audio_t), coupled from one base sigma when configured."""

        import torch

        if self.coupled_av_timesteps:
            base_sigma = torch.rand(
                (), generator=generator, device=self.device, dtype=torch.float32
            )
            if self.timestep_min_sigma > 0.0 or self.timestep_max_sigma < 1.0:
                base_sigma = self.timestep_min_sigma + (
                    self.timestep_max_sigma - self.timestep_min_sigma
                ) * base_sigma
            video_t = self._shift_base_sigma(base_sigma, shift=self.video_timestep_shift)
            audio_t = self._shift_base_sigma(base_sigma, shift=self.audio_timestep_shift)
            return video_t, audio_t
        audio_t = self.shifted_timestep(
            generator,
            shift=self.audio_timestep_shift,
            device=self.device,
            min_sigma=self.timestep_min_sigma,
            max_sigma=self.timestep_max_sigma,
        )
        return None, audio_t

    def _row_times(
        self, layout: H3TorchLayout, video_t: Any, audio_t: Any, device: Any
    ) -> tuple[Any, Any]:
        import torch

        times, inverse = build_row_timesteps(
            layout.source,
            float(video_t.item()),
            float(audio_t.item()),
            condition_video_timestep=self.keyframe_noise_augmentation,
        )
        return (
            torch.from_numpy(times).to(device=device, dtype=torch.float32),
            torch.from_numpy(inverse).to(device=device, dtype=torch.long),
        )

    def _forward(
        self,
        *,
        video_rows: Any,
        audio_rows: Any,
        prompt: Any,
        layout: H3TorchLayout,
        video_t: Any,
        audio_t: Any,
        viewmats: Any,
        K: Any,
        frame_ids: Any,
        return_audio: bool = False,
    ) -> Any:
        times, inverse = self._row_times(layout, video_t, audio_t, self.device)
        extra_kwargs: dict[str, Any] = {}
        if self.camera_translation_transform != H3_CAMERA_TRANSLATION_TRANSFORM:
            extra_kwargs["prope_kwargs"] = {
                "camera_translation_transform": self.camera_translation_transform
            }
        video, _audio = self.model(
            hidden_states=video_rows,
            audio_hidden_states=audio_rows,
            encoder_hidden_states=prompt,
            timestep=times,
            timestep_indices=inverse,
            token_tags=layout.token_tags,
            position_ids=layout.position_ids,
            video_indices=layout.video_indices,
            audio_indices=layout.audio_indices,
            text_indices=layout.text_indices,
            attention_mask=None,
            fused_prope=True,
            prope_token_indices=layout.camera_video_indices,
            prope_frame_ids=frame_ids,
            cam_viewmats=viewmats,
            cam_K=K,
            stage0p5_sequence_parallel=is_sequence_parallel_enabled(),
            return_dict=False,
            **extra_kwargs,
        )
        output = video[:, layout.target_video_output_slice]
        return (output, _audio) if return_audio else output

    def _uncond_condition(self, prompt: Any, tags: Any) -> tuple[Any, H3TorchLayout]:
        import torch

        if self.inverse_cfg_uncond_mode == "image_only":
            uncond_prompt, uncond_tags = slice_image_only_prompt(prompt, tags)
            return uncond_prompt, self.layout(uncond_tags)
        cached_prompt = self.uncond_prompt_embeds.to(
            self.device, dtype=torch.bfloat16, non_blocking=True
        )
        if cached_prompt.ndim == 2:
            cached_prompt = cached_prompt.unsqueeze(0)
        cached_tags = self.uncond_text_token_tags.to(self.device, dtype=torch.long)
        return cached_prompt, self.layout(cached_tags)

    def _training_audio(self, batch: Any) -> tuple[Any, Any | None]:
        import torch

        from solar.backends.minimax_h3.audio import audio_rows, read_audio_tensors

        if type(batch.has_audio) is not bool:
            raise ValueError("has_audio must be an explicit bool")
        if not batch.has_audio:
            if batch.audio_latents is not None or batch.audio_valid_fraction is not None:
                raise ValueError("missing audio cannot carry real tensors")
            return self.audio_rows(), None
        _, latent, valid = read_audio_tensors(
            {
                "has_audio": torch.tensor([True]),
                "audio_latents": batch.audio_latents,
                "audio_valid_fraction": batch.audio_valid_fraction,
            }
        )
        rows = audio_rows(latent).to(self.device, torch.float32)
        valid = valid.to(self.device, torch.float32)
        self._broadcast_logical_sample(rows, valid)
        return rows, valid

    def forward_loss(self, batch: H3ArtifactBatch, *, noise_seed: int | None) -> Any:
        import torch
        import torch.nn.functional as F

        generator = (
            None
            if noise_seed is None
            else torch.Generator(device=self.device).manual_seed(int(noise_seed))
        )
        clean = batch.target_latents.to(
            self.device, dtype=torch.float32, non_blocking=True
        ).unsqueeze(0)
        anchor = batch.anchor_latents.to(
            self.device, dtype=torch.float32, non_blocking=True
        ).unsqueeze(0)
        prompt = batch.prompt_embeds.to(
            self.device, dtype=torch.bfloat16, non_blocking=True
        ).unsqueeze(0)
        tags = batch.text_token_tags.to(self.device, dtype=torch.long)
        self._broadcast_logical_sample(tags)
        layout = self.layout(tags)
        viewmats, K, frame_ids = self._camera(batch, layout)
        self._broadcast_logical_sample(clean, anchor, prompt, viewmats, K)
        anchor_noise = torch.randn(
            anchor.shape, generator=generator, device=self.device, dtype=torch.float32
        )
        supervise_audio = False
        valid = None
        if self.audio_enabled:
            audio_clean, valid = self._training_audio(batch)
            supervise_audio = valid is not None
        else:
            audio_clean = self.audio_rows()
        audio_noise = torch.randn(
            audio_clean.shape, generator=generator, device=self.device, dtype=torch.float32
        )
        if self.coupled_av_timesteps:
            video_noise = torch.randn(
                clean.shape, generator=generator, device=self.device, dtype=torch.float32
            )
            video_t, audio_t = self._sample_timesteps(generator)
        else:
            _, audio_t = self._sample_timesteps(generator)
            video_noise = torch.randn(
                clean.shape, generator=generator, device=self.device, dtype=torch.float32
            )
            video_t = self.shifted_timestep(
                generator,
                shift=self.video_timestep_shift,
                device=self.device,
                min_sigma=self.timestep_min_sigma,
                max_sigma=self.timestep_max_sigma,
            )
        drop_flag = torch.zeros((), device=self.device, dtype=torch.int64)
        if self.inverse_cfg_enabled and self.inverse_cfg_drop_text_prob > 0.0:
            drop_flag = (
                torch.rand((), generator=generator, device=self.device, dtype=torch.float32)
                < self.inverse_cfg_drop_text_prob
            ).to(torch.int64)
        if is_sequence_parallel_enabled():
            for value in (anchor_noise, audio_noise, video_noise, video_t, audio_t, drop_flag):
                broadcast_sp_tensor(value)
        anchor_t = torch.tensor(
            self.keyframe_noise_augmentation, device=self.device, dtype=anchor.dtype
        )
        anchor_noisy = anchor_t * anchor + (1.0 - anchor_t) * anchor_noise
        audio_noisy = audio_t * audio_clean + (1.0 - audio_t) * audio_noise
        video_noisy = video_t * clean + (1.0 - video_t) * video_noise
        video_rows = torch.cat((patchify_video(anchor_noisy), patchify_video(video_noisy)), dim=1)
        target_rows = patchify_video(clean - video_noise)

        drop_text = bool(drop_flag.item())
        uncond_prompt = None
        uncond_layout = None
        uncond_frame_ids = None
        uncond_video = None
        uncond_audio = None
        if self.inverse_cfg_enabled:
            uncond_prompt, uncond_layout = self._uncond_condition(prompt, tags)
            _, _, uncond_frame_ids = self._camera(batch, uncond_layout)
            # Run the stop-grad unconditional pass FIRST across every rank:
            # (1) keeps FSDP collective counts identical even when sigma < sigma_min,
            # (2) frees uncond activations before grad forward starts (zero peak VRAM bloat),
            # (3) leaves the grad-enabled forward as the final FSDP forward before backward().
            with torch.no_grad():
                uncond_out = self._forward(
                    video_rows=video_rows,
                    audio_rows=audio_noisy,
                    prompt=uncond_prompt,
                    layout=uncond_layout,
                    video_t=video_t,
                    audio_t=audio_t,
                    viewmats=viewmats,
                    K=K,
                    frame_ids=uncond_frame_ids,
                    return_audio=supervise_audio,
                )
            if supervise_audio:
                uncond_video, uncond_audio = uncond_out
            else:
                uncond_video, uncond_audio = uncond_out, None

        main_prompt = uncond_prompt if drop_text else prompt
        main_layout = uncond_layout if drop_text else layout
        main_frame_ids = uncond_frame_ids if drop_text else frame_ids

        # Video-only samples in mixed-audio streams do not request audio output or
        # compute any audio loss; their noised silence rows stay in the forward pass.
        prediction = self._forward(
            video_rows=video_rows,
            audio_rows=audio_noisy,
            prompt=main_prompt,
            layout=main_layout,
            video_t=video_t,
            audio_t=audio_t,
            viewmats=viewmats,
            K=K,
            frame_ids=main_frame_ids,
            return_audio=supervise_audio,
        )
        audio_prediction = None
        if supervise_audio:
            prediction, audio_prediction = prediction
        if tuple(prediction.shape) != tuple(target_rows.shape):
            raise RuntimeError(
                f"H3 predicted rows {tuple(prediction.shape)} != {tuple(target_rows.shape)}"
            )

        effective_video_pred = prediction.float()
        effective_audio_pred = audio_prediction.float() if audio_prediction is not None else None
        effective_video_scale = 1.0
        effective_audio_scale = 1.0
        if self.inverse_cfg_enabled:
            video_sigma = 1.0 - float(video_t.item())
            if not drop_text and video_sigma >= self.inverse_cfg_sigma_min:
                effective_video_scale = self.inverse_cfg_scale
                effective_video_pred = inverse_cfg_velocity(
                    prediction, uncond_video, scale=effective_video_scale
                )
            if supervise_audio and uncond_audio is not None:
                audio_sigma = 1.0 - float(audio_t.item())
                if (
                    not drop_text
                    and self.inverse_cfg_audio_scale > 1.0
                    and audio_sigma >= self.inverse_cfg_sigma_min
                ):
                    effective_audio_scale = self.inverse_cfg_audio_scale
                    effective_audio_pred = inverse_cfg_velocity(
                        audio_prediction, uncond_audio, scale=effective_audio_scale
                    )

        video_loss = F.mse_loss(effective_video_pred, target_rows.float())
        if not self.audio_enabled:
            self.last_losses = dict(
                video_loss=float(video_loss.detach()),
                inverse_cfg_video_scale=float(effective_video_scale),
            )
            return video_loss
        if not supervise_audio:
            self.last_losses = dict(
                video_loss=float(video_loss.detach()),
                audio_loss=0.0,
                has_audio=0.0,
                inverse_cfg_video_scale=float(effective_video_scale),
                inverse_cfg_audio_scale=1.0,
            )
            return video_loss

        from solar.training.masked_objective import masked_feature_mse

        audio_loss = masked_feature_mse(
            prediction=effective_audio_pred,
            target=audio_clean - audio_noise,
            weights=valid.repeat(2).reshape(1, -1, 1),
        )
        self.last_losses = dict(
            video_loss=float(video_loss.detach()),
            audio_loss=float(audio_loss.detach()),
            has_audio=1.0,
            inverse_cfg_video_scale=float(effective_video_scale),
            inverse_cfg_audio_scale=float(effective_audio_scale),
        )
        return video_loss + self.audio_loss_weight * self.update_audio_scale * audio_loss

    def generate(self, batch: H3ArtifactBatch, *, noise_seed: int, num_inference_steps: int) -> Any:
        import torch

        generator = torch.Generator(device=self.device).manual_seed(int(noise_seed))
        anchor = batch.anchor_latents.to(
            self.device, dtype=torch.float32, non_blocking=True
        ).unsqueeze(0)
        prompt = batch.prompt_embeds.to(
            self.device, dtype=torch.bfloat16, non_blocking=True
        ).unsqueeze(0)
        tags = batch.text_token_tags.to(self.device, dtype=torch.long)
        self._broadcast_logical_sample(tags)
        layout = self.layout(tags)
        viewmats, K, frame_ids = self._camera(batch, layout)
        self._broadcast_logical_sample(anchor, prompt, viewmats, K)
        anchor_noise = torch.randn(
            anchor.shape, generator=generator, device=self.device, dtype=torch.float32
        )
        audio_clean = self.audio_rows()
        audio_noise = torch.randn(
            audio_clean.shape, generator=generator, device=self.device, dtype=torch.float32
        )
        current = torch.randn(
            (1, 24, 47, 48, 84),
            generator=generator,
            device=self.device,
            dtype=torch.float32,
        )
        if is_sequence_parallel_enabled():
            for value in (anchor_noise, audio_noise, current):
                broadcast_sp_tensor(value)
        anchor_t = self.keyframe_noise_augmentation
        anchor_rows = patchify_video(anchor_t * anchor + (1.0 - anchor_t) * anchor_noise)
        video_schedule = make_shifted_schedule(
            num_inference_steps, shift=self.video_timestep_shift
        )
        audio_schedule = make_shifted_schedule(
            num_inference_steps, shift=self.audio_timestep_shift
        )
        current_audio = audio_noise.clone() if self.audio_enabled else None
        with torch.no_grad():
            for index, (video_time, audio_time) in enumerate(
                zip(
                    video_schedule.timesteps,
                    audio_schedule.timesteps,
                    strict=True,
                )
            ):
                video_t = torch.tensor(float(video_time), device=self.device)
                audio_t = torch.tensor(float(audio_time), device=self.device)
                audio_rows = (
                    current_audio
                    if self.audio_enabled
                    else audio_t * audio_clean + (1.0 - audio_t) * audio_noise
                )
                prediction_rows = self._forward(
                    video_rows=torch.cat((anchor_rows, patchify_video(current)), dim=1),
                    audio_rows=audio_rows,
                    prompt=prompt,
                    layout=layout,
                    video_t=video_t,
                    audio_t=audio_t,
                    viewmats=viewmats,
                    K=K,
                    frame_ids=frame_ids,
                    **({"return_audio": True} if self.audio_enabled else {}),
                )
                if self.audio_enabled:
                    prediction_rows, audio_velocity = prediction_rows
                    from solar.backends.minimax_h3.torch_flow import euler_step

                    current_audio = euler_step(
                        current_audio,
                        audio_velocity.float(),
                        audio_t,
                        audio_schedule.sigmas[index],
                        audio_schedule.sigmas[index + 1],
                    )
                velocity = unpatchify_video(prediction_rows, 47, 48, 84, channels=24).float()
                if tuple(velocity.shape) != tuple(current.shape):
                    raise RuntimeError(
                        f"H3 inference velocity {tuple(velocity.shape)} != "
                        f"sample {tuple(current.shape)}"
                    )
                if not bool(torch.isfinite(velocity).all().item()):
                    raise FloatingPointError("H3 Stage0.5 inference predicted non-finite velocity")
                sigma = float(video_schedule.sigmas[index])
                sigma_next = float(video_schedule.sigmas[index + 1])
                if sigma == 0:
                    raise RuntimeError("H3 Euler schedule reached sigma zero early")
                denoised = current + sigma * velocity
                ratio = sigma_next / sigma
                current = ratio * current + (1.0 - ratio) * denoised
        if not bool(torch.isfinite(current).all().item()):
            raise FloatingPointError("H3 inference generated non-finite latents")
        if self.audio_enabled:
            from solar.backends.minimax_h3.audio import H3JointLatents

            if not bool(torch.isfinite(current_audio).all()):
                raise FloatingPointError("non-finite generated audio")
            return H3JointLatents(current.contiguous(), current_audio.contiguous())
        return current.contiguous()


__all__ = [
    "H3Stage0p5Core",
    "H3TorchLayout",
    "inverse_cfg_velocity",
    "slice_image_only_prompt",
]
