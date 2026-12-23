"""Camera-conditioned Stage1 joint AV teacher forcing and autoregressive sampling.

Native 24-fps audio aligns with the video chunks. Both TF-FM and AnyFlow
train 45 video / 255 audio latents with W6.
Sampling recomputes the clean prefix to preserve the same causal attention.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from solar.training.anyflow import sample_anyflow_time_pairs

from .audio import H3JointLatents, read_audio_tensors
from .camera import H3_CAMERA_TRANSLATION_TRANSFORM, normalize_camera_translation_transform
from .distributed import (
    broadcast_sp_tensor,
    get_dp_group,
    get_dp_rank,
    get_dp_world_size,
    is_sequence_parallel_enabled,
)
from .joint_layout import audio_chunk_sizes, audio_edge, build_joint_layout
from .layout import patchify_video, unpatchify_video
from .resampling_forcing import (
    H3ResamplingDocBank,
    ResamplingForcingConfig,
    parse_resampling_forcing_config,
    resample_joint_history,
)
from .segmented_attention import (
    H3JointPrefixCache,
    H3JointSegmentRun,
    H3JointSuffix,
    joint_prefix_reuse_enabled,
)


@dataclass(frozen=True)
class JointInputs:
    prompt: Any
    tags: Any
    anchor: Any
    views: Any
    intrinsics: Any
    event_hidden: Any = None
    event_chunk: int | None = None
    gt_video: Any = None


class H3JointStage1Core:
    def __init__(
        self,
        model: Any,
        silence: Any,
        device: Any,
        train: Any,
        *,
        latent_height: int = 48,
        latent_width: int = 84,
        camera_translation_transform: str = H3_CAMERA_TRANSLATION_TRANSFORM,
        video_timestep_shift: float = 12.0,
        audio_timestep_shift: float = 3.0,
        keyframe_noise_augmentation: float = 0.999,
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
        max_prior_clean_chunks: int = 5,
        resampling_forcing: Mapping[str, Any] | ResamplingForcingConfig | None = None,
    ) -> None:
        if tuple(silence.shape) != (2, 32, 263):
            raise ValueError("joint Stage1 requires native 263-step silence")
        if train.get("objective") not in {"flow_matching", "anyflow_forward_map"}:
            raise ValueError("joint Stage1 requires flow_matching or anyflow_forward_map")
        if min(latent_height, latent_width) <= 0 or latent_height % 2 or latent_width % 2:
            raise ValueError("joint latent grid must be positive and patchable")
        self.model, self.silence, self.device, self.train = model, silence, device, train
        self.latent_height, self.latent_width = latent_height, latent_width
        self.camera_translation_transform = normalize_camera_translation_transform(
            camera_translation_transform
        )
        self.video_timestep_shift = float(video_timestep_shift)
        self.audio_timestep_shift = float(audio_timestep_shift)
        self.keyframe_noise_augmentation = float(keyframe_noise_augmentation)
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
        self._uncond_prompt_embeds = uncond_prompt_embeds
        self._uncond_text_token_tags = uncond_text_token_tags
        if self.inverse_cfg_enabled:
            if train.get("objective") != "flow_matching":
                raise ValueError("inverse_cfg on joint Stage1 requires flow_matching")
            if self.inverse_cfg_scale <= 1.0:
                raise ValueError("inverse_cfg_scale must be > 1.0 when inverse_cfg is enabled")
            if self.inverse_cfg_audio_scale < 1.0:
                raise ValueError(
                    "inverse_cfg_audio_scale must be >= 1.0 when inverse_cfg is enabled"
                )
            if not (0.0 <= self.inverse_cfg_sigma_min < 1.0):
                raise ValueError("inverse_cfg_sigma_min must be in [0, 1)")
            if not (0.0 <= self.inverse_cfg_drop_text_prob < 1.0):
                raise ValueError("inverse_cfg_drop_text_prob must be in [0, 1)")
            if self.inverse_cfg_uncond_mode not in {"image_only", "cached_empty"}:
                raise ValueError("inverse_cfg_uncond_mode must be 'image_only' or 'cached_empty'")
            if self.inverse_cfg_uncond_mode == "cached_empty" and (
                self._uncond_prompt_embeds is None or self._uncond_text_token_tags is None
            ):
                raise ValueError(
                    "cached_empty inverse_cfg requires uncond_prompt_embeds "
                    "and uncond_text_token_tags"
                )
        if (
            isinstance(max_prior_clean_chunks, bool)
            or not isinstance(max_prior_clean_chunks, int)
            or max_prior_clean_chunks < 1
        ):
            raise ValueError("max_prior_clean_chunks must be a positive integer")
        self.max_prior_clean_chunks = int(max_prior_clean_chunks)
        self.window_chunks = self.max_prior_clean_chunks + 1
        rf_raw = (
            train.get("resampling_forcing") if resampling_forcing is None else resampling_forcing
        )
        self.resampling_forcing = parse_resampling_forcing_config(
            rf_raw, require_enabled=str(train.get("stage", "")) == "stage1p5"
        )
        if (
            self.resampling_forcing is not None
            and self.resampling_forcing.enabled
            and train.get("objective") != "flow_matching"
        ):
            raise ValueError("resampling_forcing requires flow_matching objective")
        self.audio_enabled = True
        self.audio_loss_weight = float(train["audio_loss_weight"])
        self.update_audio_scale = 1.0
        self.last_losses: dict[str, float] = {}
        self._layouts: OrderedDict[Any, Any] = OrderedDict()
        self._suffixes: OrderedDict[Any, H3JointSuffix] = OrderedDict()
        self._rf_doc_banks: OrderedDict[Any, H3ResamplingDocBank] = OrderedDict()

    @staticmethod
    def _broadcast(*values: Any) -> None:
        if is_sequence_parallel_enabled():
            for value in values:
                broadcast_sp_tensor(value)

    def _noise(self, shape: Any, generator: Any) -> Any:
        import torch

        value = torch.randn(
            tuple(shape), device=self.device, dtype=torch.float32, generator=generator
        )
        self._broadcast(value)
        return value

    def _inputs(self, batch: Any, generator: Any) -> JointInputs:
        import torch

        anchor = batch.anchor_latents[None].to(self.device, torch.float32)
        prompt = batch.prompt_embeds[None].to(self.device, torch.bfloat16)
        tags = batch.text_token_tags.to(self.device, torch.long)
        views = batch.camera_viewmats[None].to(self.device, torch.float32)
        intrinsics = batch.camera_K[None].to(self.device, torch.float32)
        rp = self.latent_height * self.latent_width // 4
        if views.shape[1] == 47 * rp and rp > 1:
            for value in (views, intrinsics):
                grouped = value.unflatten(1, (47, rp))
                if not torch.equal(grouped, grouped[:, :, :1].expand_as(grouped)):
                    raise ValueError("joint camera requires one camera per latent")
            views, intrinsics = views[:, ::rp], intrinsics[:, ::rp]
        if views.shape[1] != 47 or intrinsics.shape[1] != 47:
            raise ValueError("joint camera requires 47 latent cameras")
        self._broadcast(anchor, prompt, tags, views, intrinsics)
        kna = self.keyframe_noise_augmentation
        anchor = kna * anchor + (1.0 - kna) * self._noise(anchor.shape, generator)
        # Index zero is the anchor; the final three rollout latents repeat the tail camera.
        views = torch.cat((views[:, :1], views, views[:, -1:].expand(-1, 3, -1, -1)), 1)
        intrinsics = torch.cat(
            (intrinsics[:, :1], intrinsics, intrinsics[:, -1:].expand(-1, 3, -1, -1)), 1
        )
        from .event_modules import event_model_inputs

        hidden, chunk = event_model_inputs(batch=batch, device=self.device)
        return JointInputs(prompt, tags, patchify_video(anchor), views, intrinsics, hidden, chunk)

    def _audio_target(self, batch: Any) -> tuple[Any, Any]:
        import torch

        if type(batch.has_audio) is not bool:
            raise ValueError("joint batch requires explicit audio presence")
        if batch.has_audio:
            _, latent, valid = read_audio_tensors(
                dict(
                    has_audio=torch.tensor([True]),
                    audio_latents=batch.audio_latents,
                    audio_valid_fraction=batch.audio_valid_fraction,
                )
            )
        else:
            if batch.audio_latents is not None or batch.audio_valid_fraction is not None:
                raise ValueError("missing audio cannot carry recording tensors")
            latent, valid = self.silence, torch.zeros(263)
        audio = latent.to(self.device, torch.float32).permute(0, 2, 1)[None, :, :255]
        valid = valid[:255].to(self.device, torch.float32).reshape(1, 1, -1, 1)
        self._broadcast(audio, valid)
        return audio, valid

    @property
    def _routing_top_k(self) -> int | None:
        if self.resampling_forcing is not None and self.resampling_forcing.enabled:
            return self.resampling_forcing.active_routing_top_k
        return None

    def layout(self, inputs: JointInputs, chunks: int, current_only: bool) -> Any:
        event_length = 0 if inputs.event_hidden is None else inputs.event_hidden.shape[1]
        routing_top_k = self._routing_top_k
        key = (
            tuple(inputs.tags.cpu().tolist()),
            chunks,
            current_only,
            event_length,
            inputs.event_chunk,
            self.max_prior_clean_chunks,
            routing_top_k,
        )
        if key not in self._layouts:
            layout = build_joint_layout(
                key[0],
                chunks=chunks,
                current_only=current_only,
                height=self.latent_height,
                width=self.latent_width,
                max_prior_clean_chunks=self.max_prior_clean_chunks,
                history_routing_top_k=routing_top_k,
            )
            if event_length:
                from .joint_layout import with_event

                layout = with_event(layout, length=event_length, chunk=inputs.event_chunk)
            self._layouts[key] = layout.to(self.device)
            while len(self._layouts) > 16:
                self._layouts.popitem(last=False)
        self._layouts.move_to_end(key)
        return self._layouts[key]

    def _suffix(self, layout: Any) -> H3JointSuffix:
        key = id(layout)
        if key not in self._suffixes:
            self._suffixes[key] = H3JointSuffix(layout)
            while len(self._suffixes) > 16:
                self._suffixes.popitem(last=False)
        self._suffixes.move_to_end(key)
        return self._suffixes[key]

    def _forward(
        self,
        inputs: JointInputs,
        *,
        chunks: int,
        current_only: bool,
        clean: Any,
        noisy: Any,
        times: Any,
        ends: Any = None,
        attention_mask: Any = None,
    ) -> tuple[Any, Any]:
        import torch

        layout = self.layout(inputs, chunks, current_only)
        video, audio = [inputs.anchor], []
        if clean is not None:
            video.append(patchify_video(clean[0]))
            audio.append(clean[1].flatten(1, 2))
        video.append(patchify_video(noisy[0]))
        audio.append(noisy[1].flatten(1, 2))
        t, r, indices = layout.times(
            *times, **({"video_r": ends[0], "audio_r": ends[1]} if ends is not None else {})
        )
        prope_extra: dict[str, Any] = {}
        if self.camera_translation_transform != H3_CAMERA_TRANSLATION_TRANSFORM:
            prope_extra["prope_kwargs"] = {
                "camera_translation_transform": self.camera_translation_transform
            }
        vp, ap = self.model(
            hidden_states=torch.cat(video, 1),
            audio_hidden_states=torch.cat(audio, 1),
            encoder_hidden_states=inputs.prompt,
            timestep=t,
            timestep_indices=indices,
            **({"r_timestep": r} if r is not None else {}),
            attention_mask=layout.plan if attention_mask is None else attention_mask,
            packed_sequence_parallel=is_sequence_parallel_enabled(),
            fused_prope=True,
            prope_token_indices=layout.camera_indices,
            prope_frame_ids=layout.camera_frames,
            cam_viewmats=inputs.views,
            cam_K=inputs.intrinsics,
            return_dict=False,
            **layout.transformer_kwargs(),
            **prope_extra,
            **(
                {"event_hidden_states": inputs.event_hidden, "event_indices": layout.event_indices}
                if inputs.event_hidden is not None
                else {}
            ),
        )
        vp = vp[:, layout.condition_video_rows + layout.clean_video_rows :]
        ap = ap[:, layout.clean_audio_rows :]
        return (
            unpatchify_video(vp, noisy[0].shape[2], self.latent_height, self.latent_width),
            ap.reshape(1, 2, layout.noisy_audio_steps, 32),
        )

    def _forward_suffix(
        self,
        inputs: JointInputs,
        *,
        layout: Any,
        suffix: H3JointSuffix,
        run: H3JointSegmentRun,
        noisy: Any,
        times: Any,
        ends: Any,
    ) -> tuple[Any, Any]:
        import torch

        t, r, indices = layout.times(
            *times, **({"video_r": ends[0], "audio_r": ends[1]} if ends is not None else {})
        )
        suffix_indices = torch.cat(
            (indices[suffix.text_first], indices[suffix.noisy_start : suffix.noisy_stop]), dim=0
        )
        prope_extra: dict[str, Any] = {}
        if self.camera_translation_transform != H3_CAMERA_TRANSLATION_TRANSFORM:
            prope_extra["prope_kwargs"] = {
                "camera_translation_transform": self.camera_translation_transform
            }
        vp, ap = self.model(
            hidden_states=patchify_video(noisy[0]),
            audio_hidden_states=noisy[1].flatten(1, 2),
            encoder_hidden_states=inputs.prompt[:, :1],
            timestep=t,
            timestep_indices=suffix_indices,
            **({"r_timestep": r} if r is not None else {}),
            attention_mask=run,
            packed_sequence_parallel=is_sequence_parallel_enabled(),
            fused_prope=True,
            prope_token_indices=suffix.camera_indices,
            prope_frame_ids=suffix.camera_frames,
            cam_viewmats=inputs.views,
            cam_K=inputs.intrinsics,
            return_dict=False,
            position_ids=suffix.position_ids,
            token_tags=suffix.token_tags,
            video_indices=suffix.video_indices,
            audio_indices=suffix.audio_indices,
            text_indices=suffix.text_indices,
            **prope_extra,
        )
        return (
            unpatchify_video(vp, noisy[0].shape[2], self.latent_height, self.latent_width),
            ap.reshape(1, 2, layout.noisy_audio_steps, 32),
        )

    def _uncond_inputs(self, inputs: JointInputs) -> JointInputs:
        import torch

        if self.inverse_cfg_uncond_mode == "image_only":
            from .stage0p5 import slice_image_only_prompt

            uc_prompt, uc_tags = slice_image_only_prompt(inputs.prompt, inputs.tags)
        else:
            uc_prompt = self._uncond_prompt_embeds.to(
                self.device, dtype=torch.bfloat16, non_blocking=True
            )
            if uc_prompt.ndim == 2:
                uc_prompt = uc_prompt.unsqueeze(0)
            uc_tags = self._uncond_text_token_tags.to(
                self.device, dtype=torch.long, non_blocking=True
            )
        # Remove text only. In particular, retain MemoryInputs.bank and its cameras.
        return replace(inputs, prompt=uc_prompt, tags=uc_tags)

    def forward_loss(self, batch: Any, *, noise_seed: int | None) -> Any:
        import torch

        generator = (
            None
            if noise_seed is None
            else torch.Generator(device=self.device).manual_seed(noise_seed)
        )
        inputs = self._inputs(batch, generator)
        video = batch.target_latents[None].to(self.device, torch.float32)[:, :, :45]
        if video.shape[2] != 45:
            raise ValueError("joint Stage1 requires 45 target video latents")
        self._broadcast(video)
        audio, valid = self._audio_target(batch)
        clean = (video, audio)
        clean_history = clean
        rf_stats: dict[str, float] = {}
        if self.resampling_forcing is not None and self.resampling_forcing.enabled:
            clean_history, rf_stats = resample_joint_history(
                self,
                inputs,
                clean,
                cfg=self.resampling_forcing,
                doc_bank_cache=self._rf_doc_banks,
                generator=generator,
                total_chunks=9,
            )
        noise = tuple(self._noise(x.shape, generator) for x in clean)

        reuse = None
        if self.train["objective"] == "anyflow_forward_map" and joint_prefix_reuse_enabled():
            full_layout = self.layout(inputs, 9, False)
            reuse = {
                "layout": full_layout,
                "suffix": self._suffix(full_layout),
                "cache": H3JointPrefixCache(),
                "calls": 0,
            }

        def velocity(noisy, times, ends=None):
            if reuse is not None and not torch.is_grad_enabled():
                call = reuse["calls"]
                reuse["calls"] += 1
                if call == 0:
                    capture_run = H3JointSegmentRun.create(
                        reuse["layout"].plan, reuse["suffix"], reuse["cache"], "capture"
                    )
                    return self._forward(
                        inputs,
                        chunks=9,
                        current_only=False,
                        clean=clean_history,
                        noisy=noisy,
                        times=times,
                        ends=ends,
                        attention_mask=capture_run,
                    )
                if reuse["cache"].layers:
                    suffix_run = H3JointSegmentRun.create(
                        reuse["layout"].plan, reuse["suffix"], reuse["cache"], "suffix"
                    )
                    return self._forward_suffix(
                        inputs,
                        layout=reuse["layout"],
                        suffix=reuse["suffix"],
                        run=suffix_run,
                        noisy=noisy,
                        times=times,
                        ends=ends,
                    )
            elif reuse is not None:
                reuse["cache"].layers.clear()
            return self._forward(
                inputs,
                chunks=9,
                current_only=False,
                clean=clean_history,
                noisy=noisy,
                times=times,
                ends=ends,
            )

        if self.train["objective"] == "flow_matching":
            from solar.training.anyflow import apply_timestep_shift
            from solar.training.joint_flow import joint_flow_matching_loss
            from solar.training.masked_objective import masked_feature_mse

            time = torch.rand(9, generator=generator, device=self.device)
            if self.timestep_min_sigma > 0.0 or self.timestep_max_sigma < 1.0:
                time = (
                    self.timestep_min_sigma
                    + (self.timestep_max_sigma - self.timestep_min_sigma) * time
                )
            drop_flag = torch.zeros((), device=self.device, dtype=torch.int64)
            if self.inverse_cfg_enabled and self.inverse_cfg_drop_text_prob > 0.0:
                drop_flag = (
                    torch.rand((), generator=generator, device=self.device, dtype=torch.float32)
                    < self.inverse_cfg_drop_text_prob
                ).to(torch.int64)
            self._broadcast(time, drop_flag)
            repeats = torch.tensor(audio_chunk_sizes(9), device=self.device)
            times_tuple = (
                time.repeat_interleave(5).reshape(1, 1, -1, 1, 1),
                time.repeat_interleave(repeats).reshape(1, 1, -1, 1),
            )
            shifts = (self.video_timestep_shift, self.audio_timestep_shift)
            if not self.inverse_cfg_enabled:
                loss, vl, al = joint_flow_matching_loss(
                    velocity=velocity,
                    clean=clean,
                    noise=noise,
                    time=times_tuple,
                    audio_valid=valid,
                    audio_scale=self.update_audio_scale,
                    audio_weight=self.audio_loss_weight,
                    shifts=shifts,
                )
            else:
                from .stage0p5 import inverse_cfg_velocity

                sigmas = tuple(
                    apply_timestep_shift(t, shift)
                    for t, shift in zip(times_tuple, shifts, strict=True)
                )
                noisy = tuple(
                    (1.0 - s) * c + s * n for s, c, n in zip(sigmas, clean, noise, strict=True)
                )
                model_times = tuple(1.0 - s for s in sigmas)
                drop_text = bool(drop_flag.item())
                uncond_inputs = self._uncond_inputs(inputs)
                # Run stop-grad unconditional pass FIRST across every rank:
                # keeps FSDP collective counts identical, frees uncond activations
                # before grad forward, and leaves grad forward final before backward().
                with torch.no_grad():
                    uncond_vp, uncond_ap = self._forward(
                        uncond_inputs,
                        chunks=9,
                        current_only=False,
                        clean=clean_history,
                        noisy=noisy,
                        times=model_times,
                    )
                main_inputs = uncond_inputs if drop_text else inputs
                cond_vp, cond_ap = self._forward(
                    main_inputs,
                    chunks=9,
                    current_only=False,
                    clean=clean_history,
                    noisy=noisy,
                    times=model_times,
                )
                eff_vp = cond_vp.float()
                eff_ap = cond_ap.float()
                if not drop_text:
                    v_mask = sigmas[0] >= self.inverse_cfg_sigma_min
                    if bool(v_mask.any()):
                        inv_vp = inverse_cfg_velocity(
                            cond_vp, uncond_vp, scale=self.inverse_cfg_scale
                        )
                        eff_vp = torch.where(v_mask, inv_vp, eff_vp)
                    if self.inverse_cfg_audio_scale > 1.0:
                        a_mask = sigmas[1] >= self.inverse_cfg_sigma_min
                        if bool(a_mask.any()):
                            inv_ap = inverse_cfg_velocity(
                                cond_ap, uncond_ap, scale=self.inverse_cfg_audio_scale
                            )
                            eff_ap = torch.where(a_mask, inv_ap, eff_ap)
                targets = tuple(c - n for c, n in zip(clean, noise, strict=True))
                vl = (eff_vp - targets[0].float()).square().mean()
                al = masked_feature_mse(prediction=eff_ap, target=targets[1], weights=valid)
                loss = vl + self.audio_loss_weight * self.update_audio_scale * al
        else:
            from solar.training.joint_anyflow import joint_anyflow_loss

            pairs = sample_anyflow_time_pairs(
                1,
                logical_dp_rank=get_dp_rank(),
                logical_dp_world_size=get_dp_world_size(),
                diffusion_ratio=float(self.train["diffusion_ratio"]),
                consistency_ratio=float(self.train["consistency_ratio"]),
                generator=generator,
                device=self.device,
            )
            self._broadcast(*pairs)
            loss, vl, al = joint_anyflow_loss(
                velocity,
                clean,
                noise,
                pairs.t,
                pairs.r,
                pairs.is_diffusion,
                audio_valid=valid,
                audio_scale=self.update_audio_scale,
                audio_weight=self.audio_loss_weight,
                epsilon=float(self.train["finite_difference_epsilon"]),
                process_group=get_dp_group(),
            )
        self.last_losses = dict(
            video_loss=float(vl.detach()),
            audio_loss=float(al.detach()),
            has_audio=float(valid.sum() > 0),
            **rf_stats,
        )
        return loss

    def generate(self, batch: Any, *, noise_seed: int, num_inference_steps: int) -> H3JointLatents:
        import torch

        from .torch_flow import shift_sigma

        fm = self.train["objective"] == "flow_matching"
        if num_inference_steps != (30 if fm else 4):
            raise ValueError("joint Stage1 requires NFE30 for TF-FM or NFE4 for AnyFlow")
        generator = torch.Generator(device=self.device).manual_seed(noise_seed)
        inputs = self._inputs(batch, generator)
        video, audio = [], []
        with torch.no_grad():
            for chunk in range(10):
                current = (
                    self._noise((1, 24, 5, self.latent_height, self.latent_width), generator),
                    self._noise((1, 2, audio_edge(chunk + 1) - audio_edge(chunk), 32), generator),
                )
                clean = (torch.cat(video, 2), torch.cat(audio, 2)) if chunk else None
                grid = torch.linspace(1, 0, num_inference_steps + 1, device=self.device)
                shifts = (self.video_timestep_shift, self.audio_timestep_shift)
                for step in range(num_inference_steps):
                    sigmas = tuple(shift_sigma(grid[step], shift) for shift in shifts)
                    ends = tuple(shift_sigma(grid[step + 1], shift) for shift in shifts)
                    velocity = self._forward(
                        inputs,
                        chunks=chunk + 1,
                        current_only=True,
                        clean=clean,
                        noisy=current,
                        times=tuple(1 - s for s in sigmas),
                        ends=None if fm else tuple(1 - s for s in ends),
                    )
                    current = tuple(
                        x + (s - e) * v.float()
                        for x, s, e, v in zip(current, sigmas, ends, velocity, strict=True)
                    )
                if not all(bool(torch.isfinite(x).all()) for x in current):
                    raise FloatingPointError("joint Stage1 rollout is non-finite")
                video.append(current[0])
                audio.append(current[1])
        return H3JointLatents(
            torch.cat(video, 2)[:, :, :47].contiguous(),
            torch.cat(audio, 2)[:, :, :263].flatten(1, 2).contiguous(),
        )
