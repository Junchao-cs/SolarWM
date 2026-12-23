"""Teacher-forced W6 AnyFlow v1.5 with H3's native data-ward velocity."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from solar.training.anyflow import apply_timestep_shift, sample_anyflow_time_pairs

from .anyflow_loss import h3_anyflow_v15_loss
from .distributed import get_dp_group, get_dp_rank, get_dp_world_size
from .layout import build_stage1_layout, patchify_video
from .stage0p5 import H3Stage0p5Core
from .torch_layout import build_stage1_row_time_pairs
from .torch_mask import build_stage1_w6_block_mask
from .w6_attention import (
    H3W6Plan,
    H3W6PrefixCache,
    H3W6Run,
    H3W6Suffix,
    build_w6_plan,
    prefix_reuse_enabled,
    segments_enabled,
)


class H3Stage1Core(H3Stage0p5Core):
    """Evaluate detached targets before the trainable AnyFlow prediction."""

    def __init__(
        self,
        model: Any,
        silence_latents: Any,
        device: Any,
        train: Any,
        validation_silence: Any = None,
        *,
        event_enabled: bool = False,
        max_prior_clean_chunks: int = 5,
    ) -> None:
        if type(max_prior_clean_chunks) is not int or max_prior_clean_chunks not in {5, 8}:
            raise ValueError("Stage1 max_prior_clean_chunks must be 5 (W6) or 8 (W9)")
        super().__init__(model, silence_latents, device)
        self.train = train
        self.validation_silence = validation_silence
        self.event_enabled = event_enabled
        self.max_prior_clean_chunks = max_prior_clean_chunks
        self.window_chunks = max_prior_clean_chunks + 1
        self._event_layouts = OrderedDict()
        self._masks: OrderedDict[tuple[int, int, int], Any] = OrderedDict()

    def layout(self, tags: Any) -> Any:
        tag_tuple = tuple(tags.detach().cpu().tolist())
        key = (tag_tuple, self.window_chunks)
        if key not in self._layouts:
            self._layouts[key] = build_stage1_layout(
                tag_tuple,
                45,
                48,
                84,
                self.silence.shape[-1],
                window_chunks=self.window_chunks,
            ).to(self.device)
            while len(self._layouts) > 4:
                self._layouts.pop(next(iter(self._layouts)))
        return self._layouts[key]

    def _camera(self, batch: Any, layout: Any) -> tuple[Any, Any, Any]:
        import torch

        views = batch.camera_viewmats.to(self.device, torch.float32).unsqueeze(0)
        intrinsics = batch.camera_K.to(self.device, torch.float32).unsqueeze(0)
        if views.shape[1] == 47:
            return views[:, :45], intrinsics[:, :45], layout.camera_frame_ids
        if views.shape[1] != 47 * 1008:
            raise ValueError("Stage1 camera must describe the complete 47-latent artifact")
        views, intrinsics = views[:, : 45 * 1008], intrinsics[:, : 45 * 1008]
        return (
            torch.cat((views[:, :1008], views, views), dim=1),
            torch.cat((intrinsics[:, :1008], intrinsics, intrinsics), dim=1),
            None,
        )

    def forward_loss(self, batch: Any, *, noise_seed: int | None) -> Any:
        import torch

        generator = (
            None
            if noise_seed is None
            else torch.Generator(device=self.device).manual_seed(int(noise_seed))
        )
        clean = batch.target_latents.to(self.device, torch.float32).unsqueeze(0)
        anchor = batch.anchor_latents.to(self.device, torch.float32).unsqueeze(0)
        prompt = batch.prompt_embeds.to(self.device, torch.bfloat16).unsqueeze(0)
        tags = batch.text_token_tags.to(self.device, torch.long)
        self._broadcast_logical_sample(tags, clean, anchor, prompt)
        clean = clean[:, :, :45].contiguous()
        layout = self.layout(tags)
        event_hidden, event_kwargs, event_plan = None, {}, None
        if self.event_enabled:
            from .event_modules import event_model_inputs
            from .event_video import event_video_layout

            event_hidden, onset = event_model_inputs(batch=batch, device=self.device)
            length = 0 if event_hidden is None else event_hidden.shape[1]
            key = (tuple(tags.cpu().tolist()), length, onset)
            if key not in self._event_layouts:
                self._event_layouts[key] = event_video_layout(layout, length=length, onset=onset)
                while len(self._event_layouts) > 8:
                    self._event_layouts.popitem(last=False)
            layout, event_plan, event_indices = self._event_layouts[key]
            if event_hidden is not None:
                event_kwargs = dict(event_hidden_states=event_hidden, event_indices=event_indices)
        views, intrinsics, frame_ids = self._camera(batch, layout)
        self._broadcast_logical_sample(views, intrinsics)

        def noise_like(value: Any) -> Any:
            return torch.randn(
                value.shape,
                device=self.device,
                dtype=torch.float32,
                generator=generator,
            )

        anchor_noise = noise_like(anchor)
        self._broadcast_logical_sample(anchor_noise)
        anchor_t = torch.tensor(0.999, device=self.device, dtype=anchor.dtype)
        anchor_rows = patchify_video(anchor_t * anchor + (1.0 - anchor_t) * anchor_noise)
        audio_clean = self.audio_rows()
        audio_noise = noise_like(audio_clean)
        audio_t = self.shifted_timestep(generator, shift=3.0, device=self.device)
        self._broadcast_logical_sample(audio_noise, audio_t)
        audio = audio_t * audio_clean + (1.0 - audio_t) * audio_noise
        noise = noise_like(clean)
        self._broadcast_logical_sample(noise)
        pairs = sample_anyflow_time_pairs(
            1,
            logical_dp_rank=get_dp_rank(),
            logical_dp_world_size=get_dp_world_size(),
            diffusion_ratio=float(self.train["diffusion_ratio"]),
            consistency_ratio=float(self.train["consistency_ratio"]),
            generator=generator,
            device=self.device,
        )
        self._broadcast_logical_sample(*pairs)
        sigma_t = apply_timestep_shift(pairs.t, 12.0)
        sigma_r = apply_timestep_shift(pairs.r, 12.0)
        clean_rows, noise_rows = patchify_video(clean), patchify_video(noise)
        key = (layout.sequence_length, layout.rows_per_video_frame, layout.window_chunks)
        if event_plan is None and key not in self._masks:
            if segments_enabled():
                self._masks[key] = build_w6_plan(layout)
            else:
                self._masks[key] = build_stage1_w6_block_mask(
                    layout,
                    batch_size=1,
                    num_heads=None,
                    device=self.device,
                )
            while len(self._masks) > 4:
                self._masks.popitem(last=False)
        if event_plan is None:
            self._masks.move_to_end(key)
        mask = event_plan if event_plan is not None else self._masks[key]
        reuse = None
        if prefix_reuse_enabled() and isinstance(mask, H3W6Plan):
            suffix_key = ("suffix", *key)
            if suffix_key not in self._masks:
                self._masks[suffix_key] = H3W6Suffix(mask, layout)
            reuse = {"suffix": self._masks[suffix_key], "cache": H3W6PrefixCache(), "calls": 0}

        def suffix_velocity(noisy: Any, times: Any, targets: Any, indices: Any, run: Any) -> Any:
            suffix = run.suffix
            prefix = suffix.prefix_rows
            if frame_ids is None:
                suffix_views = views.index_select(1, suffix.camera_select)
                suffix_intrinsics = intrinsics.index_select(1, suffix.camera_select)
                suffix_frames = None
            else:
                suffix_views, suffix_intrinsics = views, intrinsics
                suffix_frames = frame_ids.index_select(0, suffix.camera_select)
            prediction, _ = self.model(
                hidden_states=noisy,
                audio_hidden_states=audio,
                encoder_hidden_states=prompt,
                timestep=times,
                r_timestep=targets,
                timestep_indices=indices[prefix:],
                attention_mask=run,
                fused_prope=True,
                prope_token_indices=suffix.camera_indices,
                prope_frame_ids=suffix_frames,
                cam_viewmats=suffix_views,
                cam_K=suffix_intrinsics,
                packed_sequence_parallel=self._sp_enabled(),
                return_dict=False,
                position_ids=layout.position_ids[prefix:],
                token_tags=layout.token_tags[prefix:],
                video_indices=suffix.video_indices,
                audio_indices=layout.audio_indices[:0],
                text_indices=layout.text_indices[:0],
            )
            return prediction

        def velocity(noisy: Any, video_t: Any, video_r: Any) -> Any:
            times, targets, indices = build_stage1_row_time_pairs(
                layout,
                video_t,
                video_r,
                audio_t,
                keyframe_timestep=0.999,
                device=self.device,
            )
            run_mask = mask
            if reuse is not None and not torch.is_grad_enabled():
                # Detached AnyFlow targets: the first keeps the prefix keys/values,
                # the next two evaluate only the noisy rows against them.
                call = reuse["calls"]
                reuse["calls"] += 1
                mode = "capture" if call == 0 else "suffix"
                run_mask = H3W6Run(mask, reuse["suffix"], reuse["cache"], mode)
                if mode == "suffix":
                    return suffix_velocity(noisy, times, targets, indices, run_mask)
            elif reuse is not None:
                reuse["cache"].layers.clear()
            prediction, _ = self.model(
                hidden_states=torch.cat((anchor_rows, clean_rows, noisy), dim=1),
                audio_hidden_states=audio,
                encoder_hidden_states=prompt,
                timestep=times,
                r_timestep=targets,
                timestep_indices=indices,
                attention_mask=run_mask,
                fused_prope=True,
                prope_token_indices=layout.camera_video_indices,
                prope_frame_ids=frame_ids,
                cam_viewmats=views,
                cam_K=intrinsics,
                packed_sequence_parallel=self._sp_enabled(),
                return_dict=False,
                **layout.transformer_kwargs(),
                **event_kwargs,
            )
            return prediction[:, layout.noisy_video_output_slice]

        return h3_anyflow_v15_loss(
            velocity,
            clean_rows,
            noise_rows,
            sigma_t,
            sigma_r,
            pairs.is_diffusion,
            epsilon=float(self.train["finite_difference_epsilon"]),
            shift=12.0,
            process_group=get_dp_group(),
        )

    @staticmethod
    def _sp_enabled() -> bool:
        from .distributed import is_sequence_parallel_enabled

        return is_sequence_parallel_enabled()

    def generate(self, batch: Any, *, noise_seed: int, num_inference_steps: int) -> Any:
        from .stage1_sampling import generate_stage1

        if num_inference_steps != 4 or self.validation_silence is None:
            raise ValueError("H3 Stage1 validation needs NFE4 and the encoded 170-frame silence")
        if self.event_enabled:
            from .event_video import event_rollout_camera

            batch = event_rollout_camera(batch)
        return generate_stage1(
            self.model,
            batch,
            self.validation_silence,
            device=self.device,
            seed=noise_seed,
            event_enabled=self.event_enabled,
            max_prior_clean_chunks=self.max_prior_clean_chunks,
        )
