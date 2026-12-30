"""Stage 1 Causal Forcing (Upgraded DF / Single-Chunk TF / Parallel TF) & Stage 1.5 RF."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn.functional as F

from solar.backends.solar_video.config import (
    SUPPORTED_CAUSAL_TRAINING_HISTORIES,
    SUPPORTED_STAGE1_FORCING_MODES,
)
from solar.backends.solar_video.data.contracts import PreencodedSample
from solar.backends.solar_video.data.packing import PackedSampleBatch
from solar.backends.solar_video.distributed.sp import (
    broadcast_sp_tensor,
    get_dp_rank,
    get_dp_world_size,
    get_sp_size,
    is_sequence_parallel_enabled,
)
from solar.backends.solar_video.modeling.anyflow import (
    joint_anyflow_loss,
    sample_anyflow_time_pairs,
)
from solar.backends.solar_video.modeling.flow import shift_sigma
from solar.backends.solar_video.modeling.geometry import (
    audio_chunk_sizes,
    audio_edge,
    audio_latents_for_video,
    latent_frames_to_pixel_frames,
)
from solar.backends.solar_video.modeling.layout import (
    CausalJointLayout,
    PackedCausalJointLayout,
    SegmentSpec,
    build_causal_joint_layout,
    build_packed_causal_joint_layout,
    estimate_causal_tokens,
    patchify_video,
    unpatchify_video,
)
from solar.backends.solar_video.modeling.segmented_attention import (
    CausalPrefixCache,
    CausalSegmentRun,
    CausalSuffix,
    stage1_prefix_reuse_enabled,
)

from .geometry import use_packed_grid
from .objectives import (
    joint_flow_matching_loss,
    masked_feature_mse,
    scheduled_inverse_cfg,
    unconditional_prompt,
)
from .resampling_forcing import (
    ResamplingDocBank,
    ResamplingForcingConfig,
    SampleResamplingDraw,
    draw_resampling_noise,
    parse_resampling_forcing_config,
    resample_joint_history,
    resample_packed_joint_histories,
)
from .stage0p5 import GeneratedLatents


@dataclass(frozen=True)
class CausalJointInputs:
    prompt: torch.Tensor
    tags: torch.Tensor
    anchor: torch.Tensor
    segments: SegmentSpec | None = None

    def prefix(self, count: int) -> CausalJointInputs:
        if self.segments is None or count == len(self.segments.video_ends):
            return self
        spec = self.segments.prefix(count)
        keep = sum(spec.text_lengths) if spec.text_lengths else self.tags.numel()
        return replace(self, prompt=self.prompt[:, :keep], tags=self.tags[:keep], segments=spec)


@dataclass(frozen=True)
class _PreparedCausalSample:
    inputs: CausalJointInputs
    total_chunks: int
    split_idx: int | None
    clean_part: tuple[torch.Tensor, torch.Tensor] | None
    noisy_target: tuple[torch.Tensor, torch.Tensor]
    noisy_valid: torch.Tensor
    num_noisy_chunks: int
    noisy_audio_sizes: tuple[int, ...]
    noisy_video_sizes: tuple[int, ...]
    has_supervised_audio: bool
    rf_draw: SampleResamplingDraw | None = None


class Stage1Core:
    """Causal chunkwise AV trainer supporting Upgraded DF, Single/Parallel TF, & RF."""

    def __init__(
        self,
        model: Any,
        silence_latents: torch.Tensor,
        device: Any,
        train_cfg: Mapping[str, Any],
        *,
        train_target_latents: int = 45,
        latent_channels: int = 24,
        latent_height: int = 48,
        latent_width: int = 84,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        max_prior_clean_chunks: int = 8,
        causal_training_history: str = "windowed",
        rollout_max_prior_clean_chunks: int | None = None,
        video_sink_latents: int = 0,
        audio_enabled: bool = True,
        uncond_prompt_embeds: torch.Tensor | None = None,
        uncond_text_token_tags: torch.Tensor | None = None,
        loss_reduction: str = "sample_mean",
    ) -> None:
        if train_target_latents % 5 not in (0, 2) or train_target_latents < 5:
            raise ValueError("Stage 1 / 1.5 train_target_latents must have form 5n or 5n+2")
        if loss_reduction not in {"sample_mean", "token_mean"}:
            raise ValueError(f"unsupported loss_reduction {loss_reduction!r}")
        norm_hist = str(causal_training_history).strip().lower()
        if norm_hist not in SUPPORTED_CAUSAL_TRAINING_HISTORIES:
            raise ValueError(
                f"causal_training_history must be one of "
                f"{sorted(SUPPORTED_CAUSAL_TRAINING_HISTORIES)}, got {causal_training_history!r}"
            )
        if (
            isinstance(video_sink_latents, bool)
            or not isinstance(video_sink_latents, int)
            or not (0 <= video_sink_latents <= 5)
        ):
            raise ValueError(f"video_sink_latents must lie in [0, 5], got {video_sink_latents!r}")
        if rollout_max_prior_clean_chunks is not None and (
            isinstance(rollout_max_prior_clean_chunks, bool)
            or int(rollout_max_prior_clean_chunks) < 1
        ):
            raise ValueError("rollout_max_prior_clean_chunks must be a positive integer")

        self.model = model
        self.silence = silence_latents
        self.device = device
        self.train_cfg = dict(train_cfg)
        self.whole_group_causal = bool(train_cfg.get("whole_group_causal", False))
        self.loss_reduction = str(loss_reduction)

        self.train_target_latents = int(train_target_latents)
        self.train_chunks = self.train_target_latents // 5
        self.latent_channels = int(latent_channels)
        self.latent_height = int(latent_height)
        self.latent_width = int(latent_width)
        self.patch_size = patch_size
        self.max_prior_clean_chunks = int(max_prior_clean_chunks)
        self.causal_training_history = norm_hist
        self.video_sink_latents = int(video_sink_latents)
        self._compact_rollout_enabled = (
            self.video_sink_latents > 0 or rollout_max_prior_clean_chunks is not None
        )
        self.rollout_max_prior_clean_chunks = (
            int(rollout_max_prior_clean_chunks)
            if rollout_max_prior_clean_chunks is not None
            else (5 if self.video_sink_latents > 0 else self.max_prior_clean_chunks)
        )

        self.objective = str(train_cfg.get("objective", "flow_matching"))
        self.video_timestep_shift = float(train_cfg.get("video_timestep_shift", 12.0))
        self.audio_timestep_shift = float(train_cfg.get("audio_timestep_shift", 3.0))
        self.keyframe_noise_augmentation = float(
            train_cfg.get("keyframe_noise_augmentation", 0.999)
        )
        self.timestep_min_sigma = float(train_cfg.get("timestep_min_sigma", 0.0))
        self.timestep_max_sigma = float(train_cfg.get("timestep_max_sigma", 1.0))

        self.audio_enabled = bool(audio_enabled)
        self.audio_loss_weight = float(train_cfg.get("audio_loss_weight", 0.3))
        self.audio_loss_normalization = str(
            train_cfg.get("audio_loss_normalization", "supervised_mean")
        )
        self.update_audio_scale: float = 1.0
        self.pack_audio_factor = 1.0

        inv_raw = train_cfg.get("inverse_cfg") or {}
        self.inverse_cfg_enabled = bool(inv_raw.get("enabled", False))
        self.inverse_cfg_scale = float(inv_raw.get("scale", 3.5))
        raw_audio_scale = inv_raw.get("audio_scale")
        self.inverse_cfg_audio_scale = (
            self.inverse_cfg_scale if raw_audio_scale is None else float(raw_audio_scale)
        )
        raw_schedule = inv_raw.get("schedule", "constant")
        if not isinstance(raw_schedule, str):
            raise ValueError(f"unsupported inverse CFG schedule {raw_schedule!r}")
        self.inverse_cfg_schedule = raw_schedule.strip().lower()
        if self.inverse_cfg_schedule not in {"constant", "sigma"}:
            raise ValueError(f"unsupported inverse CFG schedule {raw_schedule!r}")
        self.inverse_cfg_sigma_min = float(inv_raw.get("sigma_min", 0.15))
        self.inverse_cfg_drop_text_prob = float(inv_raw.get("drop_text_prob", 0.0))
        self.inverse_cfg_uncond_mode = str(inv_raw.get("uncond_mode", "image_only")).lower()
        self.uncond_prompt_embeds = uncond_prompt_embeds
        self.uncond_text_token_tags = uncond_text_token_tags
        if (
            self.inverse_cfg_enabled
            and self.inverse_cfg_uncond_mode == "cached_empty"
            and (self.uncond_prompt_embeds is None or self.uncond_text_token_tags is None)
        ):
            raise ValueError("cached_empty inverse_cfg requires preencoded uncond prompt cache")

        stage_name = str(train_cfg.get("stage", "stage1")).strip().lower()
        self.resampling_forcing: ResamplingForcingConfig | None = parse_resampling_forcing_config(
            train_cfg.get("resampling_forcing"),
            require_enabled=(stage_name == "stage1p5"),
        )
        raw_forcing = train_cfg.get("forcing_mode")
        self.forcing_mode = (
            "upgraded_df" if raw_forcing is None else str(raw_forcing).strip().lower()
        )
        if self.forcing_mode not in SUPPORTED_STAGE1_FORCING_MODES:
            raise ValueError(
                f"forcing_mode must be one of {sorted(SUPPORTED_STAGE1_FORCING_MODES)}, "
                f"got {self.forcing_mode!r}"
            )

        self.last_losses: dict[str, float] = {}
        self._layouts: OrderedDict[Any, CausalJointLayout] = OrderedDict()
        self._suffixes: OrderedDict[int, CausalSuffix] = OrderedDict()
        self._packed_layouts: OrderedDict[str, PackedCausalJointLayout] = OrderedDict()
        self._rf_doc_banks: OrderedDict[Any, ResamplingDocBank] = OrderedDict()

    @staticmethod
    def _broadcast(*tensors: torch.Tensor) -> None:
        if is_sequence_parallel_enabled():
            for tensor in tensors:
                broadcast_sp_tensor(tensor)

    def silence_for_steps(self, audio_steps: int) -> torch.Tensor:
        steps = int(audio_steps)
        base = self.silence.to(device=self.device, dtype=torch.float32)
        cur = int(base.shape[-1])
        if steps <= cur:
            return base[:, :, :steps].contiguous()
        return F.pad(base, (0, steps - cur), mode="replicate").contiguous()

    def _noise(self, shape: tuple[int, ...], generator: torch.Generator | None) -> torch.Tensor:
        eps = torch.randn(shape, device=self.device, dtype=torch.float32, generator=generator)
        self._broadcast(eps)
        return eps

    def _inputs(
        self, batch: PreencodedSample, generator: torch.Generator | None
    ) -> CausalJointInputs:
        prompt = batch.prompt_embeds.unsqueeze(0).to(device=self.device, dtype=torch.bfloat16)
        tags = batch.text_token_tags.to(device=self.device, dtype=torch.long)
        self._broadcast(prompt, tags)
        if batch.has_anchor:
            anchor = batch.anchor_latents.unsqueeze(0).to(device=self.device, dtype=torch.float32)
            self._broadcast(anchor)
            kna = self.keyframe_noise_augmentation
            anchor_aug = kna * anchor + (1.0 - kna) * self._noise(tuple(anchor.shape), generator)
            rows = patchify_video(anchor_aug, patch_size=self.patch_size)
        else:
            pt, ph, pw = self.patch_size
            rows = torch.empty((1, 0, self.latent_channels * pt * ph * pw), device=self.device)
        return CausalJointInputs(prompt=prompt, tags=tags, anchor=rows, segments=batch.segments)

    def _audio_target(
        self, batch: PreencodedSample, *, total_chunks: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chunks = (
            (len(batch.segments.video_ends) if batch.segments else self.train_chunks)
            if total_chunks is None
            else int(total_chunks)
        )
        target_steps = (
            batch.segments.audio_ends[chunks - 1] if batch.segments else audio_edge(chunks)
        )
        if self.audio_enabled and batch.has_audio and batch.audio_latents is not None:
            raw_lat = batch.audio_latents.to(device=self.device, dtype=torch.float32)
            cur_steps = int(raw_lat.shape[-1])
            if cur_steps < target_steps:
                raw_lat = F.pad(raw_lat, (0, target_steps - cur_steps), mode="replicate")
            raw_valid = (
                batch.audio_valid_fraction.to(device=self.device, dtype=torch.float32)
                if batch.audio_valid_fraction is not None
                else torch.ones((cur_steps,), device=self.device, dtype=torch.float32)
            )
            if int(raw_valid.numel()) < target_steps:
                raw_valid = F.pad(raw_valid, (0, target_steps - int(raw_valid.numel())), value=0.0)
        else:
            raw_lat = self.silence_for_steps(target_steps)
            raw_valid = torch.zeros((target_steps,), device=self.device, dtype=torch.float32)

        audio = raw_lat.permute(0, 2, 1)[None, :, :target_steps].contiguous()
        valid_t = raw_valid[:target_steps].reshape(1, 1, -1, 1).contiguous()
        self._broadcast(audio, valid_t)
        return audio, valid_t

    @property
    def _routing_top_k(self) -> int | None:
        if self.resampling_forcing is not None and self.resampling_forcing.enabled:
            return self.resampling_forcing.active_routing_top_k
        return None

    def effective_training_prior_chunks(self, total_chunks: int) -> int:
        if self.causal_training_history == "full":
            return max(self.max_prior_clean_chunks, int(total_chunks))
        return self.max_prior_clean_chunks

    def layout(
        self,
        inputs: CausalJointInputs,
        chunks: int,
        current_only: bool = False,
        *,
        num_clean_chunks: int | None = None,
        lower_triangular: bool = False,
        compact_rollout: bool = False,
    ) -> CausalJointLayout:
        tags_tuple = tuple(int(t) for t in inputs.tags.detach().cpu().tolist())
        if compact_rollout:
            eff_prior = self.rollout_max_prior_clean_chunks
            sink_latents = self.video_sink_latents
            compact_hist = True
        else:
            eff_prior = self.effective_training_prior_chunks(int(chunks))
            sink_latents = 0
            compact_hist = False
        key = (
            self.latent_height,
            self.latent_width,
            tags_tuple,
            inputs.segments,
            int(chunks),
            bool(current_only),
            num_clean_chunks,
            bool(lower_triangular),
            eff_prior,
            sink_latents,
            compact_hist,
            self._routing_top_k,
        )
        if key not in self._layouts:
            built = build_causal_joint_layout(
                tags_tuple,
                chunks=int(chunks),
                segments=inputs.segments,
                current_only=bool(current_only),
                num_clean_chunks=num_clean_chunks,
                lower_triangular=bool(lower_triangular),
                height=self.latent_height,
                width=self.latent_width,
                max_prior_clean_chunks=eff_prior,
                video_sink_latents=sink_latents,
                compact_clean_history=compact_hist,
                history_routing_top_k=self._routing_top_k,
                whole_group_causal=self.whole_group_causal,
                patch_size=self.patch_size,
            ).to(self.device)
            self._layouts[key] = built
            while len(self._layouts) > 32:
                self._layouts.popitem(last=False)
        self._layouts.move_to_end(key)
        return self._layouts[key]

    def packed_layout(
        self,
        specs: Sequence[
            tuple[torch.Tensor, int, int | None]
            | tuple[torch.Tensor, int, int | None, SegmentSpec | None]
        ],
        *,
        pad_to_length: int | None = None,
    ) -> PackedCausalJointLayout:
        max_c = max((int(spec[1]) for spec in specs), default=1)
        eff_prior = self.effective_training_prior_chunks(max_c)
        hasher = hashlib.blake2s()
        hasher.update(f"grid={self.latent_height}x{self.latent_width}|".encode())
        hasher.update(
            (
                f"mode={self.forcing_mode}|w={eff_prior}|"
                f"rt={self._routing_top_k}|pad={pad_to_length}|n={len(specs)}|"
            ).encode()
        )
        np_specs = []
        for item in specs:
            tags, total_chunks, split_idx = item[:3]
            segments = item[3] if len(item) == 4 else None
            tags_np = tags.detach().cpu().long().numpy()
            c_tot = int(total_chunks)
            s_val = None if split_idx is None else int(split_idx)
            hasher.update(tags_np.tobytes())
            hasher.update(f":{c_tot}:{s_val}:{segments};".encode())
            np_specs.append((tags_np, c_tot, s_val, segments))
        key = hasher.hexdigest()
        if key not in self._packed_layouts:
            built = build_packed_causal_joint_layout(
                np_specs,
                forcing_mode=self.forcing_mode,
                height=self.latent_height,
                width=self.latent_width,
                max_prior_clean_chunks=eff_prior,
                history_routing_top_k=self._routing_top_k,
                whole_group_causal=self.whole_group_causal,
                patch_size=self.patch_size,
                pad_to_length=pad_to_length,
            ).to(self.device)
            self._packed_layouts[key] = built
            while len(self._packed_layouts) > 32:
                self._packed_layouts.popitem(last=False)
        self._packed_layouts.move_to_end(key)
        return self._packed_layouts[key]

    def _forward(
        self,
        inputs: CausalJointInputs,
        *,
        chunks: int,
        current_only: bool = False,
        num_clean_chunks: int | None = None,
        lower_triangular: bool = False,
        compact_rollout: bool = False,
        clean: tuple[torch.Tensor, torch.Tensor] | None,
        noisy: tuple[torch.Tensor, torch.Tensor],
        times: tuple[Any, Any],
        ends: tuple[Any, Any] | None = None,
        attention_mask: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = inputs.prefix(chunks)
        layout = self.layout(
            inputs,
            chunks,
            current_only,
            num_clean_chunks=num_clean_chunks,
            lower_triangular=lower_triangular,
            compact_rollout=compact_rollout,
        )
        video_parts = [inputs.anchor]
        audio_parts = []
        if clean is not None:
            video_parts.append(patchify_video(clean[0], patch_size=self.patch_size))
            audio_parts.append(clean[1].flatten(1, 2))
        video_parts.append(patchify_video(noisy[0], patch_size=self.patch_size))
        audio_parts.append(noisy[1].flatten(1, 2))

        t, r, t_indices = layout.times(
            *times,
            **({"video_r": ends[0], "audio_r": ends[1]} if ends is not None else {}),
            condition_video_timestep=self.keyframe_noise_augmentation,
        )
        vp, ap = self.model(
            hidden_states=torch.cat(video_parts, dim=1),
            audio_hidden_states=torch.cat(audio_parts, dim=1),
            encoder_hidden_states=inputs.prompt,
            timestep=t,
            timestep_indices=t_indices,
            **({"r_timestep": r} if r is not None else {}),
            attention_mask=layout.plan if attention_mask is None else attention_mask,
            packed_sequence_parallel=is_sequence_parallel_enabled(),
            return_dict=False,
            **layout.transformer_kwargs(),
        )
        vp_noisy = vp[:, layout.condition_video_rows + layout.clean_video_rows :]
        ap_noisy = ap[:, layout.clean_audio_rows :]
        return (
            unpatchify_video(
                vp_noisy,
                noisy[0].shape[2],
                self.latent_height,
                self.latent_width,
                patch_size=self.patch_size,
            ),
            ap_noisy.reshape(1, 2, layout.noisy_audio_steps, 32),
        )

    def _suffix(self, layout: CausalJointLayout) -> CausalSuffix:
        key = id(layout)
        if key not in self._suffixes:
            self._suffixes[key] = CausalSuffix(layout)
            while len(self._suffixes) > 32:
                self._suffixes.popitem(last=False)
        self._suffixes.move_to_end(key)
        return self._suffixes[key]

    def _forward_suffix(
        self,
        inputs: CausalJointInputs,
        *,
        layout: CausalJointLayout,
        suffix: CausalSuffix,
        run: CausalSegmentRun,
        noisy: tuple[torch.Tensor, torch.Tensor],
        times: tuple[Any, Any],
        ends: tuple[Any, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t, r, t_indices = layout.times(
            *times,
            **({"video_r": ends[0], "audio_r": ends[1]} if ends is not None else {}),
            condition_video_timestep=self.keyframe_noise_augmentation,
        )
        suffix_t_indices = torch.cat(
            (t_indices[suffix.text_first], t_indices[suffix.noisy_start : suffix.noisy_stop]),
            dim=0,
        )
        vp, ap = self.model(
            hidden_states=patchify_video(noisy[0], patch_size=self.patch_size),
            audio_hidden_states=noisy[1].flatten(1, 2),
            encoder_hidden_states=inputs.prompt[:, :1],
            timestep=t,
            timestep_indices=suffix_t_indices,
            **({"r_timestep": r} if r is not None else {}),
            attention_mask=run,
            packed_sequence_parallel=is_sequence_parallel_enabled(),
            return_dict=False,
            position_ids=suffix.position_ids,
            token_tags=suffix.token_tags,
            video_indices=suffix.video_indices,
            audio_indices=suffix.audio_indices,
            text_indices=suffix.text_indices,
        )
        return (
            unpatchify_video(
                vp,
                noisy[0].shape[2],
                self.latent_height,
                self.latent_width,
                patch_size=self.patch_size,
            ),
            ap.reshape(1, 2, layout.noisy_audio_steps, 32),
        )

    def _forward_packed(
        self,
        *,
        video_rows: torch.Tensor,
        audio_rows: torch.Tensor,
        prompt: torch.Tensor,
        layout: PackedCausalJointLayout,
        video_ts: Sequence[Any],
        audio_ts: Sequence[Any],
        video_rs: Sequence[Any] | None = None,
        audio_rs: Sequence[Any] | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        t, r, t_indices = layout.times(
            video_ts,
            audio_ts,
            video_rs=video_rs,
            audio_rs=audio_rs,
            condition_video_timestep=self.keyframe_noise_augmentation,
        )
        vp, ap = self.model(
            hidden_states=video_rows,
            audio_hidden_states=audio_rows,
            encoder_hidden_states=prompt,
            timestep=t,
            timestep_indices=t_indices,
            **({"r_timestep": r} if r is not None else {}),
            packed_sequence_parallel=is_sequence_parallel_enabled(),
            return_dict=False,
            **layout.transformer_kwargs(),
        )
        pred_v = [
            unpatchify_video(
                vp[:, sl],
                n_frames,
                self.latent_height,
                self.latent_width,
                patch_size=self.patch_size,
            )
            for sl, n_frames in zip(
                layout.noisy_video_output_slices, layout.noisy_video_frames, strict=True
            )
        ]
        pred_a = [
            ap[:, sl].reshape(1, 2, n_steps, 32)
            for sl, n_steps in zip(
                layout.noisy_audio_output_slices, layout.noisy_audio_steps, strict=True
            )
        ]
        return pred_v, pred_a

    def _uncond_inputs(self, inputs: CausalJointInputs) -> CausalJointInputs:
        prompt, tags, segments = unconditional_prompt(
            inputs.prompt,
            inputs.tags,
            inputs.segments,
            image_only=self.inverse_cfg_uncond_mode == "image_only" and inputs.anchor.shape[1] > 0,
            empty_prompt=self.uncond_prompt_embeds,
            empty_tags=self.uncond_text_token_tags,
        )
        return replace(inputs, prompt=prompt, tags=tags, segments=segments)

    def _guided_velocity(self, cond, uncond, sigma, *, audio=False):
        return scheduled_inverse_cfg(
            cond,
            uncond,
            sigma,
            scale=self.inverse_cfg_audio_scale if audio else self.inverse_cfg_scale,
            sigma_min=self.inverse_cfg_sigma_min,
            schedule=self.inverse_cfg_schedule,
        )

    def _prepare_sample(
        self,
        batch: PreencodedSample,
        generator: torch.Generator | None,
        *,
        presampled_chunk: int | None = None,
        defer_resampling: bool = False,
    ) -> tuple[_PreparedCausalSample, dict[str, float]]:
        if batch.target_latents is None:
            raise ValueError("Stage 1 / 1.5 training requires target_latents")
        inputs = self._inputs(batch, generator)
        raw_v = batch.target_latents.unsqueeze(0).to(device=self.device, dtype=torch.float32)
        total_chunks = (
            len(batch.segments.video_ends) if batch.segments else int(raw_v.shape[2]) // 5
        )
        if total_chunks < 1:
            raise ValueError(
                f"Stage 1 / 1.5 sample {batch.sample_id!r} requires >= 5 target latents "
                f"(at least 1 causal chunk), got {raw_v.shape[2]}"
            )
        segments = batch.causal_segments(total_chunks)
        inputs = replace(inputs, segments=segments)
        if batch.segments and batch.segments.video_ends[-1] != raw_v.shape[2]:
            raise ValueError("Segment boundaries must cover the full target")
        v_edges = (
            (0, *segments.video_ends) if segments else tuple(range(0, 5 * total_chunks + 1, 5))
        )
        a_edges = (
            (0, *segments.audio_ends)
            if segments
            else tuple(audio_edge(i) for i in range(total_chunks + 1))
        )
        video = raw_v[:, :, : v_edges[-1]].contiguous()
        self._broadcast(video)
        audio, valid = self._audio_target(batch, total_chunks=total_chunks)
        rf_stats: dict[str, float] = {}
        rf_draw: SampleResamplingDraw | None = None

        if self.forcing_mode == "parallel_tf":
            clean_full = (video, audio)
            clean_history = clean_full
            if self.resampling_forcing is not None and self.resampling_forcing.enabled:
                hist_chunks = total_chunks - 1
                rf_draw = draw_resampling_noise(
                    self,
                    cfg=self.resampling_forcing,
                    num_history_chunks=hist_chunks,
                    segments=segments,
                    video_channels=int(video.shape[1]),
                    generator=generator,
                )
                if not defer_resampling:
                    clean_history, rf_stats = resample_joint_history(
                        self,
                        inputs,
                        clean_full,
                        cfg=self.resampling_forcing,
                        doc_bank_cache=self._rf_doc_banks,
                        num_history_chunks=hist_chunks,
                        pre_drawn=rf_draw,
                    )
            has_aud = bool(valid.sum().item() > 0.0)
            return (
                _PreparedCausalSample(
                    inputs=inputs,
                    total_chunks=total_chunks,
                    split_idx=None,
                    clean_part=clean_history,
                    noisy_target=clean_full,
                    noisy_valid=valid,
                    num_noisy_chunks=total_chunks,
                    noisy_audio_sizes=segments.audio_sizes
                    if segments
                    else audio_chunk_sizes(total_chunks),
                    noisy_video_sizes=segments.video_sizes if segments else (5,) * total_chunks,
                    has_supervised_audio=has_aud,
                    rf_draw=rf_draw,
                ),
                rf_stats,
            )

        if presampled_chunk is not None:
            split_idx = int(presampled_chunk)
            if not (0 <= split_idx < total_chunks):
                raise ValueError(
                    f"presampled_chunk={split_idx} out of range for total_chunks={total_chunks}"
                )
        else:
            split_t = torch.randint(
                0, total_chunks, (), generator=generator, device=self.device, dtype=torch.long
            )
            self._broadcast(split_t)
            split_idx = int(split_t.item())

        # DF supervises the suffix. SCTF uses only the sampled target and its history.
        end = split_idx + 1 if self.forcing_mode == "single_chunk_tf" else total_chunks
        inputs = inputs.prefix(end)
        v0, v1 = v_edges[split_idx], v_edges[end]
        a0, a1 = a_edges[split_idx], a_edges[end]
        num_noisy = end - split_idx
        a_sizes = tuple(a_edges[k + 1] - a_edges[k] for k in range(split_idx, end))
        v_sizes = tuple(v_edges[k + 1] - v_edges[k] for k in range(split_idx, end))

        clean_part = (
            (video[:, :, :v0].contiguous(), audio[:, :, :a0].contiguous())
            if split_idx > 0
            else None
        )
        if self.resampling_forcing is not None and self.resampling_forcing.enabled:
            rf_draw = draw_resampling_noise(
                self,
                cfg=self.resampling_forcing,
                num_history_chunks=split_idx,
                segments=inputs.segments,
                video_channels=int(video.shape[1]),
                generator=generator,
            )
            if not defer_resampling:
                cleaned, rf_stats = resample_packed_joint_histories(
                    self,
                    [(inputs, clean_part, rf_draw)],
                    cfg=self.resampling_forcing,
                    doc_bank_cache=self._rf_doc_banks,
                )
                clean_part = cleaned[0]

        noisy_target = (video[:, :, v0:v1].contiguous(), audio[:, :, a0:a1].contiguous())
        noisy_valid = valid[:, :, a0:a1].contiguous()
        has_aud = bool(noisy_valid.sum().item() > 0.0)
        return (
            _PreparedCausalSample(
                inputs=inputs,
                total_chunks=total_chunks,
                split_idx=split_idx,
                clean_part=clean_part,
                noisy_target=noisy_target,
                noisy_valid=noisy_valid,
                num_noisy_chunks=num_noisy,
                noisy_audio_sizes=a_sizes,
                noisy_video_sizes=v_sizes,
                has_supervised_audio=has_aud,
                rf_draw=rf_draw,
            ),
            rf_stats,
        )

    def _pack_sample_rows(
        self,
        prep: _PreparedCausalSample,
        noisy_pair: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v_parts = [prep.inputs.anchor]
        a_parts: list[torch.Tensor] = []
        if prep.clean_part is not None:
            v_parts.append(patchify_video(prep.clean_part[0], patch_size=self.patch_size))
            a_parts.append(prep.clean_part[1].flatten(1, 2))
        v_parts.append(patchify_video(noisy_pair[0], patch_size=self.patch_size))
        a_parts.append(noisy_pair[1].flatten(1, 2))
        return torch.cat(v_parts, dim=1), torch.cat(a_parts, dim=1)

    @use_packed_grid
    def forward_packed_loss(
        self,
        batch: PackedSampleBatch | Sequence[PreencodedSample],
        *,
        noise_seed: int | None = None,
        sample_noise_seeds: Sequence[int] | None = None,
        presampled_chunks: Sequence[int | None] | None = None,
        pad_to_tokens: int | None = None,
        loss_reduction: str | None = None,
    ) -> torch.Tensor:
        """Compute Stage 1 causal loss over a packed multi-video variable-length batch."""

        if isinstance(batch, PackedSampleBatch):
            samples = batch.samples
            resolved_pad = batch.pad_to_tokens if pad_to_tokens is None else pad_to_tokens
            resolved_chunks = (
                batch.sampled_chunks if presampled_chunks is None else tuple(presampled_chunks)
            )
        else:
            samples = tuple(batch)
            resolved_pad = pad_to_tokens
            resolved_chunks = () if presampled_chunks is None else tuple(presampled_chunks)

        if sample_noise_seeds is not None and len(sample_noise_seeds) != len(samples):
            raise ValueError("sample_noise_seeds length must match number of packed samples")
        if resolved_chunks and len(resolved_chunks) != len(samples):
            raise ValueError("presampled_chunks length must match number of packed samples")

        reduction = self.loss_reduction if loss_reduction is None else str(loss_reduction)
        if reduction not in {"sample_mean", "token_mean"}:
            raise ValueError(f"unsupported loss_reduction {reduction!r}")

        shared_gen = (
            None
            if (noise_seed is None or sample_noise_seeds is not None)
            else torch.Generator(device=self.device).manual_seed(int(noise_seed))
        )

        shifts = (self.video_timestep_shift, self.audio_timestep_shift)
        a_scale = 1.0 if self.audio_loss_normalization == "sample_mean" else self.update_audio_scale
        eff_audio_weight = self.audio_loss_weight if self.audio_enabled else 0.0
        rp = (self.latent_height // self.patch_size[1]) * (self.latent_width // self.patch_size[2])

        use_rf = self.resampling_forcing is not None and self.resampling_forcing.enabled
        preps: list[_PreparedCausalSample] = []
        noises: list[tuple[torch.Tensor, torch.Tensor]] = []
        gens: list[torch.Generator | None] = []
        for idx, sample in enumerate(samples):
            gen = (
                torch.Generator(device=self.device).manual_seed(int(sample_noise_seeds[idx]))
                if sample_noise_seeds is not None
                else shared_gen
            )
            gens.append(gen)
            pre_chk = resolved_chunks[idx] if resolved_chunks else None
            prep, _rf = self._prepare_sample(
                sample, gen, presampled_chunk=pre_chk, defer_resampling=use_rf
            )
            eps = (
                self._noise(tuple(prep.noisy_target[0].shape), gen),
                self._noise(tuple(prep.noisy_target[1].shape), gen),
            )
            preps.append(prep)
            noises.append(eps)

        packed_rf_stats: dict[str, float] = {}
        if use_rf:
            assert self.resampling_forcing is not None
            rf_items = [
                (
                    p.inputs,
                    p.clean_part,
                    p.rf_draw
                    if p.rf_draw is not None
                    else SampleResamplingDraw(prob_accepted=False, num_history_chunks=0),
                )
                for p in preps
            ]
            cleaned_parts, packed_rf_stats = resample_packed_joint_histories(
                self,
                rf_items,
                cfg=self.resampling_forcing,
                doc_bank_cache=self._rf_doc_banks,
            )
            preps = [replace(p, clean_part=cp) for p, cp in zip(preps, cleaned_parts, strict=True)]

        num_samples = len(samples)

        if self.objective == "flow_matching":
            video_row_parts: list[torch.Tensor] = []
            audio_row_parts: list[torch.Tensor] = []
            sigmas_list: list[tuple[torch.Tensor, torch.Tensor]] = []
            model_v_ts: list[torch.Tensor] = []
            model_a_ts: list[torch.Tensor] = []
            drop_flags: list[bool] = []
            uc_inputs_list: list[CausalJointInputs] = []

            for idx, (prep, eps) in enumerate(zip(preps, noises, strict=True)):
                gen = gens[idx]
                base_u = torch.rand(
                    prep.num_noisy_chunks,
                    generator=gen,
                    device=self.device,
                    dtype=torch.float32,
                )
                if self.timestep_min_sigma > 0.0 or self.timestep_max_sigma < 1.0:
                    base_u = (
                        self.timestep_min_sigma
                        + (self.timestep_max_sigma - self.timestep_min_sigma) * base_u
                    )
                drop_flag = torch.zeros((), device=self.device, dtype=torch.int64)
                if self.inverse_cfg_enabled and self.inverse_cfg_drop_text_prob > 0.0:
                    drop_flag = (
                        torch.rand((), generator=gen, device=self.device, dtype=torch.float32)
                        < self.inverse_cfg_drop_text_prob
                    ).to(torch.int64)
                self._broadcast(base_u, drop_flag)

                repeats = torch.tensor(prep.noisy_audio_sizes, device=self.device, dtype=torch.long)
                base_sigmas = (
                    base_u.repeat_interleave(
                        torch.tensor(prep.noisy_video_sizes, device=self.device)
                    ).reshape(1, 1, -1, 1, 1),
                    base_u.repeat_interleave(repeats).reshape(1, 1, -1, 1),
                )
                sigs = tuple(
                    shift_sigma(s.float(), sh) for s, sh in zip(base_sigmas, shifts, strict=True)
                )
                noisy_pair = (
                    (1.0 - sigs[0]) * prep.noisy_target[0] + sigs[0] * eps[0],
                    (1.0 - sigs[1]) * prep.noisy_target[1] + sigs[1] * eps[1],
                )
                v_rows, a_rows = self._pack_sample_rows(prep, noisy_pair)
                video_row_parts.append(v_rows)
                audio_row_parts.append(a_rows)
                sigmas_list.append(sigs)
                model_v_ts.append((1.0 - sigs[0]).reshape(-1))
                model_a_ts.append((1.0 - sigs[1]).reshape(-1))
                drop_flags.append(bool(drop_flag.item()))
                if self.inverse_cfg_enabled:
                    uc_inputs_list.append(self._uncond_inputs(prep.inputs))

            packed_rf_stats["dropped_prompts"] = float(sum(drop_flags))
            packed_v_rows = torch.cat(video_row_parts, dim=1)
            packed_a_rows = torch.cat(audio_row_parts, dim=1)

            uc_vp_list: list[torch.Tensor] | None = None
            uc_ap_list: list[torch.Tensor] | None = None
            if self.inverse_cfg_enabled:
                uc_specs = [
                    (
                        uc_inputs_list[i].tags,
                        preps[i].total_chunks,
                        preps[i].split_idx,
                        uc_inputs_list[i].segments,
                    )
                    for i in range(num_samples)
                ]
                uc_active = sum(
                    estimate_causal_tokens(
                        int(uc_t.numel()),
                        c_tot,
                        self.latent_height,
                        self.latent_width,
                        forcing_mode=self.forcing_mode,
                        sampled_chunk=(s_idx if self.forcing_mode == "single_chunk_tf" else None),
                        segments=spec,
                        patch_size=self.patch_size,
                    )
                    for uc_t, c_tot, s_idx, spec in uc_specs
                )
                uc_pad = max(int(resolved_pad), uc_active) if resolved_pad is not None else None
                uc_layout = self.packed_layout(uc_specs, pad_to_length=uc_pad)
                with torch.no_grad():
                    uc_vp_list, uc_ap_list = self._forward_packed(
                        video_rows=packed_v_rows,
                        audio_rows=packed_a_rows,
                        prompt=torch.cat([u.prompt for u in uc_inputs_list], dim=1),
                        layout=uc_layout,
                        video_ts=model_v_ts,
                        audio_ts=model_a_ts,
                    )

            main_inputs = [
                uc_inputs_list[i] if self.inverse_cfg_enabled and drop_flags[i] else prep.inputs
                for i, prep in enumerate(preps)
            ]
            main_prompts = [inp.prompt for inp in main_inputs]
            main_specs = [
                (inp.tags, prep.total_chunks, prep.split_idx, inp.segments)
                for inp, prep in zip(main_inputs, preps, strict=True)
            ]
            main_active = sum(
                estimate_causal_tokens(
                    int(t.numel()),
                    c_tot,
                    self.latent_height,
                    self.latent_width,
                    forcing_mode=self.forcing_mode,
                    sampled_chunk=(s_idx if self.forcing_mode == "single_chunk_tf" else None),
                    segments=spec,
                    patch_size=self.patch_size,
                )
                for t, c_tot, s_idx, spec in main_specs
            )
            main_pad = max(int(resolved_pad), main_active) if resolved_pad is not None else None
            main_layout = self.packed_layout(main_specs, pad_to_length=main_pad)

            cond_vp_list, cond_ap_list = self._forward_packed(
                video_rows=packed_v_rows,
                audio_rows=packed_a_rows,
                prompt=torch.cat(main_prompts, dim=1),
                layout=main_layout,
                video_ts=model_v_ts,
                audio_ts=model_a_ts,
            )

            v_losses: list[torch.Tensor] = []
            sup_v_tokens: list[int] = []
            sup_a_losses: list[torch.Tensor] = []

            for i in range(num_samples):
                eff_vp = cond_vp_list[i].float()
                eff_ap = cond_ap_list[i].float()
                sigs = sigmas_list[i]
                if self.inverse_cfg_enabled and not drop_flags[i]:
                    assert uc_vp_list is not None and uc_ap_list is not None
                    eff_vp = self._guided_velocity(eff_vp, uc_vp_list[i], sigs[0])
                    if self.audio_enabled:
                        eff_ap = self._guided_velocity(eff_ap, uc_ap_list[i], sigs[1], audio=True)

                t_v = preps[i].noisy_target[0].float() - noises[i][0].float()
                t_a = preps[i].noisy_target[1].float() - noises[i][1].float()
                v_losses.append((eff_vp - t_v).square().mean())
                sup_v_tokens.append(preps[i].noisy_target[0].shape[2] * rp)
                if self.audio_enabled and preps[i].has_supervised_audio:
                    sup_a_losses.append(
                        masked_feature_mse(
                            prediction=eff_ap,
                            target=t_a,
                            weights=preps[i].noisy_valid,
                        )
                    )
        else:
            # Objective: anyflow_forward_map
            epsilon = float(self.train_cfg.get("finite_difference_epsilon", 5.0))
            diff_ratio = float(self.train_cfg.get("diffusion_ratio", 0.5))
            cons_ratio = float(self.train_cfg.get("consistency_ratio", 0.25))

            t_scalars: list[float] = []
            r_scalars: list[float] = []
            is_diff_flags: list[bool] = []
            sig_ts: list[tuple[torch.Tensor, torch.Tensor]] = []
            sig_rs: list[tuple[torch.Tensor, torch.Tensor]] = []
            noisy_t_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
            inst_vels: list[tuple[torch.Tensor, torch.Tensor]] = []

            for idx, (prep, eps) in enumerate(zip(preps, noises, strict=True)):
                gen = gens[idx]
                dp_r = (
                    get_dp_rank()
                    if sample_noise_seeds is not None
                    else (get_dp_rank() * num_samples + idx)
                )
                dp_w = (
                    get_dp_world_size()
                    if sample_noise_seeds is not None
                    else (get_dp_world_size() * num_samples)
                )
                pairs = sample_anyflow_time_pairs(
                    1,
                    logical_dp_rank=dp_r,
                    logical_dp_world_size=dp_w,
                    diffusion_ratio=diff_ratio,
                    consistency_ratio=cons_ratio,
                    generator=gen,
                    device=self.device,
                )
                self._broadcast(pairs.t, pairs.r, pairs.is_diffusion, pairs.is_consistency)
                ts = float(pairs.t.reshape(-1)[0].item())
                rs = float(pairs.r.reshape(-1)[0].item())
                df = bool(pairs.is_diffusion.reshape(-1)[0].item())
                st = tuple(
                    shift_sigma(torch.tensor(ts, device=self.device, dtype=torch.float32), s)
                    for s in shifts
                )
                sr = tuple(
                    shift_sigma(torch.tensor(rs, device=self.device, dtype=torch.float32), s)
                    for s in shifts
                )
                nt = (
                    (1.0 - st[0]) * prep.noisy_target[0] + st[0] * eps[0],
                    (1.0 - st[1]) * prep.noisy_target[1] + st[1] * eps[1],
                )
                iv = (
                    prep.noisy_target[0].float() - eps[0].float(),
                    prep.noisy_target[1].float() - eps[1].float(),
                )
                t_scalars.append(ts)
                r_scalars.append(rs)
                is_diff_flags.append(df)
                sig_ts.append(st)
                sig_rs.append(sr)
                noisy_t_pairs.append(nt)
                inst_vels.append(iv)

            main_specs = [
                (
                    preps[i].inputs.tags,
                    preps[i].total_chunks,
                    preps[i].split_idx,
                    preps[i].inputs.segments,
                )
                for i in range(num_samples)
            ]
            main_active = sum(
                estimate_causal_tokens(
                    int(t.numel()),
                    c_tot,
                    self.latent_height,
                    self.latent_width,
                    forcing_mode=self.forcing_mode,
                    sampled_chunk=(s_idx if self.forcing_mode == "single_chunk_tf" else None),
                    segments=spec,
                    patch_size=self.patch_size,
                )
                for t, c_tot, s_idx, spec in main_specs
            )
            main_pad = max(int(resolved_pad), main_active) if resolved_pad is not None else None
            main_layout = self.packed_layout(main_specs, pad_to_length=main_pad)
            packed_prompt = torch.cat([p.inputs.prompt for p in preps], dim=1)

            def _run_anyflow_pack(
                pairs_list: Sequence[tuple[torch.Tensor, torch.Tensor]],
                vt_list: Sequence[torch.Tensor],
                at_list: Sequence[torch.Tensor],
                vr_list: Sequence[torch.Tensor],
                ar_list: Sequence[torch.Tensor],
            ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
                vr_parts = []
                ar_parts = []
                for p, npair in zip(preps, pairs_list, strict=True):
                    vr, ar = self._pack_sample_rows(p, npair)
                    vr_parts.append(vr)
                    ar_parts.append(ar)
                return self._forward_packed(
                    video_rows=torch.cat(vr_parts, dim=1),
                    audio_rows=torch.cat(ar_parts, dim=1),
                    prompt=packed_prompt,
                    layout=main_layout,
                    video_ts=vt_list,
                    audio_ts=at_list,
                    video_rs=vr_list,
                    audio_rs=ar_list,
                )

            m_vt = [1.0 - st[0] for st in sig_ts]
            m_at = [1.0 - st[1] for st in sig_ts]
            m_vr = [1.0 - sr[0] for sr in sig_rs]
            m_ar = [1.0 - sr[1] for sr in sig_rs]

            need_jvp = [
                (not is_diff_flags[i]) and abs(t_scalars[i] - r_scalars[i]) >= 1e-6
                for i in range(num_samples)
            ]
            targets_list: list[tuple[torch.Tensor, torch.Tensor]] = list(inst_vels)

            if any(need_jvp):
                with torch.no_grad():
                    vc_v, vc_a = _run_anyflow_pack(noisy_t_pairs, m_vt, m_at, m_vr, m_ar)
                    xp_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
                    xm_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
                    vp_ts: list[torch.Tensor] = []
                    ap_ts: list[torch.Tensor] = []
                    vm_ts: list[torch.Tensor] = []
                    am_ts: list[torch.Tensor] = []
                    spans_actual: list[float] = []

                    for i in range(num_samples):
                        if not need_jvp[i]:
                            xp_pairs.append(noisy_t_pairs[i])
                            xm_pairs.append(noisy_t_pairs[i])
                            vp_ts.append(m_vt[i])
                            ap_ts.append(m_at[i])
                            vm_ts.append(m_vt[i])
                            am_ts.append(m_at[i])
                            spans_actual.append(1.0)
                            continue
                        ts, rs = t_scalars[i], r_scalars[i]
                        dt = min(1.0 / max(epsilon * 100.0, 20.0), 0.5 * (ts - rs))
                        t_plus = min(1.0, ts + dt)
                        t_minus = max(rs, ts - dt)
                        spans_actual.append(max(t_plus - t_minus, 1e-5))
                        sp = tuple(
                            shift_sigma(
                                torch.tensor(t_plus, device=self.device, dtype=torch.float32), s
                            )
                            for s in shifts
                        )
                        sm = tuple(
                            shift_sigma(
                                torch.tensor(t_minus, device=self.device, dtype=torch.float32), s
                            )
                            for s in shifts
                        )
                        vc_pair = (vc_v[i], vc_a[i])
                        xp_pairs.append(
                            tuple(
                                xt + (spi - sti) * (-vci.float())
                                for xt, spi, sti, vci in zip(
                                    noisy_t_pairs[i], sp, sig_ts[i], vc_pair, strict=True
                                )
                            )
                        )
                        xm_pairs.append(
                            tuple(
                                xt + (smi - sti) * (-vci.float())
                                for xt, smi, sti, vci in zip(
                                    noisy_t_pairs[i], sm, sig_ts[i], vc_pair, strict=True
                                )
                            )
                        )
                        vp_ts.append(1.0 - sp[0])
                        ap_ts.append(1.0 - sp[1])
                        vm_ts.append(1.0 - sm[0])
                        am_ts.append(1.0 - sm[1])

                    up_v, up_a = _run_anyflow_pack(xp_pairs, vp_ts, ap_ts, m_vr, m_ar)
                    um_v, um_a = _run_anyflow_pack(xm_pairs, vm_ts, am_ts, m_vr, m_ar)

                    for i in range(num_samples):
                        if need_jvp[i]:
                            vc_pair = (vc_v[i], vc_a[i])
                            up_pair = (up_v[i], up_a[i])
                            um_pair = (um_v[i], um_a[i])
                            targets_list[i] = tuple(
                                (
                                    vci.float()
                                    - (sti - sri) * (upi.float() - umi.float()) / spans_actual[i]
                                ).detach()
                                for vci, sti, sri, upi, umi in zip(
                                    vc_pair, sig_ts[i], sig_rs[i], up_pair, um_pair, strict=True
                                )
                            )

            pred_v_list, pred_a_list = _run_anyflow_pack(noisy_t_pairs, m_vt, m_at, m_vr, m_ar)
            v_losses = []
            sup_v_tokens = []
            sup_a_losses = []
            for i in range(num_samples):
                err_v = (pred_v_list[i].float() - targets_list[i][0].float()).square()
                w_v = 1.0 / (err_v.detach().mean() + 1e-3)
                v_losses.append((w_v * err_v).mean())
                sup_v_tokens.append(preps[i].noisy_target[0].shape[2] * rp)
                if self.audio_enabled and preps[i].has_supervised_audio:
                    sup_a_losses.append(
                        masked_feature_mse(
                            prediction=pred_a_list[i].float(),
                            target=targets_list[i][1].float(),
                            weights=preps[i].noisy_valid,
                        )
                    )

        if reduction == "token_mean":
            tot_sup_v = float(max(sum(sup_v_tokens), 1))
            video_loss = sum(
                vl * (float(nt) / tot_sup_v) for vl, nt in zip(v_losses, sup_v_tokens, strict=True)
            )
        else:
            video_loss = sum(v_losses) / float(num_samples)

        active_toks = main_layout.active_tokens
        padded_toks = main_layout.padded_tokens
        util = float(active_toks) / float(max(padded_toks, 1))
        total_sup_chunks = sum(p.num_noisy_chunks for p in preps)

        if not self.audio_enabled or not sup_a_losses:
            self.last_losses = {
                "video_loss": float(video_loss.detach().item()),
                "audio_loss": 0.0,
                "has_audio": 0.0,
                "supervised_chunks": float(total_sup_chunks),
                "supervised_video_tokens": float(sum(sup_v_tokens)),
                "packed_samples": float(num_samples),
                "packed_active_tokens": float(active_toks),
                "packed_padded_tokens": float(padded_toks),
                "packing_utilization": util,
                **packed_rf_stats,
            }
            return video_loss

        pack_audio_sample_mean = sum(sup_a_losses) / float(num_samples)
        sup_audio_mean = sum(sup_a_losses) / float(len(sup_a_losses))
        total = (
            video_loss
            + eff_audio_weight * a_scale * self.pack_audio_factor * pack_audio_sample_mean
        )
        self.last_losses = {
            "video_loss": float(video_loss.detach().item()),
            "audio_loss": float(sup_audio_mean.detach().item()),
            "has_audio": float(len(sup_a_losses)) / float(num_samples),
            "supervised_chunks": float(total_sup_chunks),
            "supervised_video_tokens": float(sum(sup_v_tokens)),
            "packed_samples": float(num_samples),
            "packed_active_tokens": float(active_toks),
            "packed_padded_tokens": float(padded_toks),
            "packing_utilization": util,
            **packed_rf_stats,
        }
        return total

    def forward_loss(
        self,
        batch: PreencodedSample | PackedSampleBatch | Sequence[PreencodedSample],
        *,
        noise_seed: int | None = None,
        presampled_chunk: int | None = None,
    ) -> torch.Tensor:
        if isinstance(batch, PackedSampleBatch) or (
            isinstance(batch, Sequence) and not isinstance(batch, PreencodedSample)
        ):
            return self.forward_packed_loss(batch, noise_seed=noise_seed)

        generator = (
            None
            if noise_seed is None
            else torch.Generator(device=self.device).manual_seed(int(noise_seed))
        )
        prep, rf_stats = self._prepare_sample(batch, generator, presampled_chunk=presampled_chunk)
        noise = (
            self._noise(tuple(prep.noisy_target[0].shape), generator),
            self._noise(tuple(prep.noisy_target[1].shape), generator),
        )
        shifts = (self.video_timestep_shift, self.audio_timestep_shift)
        a_scale = 1.0 if self.audio_loss_normalization == "sample_mean" else self.update_audio_scale
        eff_audio_weight = self.audio_loss_weight if self.audio_enabled else 0.0

        if self.forcing_mode == "parallel_tf":
            active_chunks = prep.total_chunks
            num_clean_chunks = None
            lower_tri = False
        elif self.forcing_mode == "single_chunk_tf":
            assert prep.split_idx is not None
            active_chunks = prep.split_idx + 1
            num_clean_chunks = prep.split_idx
            lower_tri = True
        else:
            assert prep.split_idx is not None
            active_chunks = prep.total_chunks
            num_clean_chunks = prep.split_idx
            lower_tri = True

        reuse_ctx: dict[str, Any] | None = None
        if (
            self.objective == "anyflow_forward_map"
            and prep.inputs.segments is None
            and stage1_prefix_reuse_enabled()
        ):
            full_layout = self.layout(
                prep.inputs,
                active_chunks,
                False,
                num_clean_chunks=num_clean_chunks,
                lower_triangular=lower_tri,
            )
            if not full_layout.plan.routed_history and full_layout.plan.cache is None:
                suffix = self._suffix(full_layout)
                if suffix.suffix_rows >= get_sp_size():
                    reuse_ctx = {
                        "layout": full_layout,
                        "suffix": suffix,
                        "cache": CausalPrefixCache(),
                        "calls": 0,
                    }

        def _vel_fn(
            inp: CausalJointInputs,
            noisy_pair: tuple[torch.Tensor, torch.Tensor],
            m_times: tuple[Any, Any],
            m_ends: tuple[Any, Any] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if reuse_ctx is not None and inp is prep.inputs and not torch.is_grad_enabled():
                call_idx = int(reuse_ctx["calls"])
                reuse_ctx["calls"] = call_idx + 1
                if call_idx == 0:
                    capture_run = CausalSegmentRun.create(
                        reuse_ctx["layout"].plan,
                        reuse_ctx["suffix"],
                        reuse_ctx["cache"],
                        "capture",
                    )
                    return self._forward(
                        inp,
                        chunks=active_chunks,
                        current_only=False,
                        num_clean_chunks=num_clean_chunks,
                        lower_triangular=lower_tri,
                        clean=prep.clean_part,
                        noisy=noisy_pair,
                        times=m_times,
                        ends=m_ends,
                        attention_mask=capture_run,
                    )
                if reuse_ctx["cache"].layers:
                    suffix_run = CausalSegmentRun.create(
                        reuse_ctx["layout"].plan,
                        reuse_ctx["suffix"],
                        reuse_ctx["cache"],
                        "suffix",
                    )
                    return self._forward_suffix(
                        inp,
                        layout=reuse_ctx["layout"],
                        suffix=reuse_ctx["suffix"],
                        run=suffix_run,
                        noisy=noisy_pair,
                        times=m_times,
                        ends=m_ends,
                    )
            elif reuse_ctx is not None:
                reuse_ctx["cache"].clear()
            return self._forward(
                inp,
                chunks=active_chunks,
                current_only=False,
                num_clean_chunks=num_clean_chunks,
                lower_triangular=lower_tri,
                clean=prep.clean_part,
                noisy=noisy_pair,
                times=m_times,
                ends=m_ends,
            )

        if self.objective == "flow_matching":
            base_u = torch.rand(
                prep.num_noisy_chunks,
                generator=generator,
                device=self.device,
                dtype=torch.float32,
            )
            if self.timestep_min_sigma > 0.0 or self.timestep_max_sigma < 1.0:
                base_u = (
                    self.timestep_min_sigma
                    + (self.timestep_max_sigma - self.timestep_min_sigma) * base_u
                )
            drop_flag = torch.zeros((), device=self.device, dtype=torch.int64)
            if self.inverse_cfg_enabled and self.inverse_cfg_drop_text_prob > 0.0:
                drop_flag = (
                    torch.rand((), generator=generator, device=self.device, dtype=torch.float32)
                    < self.inverse_cfg_drop_text_prob
                ).to(torch.int64)
            self._broadcast(base_u, drop_flag)

            repeats = torch.tensor(prep.noisy_audio_sizes, device=self.device, dtype=torch.long)
            base_sigmas = (
                base_u.repeat_interleave(
                    torch.tensor(prep.noisy_video_sizes, device=self.device)
                ).reshape(1, 1, -1, 1, 1),
                base_u.repeat_interleave(repeats).reshape(1, 1, -1, 1),
            )

            if not self.inverse_cfg_enabled:
                loss, vl, al = joint_flow_matching_loss(
                    velocity_fn=lambda noisy, m_times: _vel_fn(prep.inputs, noisy, m_times),
                    clean=prep.noisy_target,
                    noise=noise,
                    base_sigmas=base_sigmas,
                    audio_valid=prep.noisy_valid,
                    audio_scale=a_scale,
                    audio_weight=eff_audio_weight,
                    shifts=shifts,
                )
            else:
                sigmas = tuple(
                    shift_sigma(s.float(), shift)
                    for s, shift in zip(base_sigmas, shifts, strict=True)
                )
                noisy = tuple(
                    (1.0 - s) * c + s * n
                    for s, c, n in zip(sigmas, prep.noisy_target, noise, strict=True)
                )
                model_times = tuple(1.0 - s for s in sigmas)
                drop_text = bool(drop_flag.item())
                uncond_inputs = self._uncond_inputs(prep.inputs)
                with torch.no_grad():
                    uc_vp, uc_ap = _vel_fn(uncond_inputs, noisy, model_times)
                main_inputs = uncond_inputs if drop_text else prep.inputs
                cond_vp, cond_ap = _vel_fn(main_inputs, noisy, model_times)
                eff_vp = cond_vp.float()
                eff_ap = cond_ap.float()
                if not drop_text:
                    eff_vp = self._guided_velocity(eff_vp, uc_vp, sigmas[0])
                    if self.audio_enabled:
                        eff_ap = self._guided_velocity(eff_ap, uc_ap, sigmas[1], audio=True)
                targets = tuple(
                    c.float() - n.float() for c, n in zip(prep.noisy_target, noise, strict=True)
                )
                vl = (eff_vp - targets[0]).square().mean()
                al = masked_feature_mse(
                    prediction=eff_ap, target=targets[1], weights=prep.noisy_valid
                )
                loss = vl + eff_audio_weight * a_scale * al
        else:
            pairs = sample_anyflow_time_pairs(
                1,
                logical_dp_rank=get_dp_rank(),
                logical_dp_world_size=get_dp_world_size(),
                diffusion_ratio=float(self.train_cfg.get("diffusion_ratio", 0.5)),
                consistency_ratio=float(self.train_cfg.get("consistency_ratio", 0.25)),
                generator=generator,
                device=self.device,
            )
            self._broadcast(pairs.t, pairs.r, pairs.is_diffusion, pairs.is_consistency)
            try:
                loss, vl, al = joint_anyflow_loss(
                    lambda noisy, m_t, m_r=None: _vel_fn(prep.inputs, noisy, m_t, m_r),
                    prep.noisy_target,
                    noise,
                    pairs.t,
                    pairs.r,
                    pairs.is_diffusion,
                    audio_valid=prep.noisy_valid,
                    audio_scale=a_scale,
                    audio_weight=eff_audio_weight,
                    shifts=shifts,
                    epsilon=float(self.train_cfg.get("finite_difference_epsilon", 5.0)),
                )
            finally:
                if reuse_ctx is not None:
                    reuse_ctx["cache"].clear()

        self.last_losses = {
            "video_loss": float(vl.detach().item()),
            "audio_loss": float(al.detach().item()),
            "has_audio": float(prep.has_supervised_audio),
            "supervised_chunks": float(prep.num_noisy_chunks),
            **rf_stats,
        }
        return loss

    @torch.no_grad()
    def generate(
        self,
        batch: PreencodedSample,
        *,
        noise_seed: int = 42,
        num_inference_steps: int | None = None,
        decode_latents: int | None = None,
    ) -> GeneratedLatents:
        """Generate each segment with only the available prompt and media prefix."""

        is_fm = self.objective == "flow_matching"
        steps = (30 if is_fm else 4) if num_inference_steps is None else int(num_inference_steps)
        if batch.segments is not None:
            if decode_latents is not None and decode_latents != batch.segments.video_ends[-1]:
                raise ValueError("decode_latents must match the final video segment boundary")
            decode_latents = batch.segments.video_ends[-1]
            total_chunks = len(batch.segments.video_ends)
        else:
            decode_latents = 47 if decode_latents is None else decode_latents
            rollout_latents = decode_latents + 3
            if rollout_latents % 5 != 0:
                raise ValueError(f"decode_latents={decode_latents} + 3 must be divisible by 5")
            total_chunks = rollout_latents // 5

        generator = torch.Generator(device=self.device).manual_seed(int(noise_seed))
        segments = batch.causal_segments(total_chunks)
        inputs = replace(self._inputs(batch, generator), segments=segments)
        v_sizes = segments.video_sizes if segments else (5,) * total_chunks
        a_sizes = segments.audio_sizes if segments else audio_chunk_sizes(total_chunks)
        video_chunks: list[torch.Tensor] = []
        audio_chunks: list[torch.Tensor] = []
        shifts = (self.video_timestep_shift, self.audio_timestep_shift)

        win_prior = self.rollout_max_prior_clean_chunks
        sink_f = min(self.video_sink_latents, v_sizes[0])

        for chunk in range(total_chunks):
            a_len = a_sizes[chunk]
            current = (
                self._noise(
                    (
                        1,
                        self.latent_channels,
                        v_sizes[chunk],
                        self.latent_height,
                        self.latent_width,
                    ),
                    generator,
                ),
                self._noise((1, 2, a_len, 32), generator),
            )
            if chunk == 0:
                clean_hist = None
            elif self._compact_rollout_enabled and chunk > win_prior:
                v_clean = (
                    torch.cat(
                        [video_chunks[0][:, :, :sink_f], *video_chunks[-win_prior:]],
                        dim=2,
                    )
                    if sink_f > 0
                    else torch.cat(video_chunks[-win_prior:], dim=2)
                )
                a_clean = torch.cat(audio_chunks[-win_prior:], dim=2)
                clean_hist = (v_clean, a_clean)
            else:
                clean_hist = (torch.cat(video_chunks, dim=2), torch.cat(audio_chunks, dim=2))
            grid = torch.linspace(1.0, 0.0, steps + 1, device=self.device)
            for step in range(steps):
                sigmas = tuple(shift_sigma(grid[step], s) for s in shifts)
                ends = tuple(shift_sigma(grid[step + 1], s) for s in shifts)
                vel = self._forward(
                    inputs,
                    chunks=chunk + 1,
                    current_only=True,
                    compact_rollout=self._compact_rollout_enabled,
                    clean=clean_hist,
                    noisy=current,
                    times=tuple(1.0 - s for s in sigmas),
                    ends=None if is_fm else tuple(1.0 - e for e in ends),
                )
                current = tuple(
                    x + (s - e) * v.float()
                    for x, s, e, v in zip(current, sigmas, ends, vel, strict=True)
                )
            video_chunks.append(current[0])
            audio_chunks.append(current[1])

        full_v = torch.cat(video_chunks, dim=2)[:, :, :decode_latents].contiguous()
        target_a_steps = (
            segments.audio_ends[-1]
            if batch.segments
            else audio_latents_for_video(latent_frames_to_pixel_frames(decode_latents))
        )
        full_a = (
            torch.cat(audio_chunks, dim=2)[:, :, :target_a_steps][0].permute(0, 2, 1).contiguous()
            if self.audio_enabled
            else self.silence_for_steps(target_a_steps)
        )
        return GeneratedLatents(video=full_v, audio=full_a)


__all__ = ["CausalJointInputs", "Stage1Core"]
