"""Camera-conditioned joint audio/video Stage2 self-gradient forcing.

Extends the video SGF two-pass algorithm to native stereo audio: ten detached
AV chunks, one parallel differentiable replay, and bidirectional score models.
Only the physical 47 video / 263 audio latents enter DMD and critic FM losses.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from solar.training.masked_objective import masked_feature_mse
from solar.training.sgf import compute_sgf_kl_gradient, sgf_student_loss

from .audio import H3JointLatents, read_audio_tensors
from .camera import H3_CAMERA_TRANSLATION_TRANSFORM
from .distributed import is_sequence_parallel_enabled
from .joint_layout import audio_edge
from .layout import build_stage0p5_layout, patchify_video, unpatchify_video
from .sgf import h3_sgf_critic_loss, h3_sgf_schedule, h3_sgf_score_timesteps
from .sgf_attention import H3RawKVCache
from .stage1_audio import H3JointStage1Core
from .stage2_audio_attention import JointSGFAttention, JointSGFLayoutCache, build_joint_sgf_layout
from .torch_flow import predict_clean_sample, scale_noise
from .torch_layout import build_row_timesteps


@dataclass(frozen=True)
class JointSGFRollout:
    clean: tuple[Any, Any]
    noisy: tuple[Any, Any]
    times: tuple[Any, Any]
    exit_index: int
    prefix_chunks: int = 0
    chunk_offset: int = 0
    start_chunk: int = 0
    prior_cache: Any = None


class H3JointSGFCore(H3JointStage1Core):
    def __init__(
        self,
        model: Any,
        silence: Any = None,
        device: Any = "cpu",
        train: Any = None,
        *,
        latent_height: int = 48,
        latent_width: int = 84,
        camera_translation_transform: str = H3_CAMERA_TRANSLATION_TRANSFORM,
    ) -> None:
        if silence is None:
            import torch

            silence = torch.zeros((2, 32, 263))
        super().__init__(
            model,
            silence,
            device,
            train,
            latent_height=latent_height,
            latent_width=latent_width,
            camera_translation_transform=camera_translation_transform,
        )
        self._chunk_caches: OrderedDict[Any, JointSGFLayoutCache] = OrderedDict()
        self.student_sink_video_latents = (train or {}).get("student_sink_video_latents", 0)
        if self.student_sink_video_latents not in (0, 3):
            raise ValueError("Unsupported SGF sink length")
        self.local_window_camera = bool((train or {}).get("local_window_camera", False))

    def prepare_long_inputs(
        self,
        batch: Any,
        *,
        target_latents: int = 282,
        palindrome_cfg: Any = None,
        deterministic_camera: bool = False,
        camera_seed: int = 0,
        generator: Any = None,
    ) -> Any:
        import torch

        from .event_modules import event_model_inputs
        from .long_stage2 import build_dynamic_palindrome_cameras
        from .stage1_audio import JointInputs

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
        procedural_prob = (
            0.0
            if deterministic_camera or not isinstance(palindrome_cfg, Mapping)
            else float(palindrome_cfg.get("procedural_prob", 0.0))
        )
        if views.shape[1] < target_latents or procedural_prob > 0.0:
            if (
                views.shape[1] < target_latents
                and palindrome_cfg is not None
                and not bool(palindrome_cfg.get("enabled", True))
            ):
                raise ValueError(
                    f"joint long camera requires {target_latents} latents "
                    "when palindrome is disabled"
                )
            if deterministic_camera:
                seed_val = int(camera_seed)
            else:
                seed_tensor = torch.randint(
                    0, 2**31 - 1, (), device=self.device, dtype=torch.long, generator=generator
                )
                self._broadcast(seed_tensor)
                seed_val = int(seed_tensor.item())
            views, intrinsics = build_dynamic_palindrome_cameras(
                views,
                intrinsics,
                target_latents=target_latents,
                palindrome_cfg=palindrome_cfg,
                deterministic=deterministic_camera,
                seed=seed_val,
            )
        else:
            views = views[:, :target_latents]
            intrinsics = intrinsics[:, :target_latents]
        self._broadcast(anchor, prompt, tags, views, intrinsics)
        anchor = 0.999 * anchor + 0.001 * self._noise(anchor.shape, generator)
        views = torch.cat((views[:, :1], views, views[:, -1:].expand(-1, 3, -1, -1)), 1)
        intrinsics = torch.cat(
            (intrinsics[:, :1], intrinsics, intrinsics[:, -1:].expand(-1, 3, -1, -1)), 1
        )
        hidden, chunk = event_model_inputs(batch=batch, device=self.device)
        return JointInputs(prompt, tags, patchify_video(anchor), views, intrinsics, hidden, chunk)

    def prepare_inputs(
        self, batch: Any, *, generator: Any = None, include_gt_video: bool = True
    ) -> Any:
        import torch

        inputs = self._inputs(batch, generator)
        target = getattr(batch, "target_latents", None) if include_gt_video else None
        if target is None:
            return inputs
        gt_video = target[None].to(self.device, torch.float32)
        self._broadcast(gt_video)
        return replace(inputs, gt_video=gt_video)

    def audio_validity(self, batch: Any) -> Any:
        import torch

        if type(batch.has_audio) is not bool:
            raise ValueError("joint SGF requires explicit audio presence")
        if batch.has_audio:
            _, _, valid = read_audio_tensors(
                dict(
                    has_audio=torch.tensor([True]),
                    audio_latents=batch.audio_latents,
                    audio_valid_fraction=batch.audio_valid_fraction,
                )
            )
            valid = valid.to(self.device)
        else:
            if batch.audio_latents is not None or batch.audio_valid_fraction is not None:
                raise ValueError("missing audio cannot carry recording tensors")
            valid = torch.zeros(263, device=self.device)
        self._broadcast(valid)
        return valid.reshape(1, 1, 263, 1)

    def _sgf_layout(
        self,
        inputs: Any,
        chunk_index: int | None,
        *,
        total_chunks: int = 10,
        chunk_offset: int = 0,
    ) -> Any:
        tags_key = tuple(inputs.tags.cpu().tolist())
        if chunk_index is None:
            key = (tags_key, None, total_chunks, chunk_offset)
            if key not in self._layouts:
                self._layouts[key] = build_joint_sgf_layout(
                    tags_key,
                    chunk_index=None,
                    height=self.latent_height,
                    width=self.latent_width,
                    device=self.device,
                    total_chunks=total_chunks,
                    chunk_offset=chunk_offset,
                )
                while len(self._layouts) > 16:
                    self._layouts.popitem(last=False)
            self._layouts.move_to_end(key)
            return self._layouts[key]
        caches = getattr(self, "_chunk_caches", None)
        if caches is None:
            caches = OrderedDict()
            self._chunk_caches = caches
        cache_key = (tags_key, total_chunks)
        if cache_key not in caches:
            caches[cache_key] = JointSGFLayoutCache(
                tags_key,
                total_chunks=total_chunks,
                height=self.latent_height,
                width=self.latent_width,
                device=self.device,
            )
            while len(caches) > 4:
                caches.popitem(last=False)
        caches.move_to_end(cache_key)
        return caches[cache_key].layout_for_chunk(chunk_index)

    def _condition_chunk(self, inputs, spec):
        return inputs, spec, JointSGFAttention

    def student_forward(
        self,
        inputs: Any,
        noisy: Any,
        times: Any,
        *,
        clean: Any = None,
        chunk_index: int | None = None,
        cache: Any = None,
        commit_cache: bool = False,
        total_chunks: int = 10,
        chunk_offset: int = 0,
        start_chunk: int = 0,
        prior_cache: Any = None,
    ) -> tuple[Any, Any]:
        import torch

        spec = self._sgf_layout(
            inputs, chunk_index, total_chunks=total_chunks, chunk_offset=chunk_offset
        )
        inputs, spec, attention_cls = self._condition_chunk(inputs, spec)
        layout = spec.packed
        video, audio = [inputs.anchor], []
        if clean is not None:
            video.append(patchify_video(clean[0].detach()))
            audio.append(clean[1].detach().flatten(1, 2))
        video.append(patchify_video(noisy[0]))
        audio.append(noisy[1].flatten(1, 2))
        t, _, indices = layout.times(*times)
        vp, ap = self.model(
            hidden_states=torch.cat(video, 1),
            audio_hidden_states=torch.cat(audio, 1),
            encoder_hidden_states=inputs.prompt,
            timestep=t,
            timestep_indices=indices,
            fused_prope=True,
            packed_sequence_parallel=is_sequence_parallel_enabled(),
            sgf_attention=attention_cls(
                spec,
                inputs.views,
                inputs.intrinsics,
                cache=cache,
                commit_cache=commit_cache,
                camera_translation_transform=self.camera_translation_transform,
                sink_video_latents=getattr(self, "student_sink_video_latents", 0),
                local_window_camera=getattr(self, "local_window_camera", False),
                start_chunk=start_chunk,
                prior_cache=prior_cache,
            ),
            return_dict=False,
            **(
                {"event_hidden_states": inputs.event_hidden, "event_indices": layout.event_indices}
                if layout.event_indices is not None
                else {}
            ),
            **layout.transformer_kwargs(),
        )
        velocity = (
            unpatchify_video(
                vp[:, layout.condition_video_rows + layout.clean_video_rows :],
                noisy[0].shape[2],
                self.latent_height,
                self.latent_width,
            ),
            ap[:, layout.clean_audio_rows :].reshape(1, 2, layout.noisy_audio_steps, 32),
        )
        return tuple(
            predict_clean_sample(x, v.float(), t)
            for x, v, t in zip(noisy, velocity, times, strict=True)
        )

    def rollout(
        self,
        inputs: Any,
        *,
        generator: Any = None,
        exit_index: int | None = None,
        prefix_chunks: int | None = None,
        gt_prefix_prob: float = 0.0,
        gt_prefix_min_chunks: int = 1,
        gt_prefix_max_chunks: int = 2,
        progress: Any = None,
        total_chunks: int = 10,
        inference_full_length: bool = False,
        output_device: Any = None,
        segment_index: int = 0,
        tail_clean: tuple[Any, Any] | None = None,
        sink_clean: tuple[Any, Any] | None = None,
    ) -> JointSGFRollout:
        import torch

        if type(segment_index) is not int or segment_index < 0:
            raise ValueError("joint SGF segment_index must be a nonnegative integer")
        if inference_full_length:
            if segment_index != 0 or tail_clean is not None:
                raise ValueError("Full-length joint SGF inference requires segment_index=0")
            if type(total_chunks) is not int or total_chunks < 1 or exit_index != 3:
                raise ValueError(
                    "Full-length joint SGF inference requires positive "
                    "total_chunks and exit_index=3"
                )
            if prefix_chunks not in (None, 0) or float(gt_prefix_prob) != 0.0:
                raise ValueError("Full-length joint SGF inference does not use GT video prefixes")
            expected_cameras = 1 + 5 * total_chunks
            if (
                inputs.views.shape[1] != expected_cameras
                or inputs.intrinsics.shape[1] != expected_cameras
            ):
                raise ValueError(
                    "Full-length joint SGF inference requires anchor plus every rollout camera"
                )
        else:
            if total_chunks != 10:
                raise ValueError("joint SGF rollout requires exactly 10 chunks")
            if output_device is not None:
                raise ValueError("joint SGF output offload is inference-only")
            if segment_index == 0 and tail_clean is not None:
                raise ValueError("segment_index=0 does not accept tail_clean")
            if segment_index > 0:
                if tail_clean is None:
                    raise ValueError("segment_index > 0 requires tail_clean from prior segment")
                if prefix_chunks not in (None, 0) or float(gt_prefix_prob) != 0.0:
                    raise ValueError("stateful segment rollout does not use GT video prefixes")
        chunk_offset = 9 * segment_index
        start_chunk = max(0, chunk_offset - 5)
        layout_total_chunks = chunk_offset + total_chunks
        if segment_index > 0:
            needed_cams = 1 + 5 * layout_total_chunks
            if inputs.views.shape[1] < needed_cams or inputs.intrinsics.shape[1] < needed_cams:
                raise ValueError(
                    f"segment_index={segment_index} requires at least {needed_cams} camera slots"
                )
            expected_tail_a = audio_edge(chunk_offset) - audio_edge(start_chunk)
            if int(tail_clean[0].shape[2]) != 25 or int(tail_clean[1].shape[2]) != expected_tail_a:
                raise ValueError("tail_clean must hold 5 prior clean AV chunks")
        schedules = h3_sgf_schedule(
            video_shift=float(self.train.get("video_timestep_shift", 12.0)),
            audio_shift=float(self.train.get("audio_timestep_shift", 3.0)),
            device=self.device,
        )
        if exit_index is None:
            selected = torch.randint(0, 4, (), device=self.device, generator=generator)
            self._broadcast(selected)
            exit_index = int(selected)
        if not 0 <= exit_index < 4:
            raise ValueError("joint SGF exit index must lie in [0,4)")
        if prefix_chunks is None:
            if float(gt_prefix_prob) > 0.0:
                if not 0.0 <= float(gt_prefix_prob) <= 1.0:
                    raise ValueError(f"gt_prefix_prob must lie in [0,1], got {gt_prefix_prob}")
                if not 1 <= int(gt_prefix_min_chunks) <= int(gt_prefix_max_chunks) <= 9:
                    raise ValueError("gt_prefix chunk bounds must satisfy 1 <= min <= max <= 9")
                u = torch.rand((), device=self.device, generator=generator)
                k = torch.randint(
                    int(gt_prefix_min_chunks),
                    int(gt_prefix_max_chunks) + 1,
                    (),
                    device=self.device,
                    dtype=torch.long,
                    generator=generator,
                )
                selected_prefix = torch.where(u < float(gt_prefix_prob), k, torch.zeros_like(k))
                self._broadcast(selected_prefix)
                prefix_chunks = int(selected_prefix)
            else:
                prefix_chunks = 0
        else:
            prefix_chunks = int(prefix_chunks)
        if not 0 <= prefix_chunks <= 9:
            raise ValueError(f"joint SGF prefix_chunks must lie in [0,9], got {prefix_chunks}")
        gt_video = getattr(inputs, "gt_video", None)
        if prefix_chunks > 0:
            if gt_video is None:
                raise ValueError("joint SGF GT prefix rollout requires inputs.gt_video")
            if gt_video.ndim != 5 or int(gt_video.shape[2]) < 5 * prefix_chunks:
                raise ValueError(
                    f"inputs.gt_video shape {tuple(gt_video.shape)} cannot provide "
                    f"{prefix_chunks} chunks"
                )
            if not bool(torch.isfinite(gt_video[:, :, : 5 * prefix_chunks]).all()):
                raise FloatingPointError("non-finite GT video prefix latents")
        sink_rows = getattr(self, "student_sink_video_latents", 0) * (
            self.latent_height * self.latent_width // 4
        )
        cache = H3RawKVCache(start_chunk=start_chunk, sink_rows=sink_rows)
        prior_cache = None
        committed: list[list[Any]] = [[], []]
        exits: list[list[Any]] = [[], []]
        defer_finite = os.environ.get("SOLARWM_H3_DEFER_FINITE", "0") == "1"
        finite_flag = torch.tensor(True, device=self.device) if defer_finite else None
        try:
            with torch.no_grad():
                if segment_index > 0:
                    if sink_rows:
                        if sink_clean is None:
                            raise ValueError("Missing original clean chunk for stateful SGF sink")
                        # Rebuild with the current weights and original AV context. Keep only
                        # the video sink rows. Reuse the preallocated window storage.
                        cache.start_chunk = 0
                        self.student_forward(
                            inputs,
                            sink_clean,
                            (1.0, 1.0),
                            chunk_index=0,
                            cache=cache,
                            commit_cache=True,
                            total_chunks=layout_total_chunks,
                        )
                        cache.layers.clear()
                        cache.start_chunk = start_chunk
                    base_a = audio_edge(start_chunk)
                    for idx in range(5):
                        rec_chunk = start_chunk + idx
                        tv = tail_clean[0][:, :, 5 * idx : 5 * (idx + 1)].to(
                            device=self.device, dtype=torch.float32
                        )
                        ta = tail_clean[1][
                            :,
                            :,
                            audio_edge(rec_chunk) - base_a : audio_edge(rec_chunk + 1) - base_a,
                        ].to(device=self.device, dtype=torch.float32)
                        self.student_forward(
                            inputs,
                            (tv, ta),
                            (1.0, 1.0),
                            chunk_index=rec_chunk,
                            cache=cache,
                            commit_cache=True,
                            total_chunks=layout_total_chunks,
                            start_chunk=start_chunk,
                        )
                    prior_cache = cache.snapshot()
                for local_chunk in range(total_chunks):
                    chunk = chunk_offset + local_chunk
                    if local_chunk < prefix_chunks:
                        gt_v = gt_video[:, :, 5 * local_chunk : 5 * (local_chunk + 1)].to(
                            device=self.device, dtype=torch.float32
                        )
                        current_a = self._noise(
                            (1, 2, audio_edge(chunk + 1) - audio_edge(chunk), 32), generator
                        )
                        for step in range(4):
                            times = (gt_v.new_tensor(1.0), schedules[1].timesteps[step])
                            x0 = self.student_forward(
                                inputs,
                                (gt_v, current_a),
                                times,
                                chunk_index=chunk,
                                cache=cache,
                                total_chunks=layout_total_chunks,
                                start_chunk=start_chunk,
                            )
                            if defer_finite:
                                for x in x0:
                                    finite_flag = finite_flag & torch.isfinite(x).all()
                            elif not all(bool(torch.isfinite(x).all()) for x in x0):
                                raise FloatingPointError("non-finite joint SGF rollout")
                            if step == exit_index:
                                noisy_gt_v = scale_noise(
                                    gt_v,
                                    self._noise(gt_v.shape, generator),
                                    schedules[0].timesteps[exit_index],
                                )
                                exits[0].append(noisy_gt_v.detach().clone())
                                exits[1].append(current_a.clone())
                                chosen = (gt_v.detach().clone(), x0[1].detach().clone())
                            if step < 3:
                                current_a = scale_noise(
                                    x0[1],
                                    self._noise(x0[1].shape, generator),
                                    schedules[1].timesteps[step + 1],
                                )
                    else:
                        current = (
                            self._noise(
                                (1, 24, 5, self.latent_height, self.latent_width), generator
                            ),
                            self._noise(
                                (1, 2, audio_edge(chunk + 1) - audio_edge(chunk), 32), generator
                            ),
                        )
                        for step in range(4):
                            times = tuple(s.timesteps[step] for s in schedules)
                            x0 = self.student_forward(
                                inputs,
                                current,
                                times,
                                chunk_index=chunk,
                                cache=cache,
                                total_chunks=layout_total_chunks,
                                start_chunk=start_chunk,
                            )
                            if defer_finite:
                                for x in x0:
                                    finite_flag = finite_flag & torch.isfinite(x).all()
                            elif not all(bool(torch.isfinite(x).all()) for x in x0):
                                raise FloatingPointError("non-finite joint SGF rollout")
                            if step == exit_index:
                                for i in range(2):
                                    exits[i].append(
                                        current[i].detach().to(output_device).clone()
                                        if output_device is not None
                                        else current[i].clone()
                                    )
                                chosen = tuple(x.detach().clone() for x in x0)
                            if step < 3:
                                current = tuple(
                                    scale_noise(
                                        x, self._noise(x.shape, generator), s.timesteps[step + 1]
                                    )
                                    for x, s in zip(x0, schedules, strict=True)
                                )
                    self.student_forward(
                        inputs,
                        chosen,
                        (1.0, 1.0),
                        chunk_index=chunk,
                        cache=cache,
                        commit_cache=True,
                        total_chunks=layout_total_chunks,
                        start_chunk=start_chunk,
                    )
                    for i in range(2):
                        committed[i].append(
                            chosen[i].to(output_device) if output_device is not None else chosen[i]
                        )
                    if progress is not None:
                        progress(local_chunk + 1)
            if defer_finite and not bool(finite_flag.item()):
                raise FloatingPointError("non-finite joint SGF rollout")
            return JointSGFRollout(
                tuple(torch.cat(parts, 2) for parts in committed),
                tuple(torch.cat(parts, 2) for parts in exits),
                tuple(s.timesteps[exit_index] for s in schedules),
                exit_index,
                prefix_chunks,
                chunk_offset,
                start_chunk,
                prior_cache,
            )
        finally:
            cache.clear()
            if hasattr(cache, "kv_window"):
                cache.kv_window.clear()
            if hasattr(cache, "kv_storage"):
                cache.kv_storage = None

    @staticmethod
    def clean_for_score(
        rollout: JointSGFRollout, replay_output: tuple[Any, Any]
    ) -> tuple[Any, Any]:
        import torch

        clean_v = replay_output[0].detach()
        clean_a = replay_output[1].detach()
        if rollout.prefix_chunks > 0:
            pv = 5 * rollout.prefix_chunks
            pa = audio_edge(rollout.prefix_chunks)
            clean_v = torch.cat((rollout.clean[0][:, :, :pv].detach(), clean_v[:, :, pv:]), dim=2)
            clean_a = torch.cat((rollout.clean[1][:, :, :pa].detach(), clean_a[:, :, pa:]), dim=2)
        return clean_v, clean_a

    @staticmethod
    def loss_masks(rollout: JointSGFRollout, clean: tuple[Any, Any]) -> tuple[Any, Any]:
        import torch

        if rollout.prefix_chunks <= 0:
            return None, None
        pv = 5 * rollout.prefix_chunks
        pa = audio_edge(rollout.prefix_chunks)
        v_len = int(clean[0].shape[2])
        a_len = int(clean[1].shape[2])
        v_mask = torch.arange(v_len, device=clean[0].device).view(1, 1, v_len, 1, 1) >= pv
        a_mask = torch.arange(a_len, device=clean[1].device).view(1, 1, a_len, 1) >= pa
        return v_mask, a_mask

    def replay(self, inputs: Any, rollout: JointSGFRollout) -> tuple[Any, Any]:
        output = self.student_forward(
            inputs,
            rollout.noisy,
            rollout.times,
            clean=rollout.clean,
            total_chunks=rollout.chunk_offset + 10,
            chunk_offset=rollout.chunk_offset,
            start_chunk=rollout.start_chunk,
            prior_cache=rollout.prior_cache,
        )
        return output[0][:, :, :47], output[1][:, :, :263]

    def score_inputs(self, clean: Any) -> tuple[Any, Any, Any]:
        times = h3_sgf_score_timesteps(device=self.device)
        self._broadcast(*times)
        noise = tuple(self._noise(x.shape, None) for x in clean)
        noisy = tuple(scale_noise(x, n, t) for x, n, t in zip(clean, noise, times, strict=True))
        return noisy, noise, times

    def _prepare_score_window(
        self,
        inputs: Any,
        *,
        segment_index: int = 0,
        local_anchor: Any = None,
        anchor_rows_override: Any = None,
    ) -> tuple[Any, Any, Any]:
        import torch

        if segment_index == 0:
            return inputs.anchor, inputs.views[:, :48], inputs.intrinsics[:, :48]
        from .torch_prope import _invert_se3

        if anchor_rows_override is not None:
            anchor_rows = anchor_rows_override
        else:
            if local_anchor is None:
                raise ValueError("segment_index > 0 score_forward requires local_anchor")
            aug = 0.999 * local_anchor.to(self.device, torch.float32) + 0.001 * self._noise(
                local_anchor.shape, None
            )
            anchor_rows = patchify_video(aug)
        s = 45 * int(segment_index)
        win_views = inputs.views[:, 1 + s : 1 + s + 47]
        win_k = inputs.intrinsics[:, 1 + s : 1 + s + 47]
        if int(win_views.shape[1]) != 47 or int(win_k.shape[1]) != 47:
            raise ValueError(f"score_forward at segment_index={segment_index} requires 47 cameras")
        rebased = torch.matmul(win_views, _invert_se3(win_views[:, :1])).clone()
        rebased[:, 0] = torch.eye(4, device=rebased.device, dtype=rebased.dtype)
        score_views = torch.cat((rebased[:, :1], rebased), dim=1)
        score_k = torch.cat((win_k[:, :1], win_k), dim=1)
        return anchor_rows, score_views, score_k

    def score_forward(
        self,
        model: Any,
        inputs: Any,
        noisy: Any,
        times: Any,
        *,
        segment_index: int = 0,
        local_anchor: Any = None,
        anchor_rows_override: Any = None,
    ) -> tuple[Any, Any]:
        import torch

        anchor_rows, score_views, score_k = self._prepare_score_window(
            inputs,
            segment_index=segment_index,
            local_anchor=local_anchor,
            anchor_rows_override=anchor_rows_override,
        )
        layout = build_stage0p5_layout(
            inputs.tags.cpu(), 47, self.latent_height, self.latent_width, 263
        ).to(self.device)
        t, indices = build_row_timesteps(
            layout, *times, condition_video_timestep=0.999, device=self.device
        )
        frames = layout.camera_frame_ids.clone()
        frames[layout.num_condition_video_rows :] += 1
        video, audio = model(
            hidden_states=torch.cat((anchor_rows, patchify_video(noisy[0])), 1),
            audio_hidden_states=noisy[1].flatten(1, 2),
            encoder_hidden_states=inputs.prompt,
            timestep=t,
            timestep_indices=indices,
            fused_prope=True,
            prope_kwargs={"camera_translation_transform": self.camera_translation_transform},
            prope_token_indices=layout.camera_video_indices,
            prope_frame_ids=frames,
            cam_viewmats=score_views,
            cam_K=score_k,
            packed_sequence_parallel=is_sequence_parallel_enabled(),
            return_dict=False,
            **layout.transformer_kwargs(),
        )
        return (
            unpatchify_video(
                video[:, layout.noisy_video_output_slice], 47, self.latent_height, self.latent_width
            ),
            audio.reshape(1, 2, 263, 32),
        )

    def student_loss(
        self,
        inputs: Any,
        rollout: JointSGFRollout,
        teacher: Any,
        critic: Any,
        *,
        audio_valid: Any = None,
        audio_scale: float = 1.0,
        segment_index: int = 0,
        local_anchor: Any = None,
    ) -> tuple[Any, Any, Any]:
        import torch

        output = self.replay(inputs, rollout)
        with torch.no_grad():
            clean = self.clean_for_score(rollout, output)
            masks = self.loss_masks(rollout, clean)
            audio_mask = masks[1]
            if audio_valid is not None:
                valid_mask = audio_valid > 0
                audio_mask = valid_mask if audio_mask is None else (audio_mask & valid_mask)
            grad_masks = (masks[0], audio_mask)
            noisy, _, times = self.score_inputs(clean)
            anchor_override = None
            if segment_index > 0:
                if local_anchor is None:
                    raise ValueError("segment_index > 0 student_loss requires local_anchor")
                aug = 0.999 * local_anchor.to(self.device, torch.float32) + 0.001 * self._noise(
                    local_anchor.shape, None
                )
                anchor_override = patchify_video(aug)
            scores = []
            for model in (critic, teacher):
                velocity = self.score_forward(
                    model,
                    inputs,
                    noisy,
                    times,
                    segment_index=segment_index,
                    local_anchor=local_anchor,
                    anchor_rows_override=anchor_override,
                )
                scores.append(
                    tuple(
                        predict_clean_sample(x, v, t)
                        for x, v, t in zip(noisy, velocity, times, strict=True)
                    )
                )
            if not all(bool(torch.isfinite(x).all()) for score in scores for x in score):
                raise FloatingPointError("non-finite joint SGF score output")
            gradients = tuple(
                compute_sgf_kl_gradient(
                    fake_x0=fake,
                    real_x0=real,
                    student_output=x,
                    mask=m,
                )
                for fake, real, x, m in zip(*scores, clean, grad_masks, strict=True)
            )
        video = sgf_student_loss(output[0], gradients[0], mask=masks[0])
        if audio_valid is None:
            audio = sgf_student_loss(output[1], gradients[1], mask=masks[1])
        else:
            weights = (
                audio_valid * masks[1].to(audio_valid.dtype)
                if masks[1] is not None
                else audio_valid
            )
            audio = 0.5 * masked_feature_mse(
                prediction=output[1],
                target=(output[1].float() - gradients[1]).detach(),
                weights=weights,
            )
        return video + self.audio_loss_weight * audio_scale * audio, video, audio

    def critic_loss(
        self,
        inputs: Any,
        rollout: JointSGFRollout,
        critic: Any,
        *,
        audio_valid: Any = None,
        audio_scale: float = 1.0,
        segment_index: int = 0,
        local_anchor: Any = None,
    ) -> tuple[Any, Any, Any]:
        import torch

        with torch.no_grad():
            clean = self.clean_for_score(rollout, self.replay(inputs, rollout))
            noisy, noise, times = self.score_inputs(clean)
            anchor_override = None
            if segment_index > 0:
                if local_anchor is None:
                    raise ValueError("segment_index > 0 critic_loss requires local_anchor")
                aug = 0.999 * local_anchor.to(self.device, torch.float32) + 0.001 * self._noise(
                    local_anchor.shape, None
                )
                anchor_override = patchify_video(aug)
        velocity = self.score_forward(
            critic,
            inputs,
            noisy,
            times,
            segment_index=segment_index,
            local_anchor=local_anchor,
            anchor_rows_override=anchor_override,
        )
        video = h3_sgf_critic_loss(velocity[0], noise=noise[0], clean=clean[0])
        if audio_valid is None:
            audio = h3_sgf_critic_loss(velocity[1], noise=noise[1], clean=clean[1])
        else:
            audio = masked_feature_mse(
                prediction=velocity[1], target=clean[1] - noise[1], weights=audio_valid
            )
        return video + self.audio_loss_weight * audio_scale * audio, video, audio

    def generate(
        self,
        batch: Any,
        *,
        noise_seed: int,
        num_inference_steps: int,
        decode_latents: int = 47,
        rollout_latents: int = 50,
        palindrome_cfg: Any = None,
    ) -> H3JointLatents:
        import torch

        from .audio import audio_window_for_frames

        if num_inference_steps != 4:
            raise ValueError("joint SGF requires four denoiser evaluations")
        generator = torch.Generator(device=self.device).manual_seed(noise_seed)
        if decode_latents == 47 and rollout_latents == 50:
            with torch.no_grad():
                inputs = self.prepare_inputs(batch, generator=generator)
                video, audio = self.rollout(inputs, generator=generator, exit_index=3).clean
            return H3JointLatents(
                video[:, :, :47].contiguous(), audio[:, :, :263].flatten(1, 2).contiguous()
            )
        if (
            decode_latents < 47
            or (decode_latents - 2) % 5 != 0
            or rollout_latents != decode_latents + 3
            or rollout_latents % 5 != 0
        ):
            raise ValueError(
                f"invalid joint SGF long geometry decode={decode_latents}, "
                f"rollout={rollout_latents}"
            )
        pixel_frames = 17 * ((decode_latents - 2) // 5) + 5
        audio_steps, _ = audio_window_for_frames(pixel_frames)
        total_chunks = rollout_latents // 5
        offload = "cpu" if str(self.device).startswith("cuda") and decode_latents > 47 else None
        with torch.no_grad():
            inputs = self.prepare_long_inputs(
                batch,
                target_latents=decode_latents,
                palindrome_cfg=palindrome_cfg,
                deterministic_camera=True,
                camera_seed=noise_seed,
                generator=generator,
            )
            video, audio = self.rollout(
                inputs,
                generator=generator,
                exit_index=3,
                total_chunks=total_chunks,
                inference_full_length=True,
                output_device=offload,
            ).clean
        return H3JointLatents(
            video[:, :, :decode_latents].contiguous(),
            audio[:, :, :audio_steps].flatten(1, 2).contiguous(),
        )
