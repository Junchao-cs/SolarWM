"""Bucket-native, source-length H3 Stage2 SGF evaluation with one SP group.

Preparation encodes only the caption/first-image condition. Generation uses
the existing student raw-KV W6 sampler and the official H3 temporal VAE.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from .full_length import exported_fps, full_length_geometry
from .source_length_cache import (
    atomic_json,
    preparation_identity,
    prepared_case_receipt,
    result_identity,
    source_files,
    verify_completed_result,
)
from .source_length_cache import (
    file_sha256 as sha,
)


def _audio_enabled(args) -> bool:
    from .audio import inference_audio_enabled

    explicit = getattr(args, "audio_enabled", None)
    if explicit is not None:
        return bool(explicit)
    return inference_audio_enabled(args.config)


def selected_rows(args):
    from solar.data.index import validate_relative_key

    audio_on = _audio_enabled(args)
    rows = json.loads(Path(args.plan).read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Full-length inference plan must be a nonempty JSON row array")
    keys = set()
    for row in rows:
        for field in ("key", "dataset"):
            value = validate_relative_key(row[field])
            if "/" in value:
                raise ValueError("Case key and dataset must each be one path component")
        if row["key"] in keys:
            raise ValueError("Duplicate case key in inference plan")
        keys.add(row["key"])
        if row.get("input_kind", "wds") not in {"wds", "demo"}:
            raise ValueError("Unsupported source-length input_kind")
        if int(row["num_frames"]) > 960 and not args.config["inference"].get(
            "stream_decode", False
        ):
            raise ValueError("Videos longer than 960 frames require inference.stream_decode=true")
        full_length_geometry(int(row["num_frames"]))
        fps = exported_fps(float(row["fps"]), args.fps_policy)
        if audio_on and abs(fps - 24.0) > 0.02:
            raise ValueError("H3 joint audio uses a 24-fps clock; set inference.fps_policy=h3")
    return rows


def prepare(args):
    import numpy as np
    import torch
    from decord import VideoReader, cpu
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    from PIL import Image
    from safetensors.torch import save_file

    from .official_codec import encode_joint_prompt_condition
    from .optional import load_conditioners
    from .raw_data import _normalise_K
    from .torch_prope import _invert_se3

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    torch.set_num_threads(2)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    pending = []
    for row in selected_rows(args)[rank::world]:
        case = Path(args.work_dir) / "cases" / row["key"]
        if (case / "READY.json").is_file():
            prepared_case_receipt(case, row, args)
            continue
        pending.append(row)
    if not pending:
        return
    components = load_conditioners(
        args.config["model"], device=device, audio_vae=False, schedulers=False
    )
    print(f"PREPARE_READY rank={rank} samples={len(pending)}", flush=True)
    for row in pending:
        if row.get("input_kind") == "demo":
            from .demo_conditions import prepare_demo

            prepare_demo(row, args, components, device)
            gc.collect()
            torch.cuda.empty_cache()
            continue
        started = time.perf_counter()
        case = source_files(row, args)
        reader = VideoReader(str(case / "source.mp4"), ctx=cpu(), num_threads=2)
        frames = len(reader)
        if frames != int(row["num_frames"]):
            raise ValueError(f"Source frame count mismatch: {frames} != {row['num_frames']}")
        fps = float(reader.get_avg_fps())
        if abs(fps - float(row["fps"])) > 0.02:
            raise ValueError(f"Source FPS mismatch: {fps} != {row['fps']}")
        first = reader[0].asnumpy()
        height, width = first.shape[:2]
        if (height, width) != (row["height"], row["width"]):
            raise ValueError("Source dimensions differ from index")
        image = Image.fromarray(first).resize((1344, 768), Image.Resampling.LANCZOS)
        image.save(case / "first.png")
        del reader, first
        geometry = full_length_geometry(frames)
        with np.load(case / "source.camera.npz", allow_pickle=False) as data:
            if "c2w" not in data:
                raise ValueError("Standalone test source must contain authoritative c2w")
            c2w = np.asarray(data["c2w"]).copy()
        if c2w.shape != (frames, 4, 4) or not np.isfinite(c2w).all():
            raise ValueError("Invalid full camera trajectory")
        np.testing.assert_allclose(c2w[:, 3], np.broadcast_to([0, 0, 0, 1], (frames, 4)), atol=1e-5)
        transform = dict(
            source_w=width,
            source_h=height,
            resized_w=1344,
            resized_h=768,
            target_w=1344,
            target_h=768,
            crop_left=0,
            crop_top=0,
        )
        source_K = np.load(case / "source.intrinsics.npy", allow_pickle=False)
        # Full test-set evaluation preserves every source sample.  With the
        # checkpoint's wan_fixed contract, attention replaces source focal
        # values before PRoPE; training's source focal-range filter is unused.
        # Still validate source shape, temporal alignment and finite values.
        K = _normalise_K(
            source_K,
            tuple(range(frames)),
            transform,
            enforce_focal_guard=args.config["model"].get("camera_intrinsics_mode") != "wan_fixed",
        )
        poses = torch.from_numpy(c2w).float()
        relative = torch.matmul(_invert_se3(poses[:1]), poses)
        relative[0] = torch.eye(4)
        views = _invert_se3(relative).contiguous()
        idx = torch.tensor(geometry.camera_indices)
        with torch.inference_mode():
            prompt, tags = encode_joint_prompt_condition(
                image,
                row["caption"],
                processor=components.processor,
                tokenizer=components.tokenizer,
                text_encoder=components.text_encoder,
                device=device,
            )
            pixels = (
                torch.from_numpy(np.asarray(image).copy())
                .permute(2, 0, 1)[None, :, None]
                .to(device)
            )
            anchor = encode_vae_condition(
                components.video_vae,
                pixels,
                (0.485, 0.456, 0.406),
                (0.229, 0.224, 0.225),
                encode_seed=42,
            )
        values = dict(
            prompt_embeds=prompt.cpu().contiguous(),
            text_token_tags=tags.cpu().contiguous(),
            anchor_latents=anchor.detach().cpu().contiguous(),
            viewmats=views[idx].contiguous(),
            K=torch.from_numpy(K)[idx].contiguous(),
        )
        if not all(bool(torch.isfinite(t).all()) for t in values.values()):
            raise FloatingPointError("Non-finite encoded condition")
        target = case / "condition.safetensors"
        save_file(values, str(target.with_suffix(".tmp")))
        target.with_suffix(".tmp").replace(target)
        torch.cuda.synchronize()
        atomic_json(
            case / "READY.json",
            dict(
                schema="solarwm.h3-full-condition.v1",
                row=row,
                preparation_identity=preparation_identity(row, args),
                geometry=asdict(geometry),
                condition_sha256=sha(target),
                source_sha256=sha(case / "source.mp4"),
                preparation_seconds=time.perf_counter() - started,
                source_fps=fps,
                full_camera_max_relative_translation=float(views[:, :3, 3].norm(dim=-1).max()),
                image_resize="PIL_LANCZOS_stretch_1344x768",
                model_fps=24,
                camera_convention="relative_w2c+normalized_K",
                source_frame_policy="all_consecutive_no_resampling",
            ),
        )
        print(
            f"PREPARED rank={rank} key={row['key']} frames={frames}"
            f" seconds={time.perf_counter() - started:.3f}",
            flush=True,
        )
        del values, anchor, pixels, prompt, tags
        gc.collect()
        torch.cuda.empty_cache()


def decode_write(vae, generated, geometry, output, fps, device, *, streaming=False, progress=None):
    """Use official temporal overlap blending; postprocess one CPU frame at a time."""
    import imageio.v2 as imageio
    import torch

    if streaming:
        from .stream_decode import decoded_chunks

        chunks = decoded_chunks(vae, generated[:, :, : geometry.decode_latents], device=device)
    else:
        z = generated[:, :, : geometry.decode_latents].float()
        mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            pixels = vae.decode(z * std + mean, return_dict=False)[0]
        if pixels.shape[2] != geometry.decoded_frames:
            raise ValueError("VAE output frame count differs")
        chunks = (pixels.cpu(),)

    def frames():
        count = 0
        for chunk in chunks:
            for frame in chunk[0].unbind(1):
                if count < geometry.source_frames:
                    yield count, frame
                count += 1
            if progress is not None:
                progress(count)
        if count != geometry.decoded_frames:
            raise ValueError(f"VAE returned {count} frames, expected {geometry.decoded_frames}")

    part = output.with_name("." + output.stem + ".tmp.mp4")
    pixel_mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    pixel_std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    story_indices = sorted(
        set(round((geometry.source_frames - 1) * p) for p in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1))
    )
    story = []
    luminance = []
    with imageio.get_writer(
        str(part),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        ffmpeg_params=["-threads", "2", "-pix_fmt", "yuv420p"],
    ) as writer:
        for i, decoded in frames():
            frame = (decoded.float() * pixel_std + pixel_mean).clamp(0, 1)
            if not bool(torch.isfinite(frame).all()):
                raise FloatingPointError("Non-finite decoded frame")
            array = frame.mul(255).round().byte().permute(1, 2, 0).numpy()
            writer.append_data(array)
            if i in story_indices:
                from PIL import Image

                story.append(Image.fromarray(array).resize((448, 256)))
                luminance.append(float(array.mean()))
    part.replace(output)
    from PIL import Image, ImageDraw

    sheet = Image.new("RGB", (448 * len(story), 280), "#202020")
    draw = ImageDraw.Draw(sheet)
    for j, (im, index) in enumerate(zip(story, story_indices, strict=True)):
        sheet.paste(im, (448 * j, 24))
        draw.text((448 * j + 6, 5), f"{index / fps:.2f}s / frame {index}", fill="white")
    sheet.save(output.with_suffix(".storyboard.jpg"), quality=90)
    return dict(sampled_frames=story_indices, mean_pixel_value=luminance)


def generate(args) -> int:
    import torch
    import torch.distributed as dist
    from safetensors.torch import load_file

    from solar.inference.audio import _ffmpeg_executable, encode_wav, mux_audio_file

    from .artifacts import load_silence_latents
    from .audio import (
        AUDIO_PROFILE,
        AUDIO_RATE,
        audio_vae_identity,
        audio_window_for_frames,
        decode_audio,
    )
    from .distributed import broadcast_sp_tensor as broadcast_sequence_parallel_tensor
    from .layout import patchify_video
    from .lora import inject_h3_lora
    from .optional import load_conditioners, load_transformer
    from .runtime import _base_model_load_receipt
    from .sgf_rollout import H3SGFInputs, h3_sgf_rollout
    from .speedup import activate_speedup_modules
    from .stage1_audio import JointInputs
    from .stage2_audio import H3JointSGFCore
    from .stage_scope import set_stage
    from .torch_flow import sample_shifted_timestep, scale_noise
    from .weights import load_initial_weights

    torch.set_num_threads(2)
    local = int(os.environ["LOCAL_RANK"])
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != int(args.config["distributed"]["sequence_parallel_size"]):
        raise ValueError("Full test-set worker requires exactly one sequence-parallel group")
    device = torch.device("cuda", local)
    cfg = args.config
    audio_on = _audio_enabled(args)
    cuda_mod = getattr(torch, "cuda", None)
    if callable(getattr(cuda_mod, "is_available", None)) and cuda_mod.is_available():
        activate_speedup_modules(cfg)
    set_stage("stage2")
    torch.manual_seed(42)
    modules = load_transformer(cfg["model"], device=device)
    base = _base_model_load_receipt(cfg["model"], modules.transformer)
    model, lora = inject_h3_lora(modules.transformer, cfg["model"]["adapter"], base_identity=base)
    weight_spec = dict(path=args.checkpoint, stage="stage2", weight_source=args.weight_source)
    av_train = cfg["train"] if audio_on else {}
    window_settings = {
        "student_sink_video_latents": av_train.get("student_sink_video_latents", 0),
        "local_window_camera": av_train.get("local_window_camera", False),
    }
    if audio_on:
        weight_spec.update(require_audio=True, **window_settings)
    transform = cfg["model"]["camera_translation_transform"] if audio_on else "logd4"
    init_kwargs = (
        {"expected_camera_translation_transform": transform} if transform != "logd4" else {}
    )
    memory_profile = cfg["inference"].get("memory") or {}
    memory_identity = None
    if audio_on and memory_profile.get("enabled", False):
        from .memory_audio_weights import load_audio_memory

        weights_id, memory_identity = load_audio_memory(cfg, lora)
    else:
        weights_id = load_initial_weights(weight_spec, lora, **init_kwargs)
    step = int(weights_id.rsplit("step=", 1)[1])
    if step <= 0:
        raise ValueError("Stage2 checkpoint must have a positive step")
    if args.expected_step is not None and step != args.expected_step:
        raise ValueError(f"Expected checkpoint step {args.expected_step}, found {step}")
    if not audio_on and memory_profile.get("enabled", False):
        from .memory_inference import attach_memory

        model, memory_identity = attach_memory(model, lora, memory_profile)
    if memory_identity is not None:
        identities = [None] * world
        dist.all_gather_object(identities, memory_identity)
        if any(item != memory_identity for item in identities):
            raise ValueError("Ranks loaded different Memory weights or parent LoRA")
    model.eval().requires_grad_(False)
    if audio_on:
        silence = None
        silence_sha256 = None
        core_cls, inputs_cls = H3JointSGFCore, JointInputs
        if memory_identity is not None:
            from .stage2_conditions import H3ConditionedSGFCore, OnlineMemoryInputs

            core_cls, inputs_cls = H3ConditionedSGFCore, OnlineMemoryInputs
        joint_core = core_cls(model, None, device, av_train, camera_translation_transform=transform)
        audio_identity = {
            "enabled": True,
            "profile": AUDIO_PROFILE,
            "audio_vae": audio_vae_identity(cfg["model"]),
            **window_settings,
        }
    else:
        silence, _ = load_silence_latents(args.silence, pixel_frames=158)
        silence = (
            silence.to(device)
            .float()
            .unsqueeze(0)
            .permute(0, 1, 3, 2)
            .reshape(1, -1, 32)
            .contiguous()
        )
        silence_sha256 = sha(Path(args.silence))
        joint_core = None
        audio_identity = None
    conditioners = (
        load_conditioners(
            cfg["model"],
            device=device,
            qwen=False,
            audio_vae=audio_on,
            **({"audio_vae_dtype": "float32"} if audio_on else {}),
            schedulers=False,
        )
        if rank == 0
        else None
    )
    vae = conditioners.video_vae if conditioners is not None else None
    audio_vae = conditioners.audio_vae if conditioners is not None else None
    if vae is not None:
        vae.set_attention_backend("native")
    print(
        f"MODEL_READY rank={rank} weight_source={args.weight_source} step={step} sp={world}"
        f" audio={int(audio_on)} memory_gib={torch.cuda.memory_allocated() / 2**30:.2f}",
        flush=True,
    )
    checkpoint_receipt_sha256 = sha(Path(args.checkpoint) / "COMPLETE.json")
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    try:
        for row in selected_rows(args):
            dest = root / row["dataset"]
            dest.mkdir(parents=True, exist_ok=True)
            manifest = dest / (row["key"] + ".json")
            noise_seed = int(
                row.get("validation_noise_seed", row.get("validation_seed", args.noise_seed))
            )
            started = time.perf_counter()
            case = Path(args.work_dir) / "cases" / row["key"]
            condition_receipt = prepared_case_receipt(case, row, args)
            identity = result_identity(
                args,
                condition_receipt,
                checkpoint_sha256=checkpoint_receipt_sha256,
                silence_sha256=silence_sha256,
                seed=noise_seed,
                memory_identity=memory_identity,
                audio_identity=audio_identity,
            )
            if manifest.is_file():
                verify_completed_result(
                    manifest,
                    expected_identity=identity,
                    save_latents=bool(cfg["inference"].get("save_latents", False)),
                )
                continue
            values = load_file(str(case / "condition.safetensors"), device="cpu")
            from types import SimpleNamespace

            prompt, tags, anchor = (
                values["prompt_embeds"],
                values["text_token_tags"],
                values["anchor_latents"],
            )
            if prompt.ndim == 2:
                prompt = prompt.unsqueeze(0)
            if anchor.ndim == 4:
                anchor = anchor.unsqueeze(0)
            if (
                prompt.ndim != 3
                or prompt.shape[0] != 1
                or prompt.shape[-1] != 5120
                or tuple(tags.shape) != (prompt.shape[1],)
                or tuple(anchor.shape) != (1, 24, 1, 48, 84)
            ):
                raise ValueError("Invalid H3 prompt, tags or anchor shape")
            if not set(tags.tolist()) <= {0, 1} or not all(
                bool(torch.isfinite(t).all()) for t in values.values()
            ):
                raise ValueError("Invalid H3 condition values")
            condition = SimpleNamespace(
                prompt_embeds=prompt, text_token_tags=tags, anchor_latents=anchor
            )
            geometry = full_length_geometry(int(row["num_frames"]))
            streaming = bool(cfg["inference"].get("stream_decode", False))
            rng = torch.Generator(device=device).manual_seed(noise_seed)

            def random_like(value, *, rng=rng):
                out = torch.randn(value.shape, device=device, dtype=torch.float32, generator=rng)
                broadcast_sequence_parallel_tensor(out)
                return out

            anchor = condition.anchor_latents.to(device).float()
            anchor = scale_noise(anchor, random_like(anchor), 0.999)
            memory_forward = None
            camera_K = values["K"]
            if memory_identity is not None:
                import numpy as np

                from .camera import wan_fixed_intrinsics_like
                from .memory_stage2_rollout import OnlineMemory, Stage2MemoryForward

                fixed_K = wan_fixed_intrinsics_like(camera_K.numpy()).copy()
                camera_K = torch.from_numpy(fixed_K)
                poses = np.linalg.inv(values["viewmats"].numpy().astype(np.float64))
                if audio_on:
                    memory_forward = OnlineMemory(
                        poses, fixed_K, sink_latents=joint_core.student_sink_video_latents
                    )
                else:
                    memory_forward = Stage2MemoryForward(poses, fixed_K)
            views, intrinsics = (
                values["viewmats"].unsqueeze(0).to(device),
                camera_K.unsqueeze(0).to(device),
            )
            views = torch.cat((views[:, :1], views), 1)
            intrinsics = torch.cat((intrinsics[:, :1], intrinsics), 1)

            rollout = joint_rollout = inputs = joint_inputs = noise = audio = None
            video_latents = rollout_audio = audio_rows = None
            decode_audio_steps = 0

            def make_progress(start_time, *, row=row, geometry=geometry):
                def _progress(chunk):
                    if rank == 0:
                        torch.cuda.synchronize()
                        print(
                            f"CHUNK key={row['key']} chunk={chunk}/{geometry.rollout_latents // 5}"
                            f" seconds={time.perf_counter() - start_time:.3f}",
                            flush=True,
                        )

                return _progress

            if audio_on:
                joint_inputs = inputs_cls(
                    condition.prompt_embeds.to(device).bfloat16(),
                    condition.text_token_tags.to(device, torch.long),
                    patchify_video(anchor),
                    views.float(),
                    intrinsics.float(),
                    **({"memory": memory_forward} if memory_forward is not None else {}),
                )
                dist.barrier()
                torch.cuda.synchronize()
                generation_start = time.perf_counter()
                joint_rollout = joint_core.rollout(
                    joint_inputs,
                    generator=rng,
                    exit_index=3,
                    progress=make_progress(generation_start),
                    total_chunks=geometry.rollout_latents // 5,
                    inference_full_length=True,
                    output_device="cpu" if streaming else None,
                )
                video_latents, rollout_audio = joint_rollout.clean
                decode_audio_steps, _ = audio_window_for_frames(geometry.source_frames)
                audio_rows = rollout_audio[:, :, :decode_audio_steps].flatten(1, 2).contiguous()
            else:
                audio_t = sample_shifted_timestep(
                    1, 3.0, device, torch.float32, generator=rng
                ).reshape(())
                broadcast_sequence_parallel_tensor(audio_t)
                audio = scale_noise(silence, random_like(silence), audio_t)
                inputs = H3SGFInputs(
                    condition.prompt_embeds.to(device).bfloat16(),
                    condition.text_token_tags.to(device),
                    patchify_video(anchor),
                    audio,
                    audio_t,
                    views,
                    intrinsics,
                    48,
                    84,
                    0.999,
                    world > 1,
                )
                noise = random_like(
                    torch.empty(1, 24, geometry.rollout_latents, 48, 84, device=device)
                )
                dist.barrier()
                torch.cuda.synchronize()
                generation_start = time.perf_counter()
                rollout = h3_sgf_rollout(
                    student=model,
                    inputs=inputs,
                    noise=noise,
                    exit_index=3,
                    generator=rng,
                    video_shift=12.0,
                    progress=make_progress(generation_start),
                    inference_full_length=True,
                    output_device="cpu" if streaming else None,
                    inference_forward=memory_forward,
                )
                video_latents = rollout.cache_target
            torch.cuda.synchronize()
            dist.barrier()
            generation_seconds = time.perf_counter() - generation_start

            def decode_progress(_count):
                heartbeat = torch.ones((), device=device, dtype=torch.int32)
                dist.broadcast(heartbeat, src=0)

            if rank != 0 and streaming:
                while True:
                    event = torch.empty((), device=device, dtype=torch.int32)
                    dist.broadcast(event, src=0)
                    if int(event) == 0:
                        break
                    if int(event) < 0:
                        raise RuntimeError("Rank zero failed during streaming video publication")
            if rank == 0:
                try:
                    if cfg["inference"].get("save_latents", False):
                        from safetensors.torch import save_file

                        saved_latents = {
                            "generated_latents": video_latents[:, :, : geometry.decode_latents]
                            .float()
                            .cpu()
                            .contiguous()
                        }
                        if audio_rows is not None:
                            saved_latents["audio_rows"] = audio_rows.float().cpu().contiguous()
                        save_file(
                            saved_latents,
                            str(dest / (row["key"] + ".latents.safetensors")),
                        )
                    fps = exported_fps(float(row["fps"]), args.fps_policy)
                    output = dest / (row["key"] + ".mp4")
                    decode_start = time.perf_counter()
                    visual = decode_write(
                        vae,
                        video_latents,
                        geometry,
                        output,
                        fps,
                        device,
                        streaming=streaming,
                        progress=decode_progress if streaming else None,
                    )
                    ffmpeg = _ffmpeg_executable()
                    audio_artifacts = {}
                    wav_path = None
                    if audio_on:
                        waveform = decode_audio(
                            audio_vae=audio_vae,
                            rows=audio_rows,
                            device=device,
                            pixel_frames=geometry.source_frames,
                        )
                        wav_bytes = encode_wav(waveform=waveform, sample_rate=AUDIO_RATE)
                        wav_path = dest / (row["key"] + ".wav")
                        wav_part = wav_path.with_name("." + wav_path.name + ".tmp")
                        try:
                            wav_part.write_bytes(wav_bytes)
                            wav_part.replace(wav_path)
                        finally:
                            wav_part.unlink(missing_ok=True)
                        mux_audio_file(video_path=output, wav_path=wav_path, ffmpeg=ffmpeg)
                        audio_artifacts = dict(
                            audio=dict(
                                enabled=True,
                                profile=AUDIO_PROFILE,
                                sample_rate=AUDIO_RATE,
                                latent_steps=decode_audio_steps,
                                rollout_latent_steps=int(rollout_audio.shape[2]),
                                samples=int(waveform.shape[-1]),
                                seconds=waveform.shape[-1] / AUDIO_RATE,
                                rms=float(waveform.square().mean().sqrt()),
                                peak=float(waveform.abs().max()),
                            ),
                            audio_wav_sha256=sha(wav_path),
                        )
                    decode_seconds = time.perf_counter() - decode_start
                    compare = output.with_name(output.stem + ".compare.mp4")
                    part = compare.with_name("." + compare.stem + ".tmp.mp4")
                    if row.get("input_kind") != "demo":
                        subprocess.run(
                            [
                                ffmpeg,
                                "-nostdin",
                                "-v",
                                "error",
                                "-y",
                                "-i",
                                str(case / "source.mp4"),
                                "-i",
                                str(output),
                                "-filter_complex",
                                f"[0:v]setpts=N/({fps}*TB),scale=1344:768:flags=lanczos,setsar=1[a];[1:v]setsar=1[b];[a][b]hstack",
                                "-frames:v",
                                str(geometry.source_frames),
                                "-r",
                                str(fps),
                                "-an",
                                "-c:v",
                                "libx264",
                                "-crf",
                                "20",
                                "-preset",
                                "fast",
                                "-threads",
                                "2",
                                str(part),
                            ],
                            check=True,
                        )
                        if wav_path is not None:
                            try:
                                mux_audio_file(
                                    video_path=part,
                                    wav_path=wav_path,
                                    output_path=compare,
                                    ffmpeg=ffmpeg,
                                )
                            finally:
                                part.unlink(missing_ok=True)
                        else:
                            part.replace(compare)
                    from decord import VideoReader, cpu

                    for path in (output,) if row.get("input_kind") == "demo" else (output, compare):
                        actual = VideoReader(str(path), ctx=cpu(), num_threads=2)
                        if (
                            len(actual) != geometry.source_frames
                            or abs(actual.get_avg_fps() - fps) > 0.02
                        ):
                            raise ValueError("Written output frame count or FPS differs")
                        actual[len(actual) - 1]
                        del actual
                    memory_artifacts = {}
                    if memory_forward is not None:
                        from .memory_inference import save_memory_trace

                        memory_artifacts = save_memory_trace(
                            dest, row["key"], memory_forward, memory_identity
                        )
                    elapsed = time.perf_counter() - started
                    atomic_json(
                        manifest,
                        dict(
                            schema="solarwm.h3-full-test-result.v1",
                            source_row=row,
                            result_identity=identity,
                            step=step,
                            weights_id=weights_id,
                            noise_seed=noise_seed,
                            checkpoint_receipt_sha256=checkpoint_receipt_sha256,
                            condition_sha256=condition_receipt["condition_sha256"],
                            weights_source=args.weight_source,
                            sp_size=world,
                            world_size=world,
                            geometry=asdict(geometry),
                            fps=fps,
                            model_fps=24,
                            fps_policy=args.fps_policy,
                            generation_seconds=generation_seconds,
                            generation_fps=geometry.source_frames / generation_seconds,
                            decode_write_seconds=decode_seconds,
                            inference_end_to_end_seconds=elapsed,
                            preparation_seconds=condition_receipt["preparation_seconds"],
                            end_to_end_seconds=elapsed + condition_receipt["preparation_seconds"],
                            end_to_end_fps=geometry.source_frames
                            / (elapsed + condition_receipt["preparation_seconds"]),
                            timing_excludes="model loading",
                            nfe=4,
                            forwards_per_chunk=5,
                            window_chunks=6,
                            **window_settings,
                            chunk_latents=5,
                            context_noise=0,
                            camera_translation_transform=transform,
                            camera_intrinsics_mode="wan_fixed",
                            student_rope_mode="sliding_local",
                            kv_cache="raw_before_rope_and_prope",
                            audio_condition_policy=(
                                "joint_generated"
                                if audio_on
                                else "fixed_noised_encoded_158f_silence_per_rollout"
                            ),
                            tail_camera_policy="repeat_last_available_latent_only_for_codec_tail",
                            output_sha256=sha(output),
                            compare_sha256=sha(compare)
                            if row.get("input_kind") != "demo"
                            else None,
                            stream_decode=streaming,
                            storyboard_sha256=sha(output.with_suffix(".storyboard.jpg")),
                            latents_sha256=(
                                sha(dest / (row["key"] + ".latents.safetensors"))
                                if cfg["inference"].get("save_latents", False)
                                else None
                            ),
                            visual_samples=visual,
                            gpu_peak_memory_gib=torch.cuda.max_memory_allocated() / 2**30,
                            **audio_artifacts,
                            **memory_artifacts,
                        ),
                    )
                    print("RESULT " + json.dumps(json.loads(manifest.read_text())), flush=True)
                finally:
                    if streaming:
                        import sys

                        event = torch.tensor(
                            0 if sys.exc_info()[0] is None else -1, device=device, dtype=torch.int32
                        )
                        dist.broadcast(event, src=0)
            dist.barrier()
            del (
                rollout,
                joint_rollout,
                inputs,
                joint_inputs,
                noise,
                values,
                anchor,
                audio,
                video_latents,
                rollout_audio,
                audio_rows,
                condition,
                memory_forward,
            )
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        dist.destroy_process_group()
    return step


def run_source_length_inference(config):
    """Public ``solar infer`` route with one SP group; independent jobs shard cases."""
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist

    from .audio import inference_audio_enabled
    from .fsdp import initialize_distributed

    inference = config["inference"]
    args = SimpleNamespace(
        config=config,
        plan=inference["plan"],
        work_dir=inference["work_dir"],
        dataset_root=inference["dataset_root"],
        model_dir=config["model"]["checkpoint_path"],
        checkpoint=config["checkpoint"]["resume_from"],
        weight_source=config["checkpoint"]["weight_source"],
        silence=config["data"].get("silence_latents_path"),
        output_dir=config["runtime"]["output_dir"],
        expected_step=inference.get("expected_step"),
        fps_policy=inference["fps_policy"],
        noise_seed=int(config["validation"]["noise_seed"]),
        audio_enabled=inference_audio_enabled(config),
    )
    if int(os.environ.get("RANK", "0")) == 0:
        (Path(args.output_dir) / "WORKER_COMPLETE.json").unlink(missing_ok=True)
    rows = selected_rows(args)
    sp = int(config["distributed"]["sequence_parallel_size"])
    if (
        sp not in {1, 2, 4, 8}
        or int(config["distributed"]["world_size"]) != sp
        or int(os.environ.get("WORLD_SIZE", 0)) != sp
        or int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != sp
    ):
        raise ValueError(
            "Source-length inference requires one single-node SP1/2/4/8 torchrun group"
        )
    local = int(os.environ["LOCAL_RANK"])
    if sp == 1 and not dist.is_initialized():
        torch.cuda.set_device(local)
        dist.init_process_group(backend="nccl", init_method="env://")
    initialize_distributed(sp_size=sp, local_rank=local)
    phase = inference.get("phase", "all")
    if phase in {"prepare", "all"}:
        prepare(args)
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()
    if phase == "prepare":
        dist.destroy_process_group()
        return 0
    step = generate(args)
    if local == 0:
        atomic_json(
            Path(args.output_dir) / "WORKER_COMPLETE.json",
            {
                "schema": "solarwm.h3-source-length-worker.v1",
                "case_keys": [row["key"] for row in rows],
                "step": step,
                "weight_source": args.weight_source,
                "audio_enabled": args.audio_enabled,
                "entrypoint": "python -m solar infer",
                "config": config,
            },
        )
    return 0
