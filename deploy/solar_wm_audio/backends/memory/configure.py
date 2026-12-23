"""Use the source-length joint model contract; only the deployment topology changes."""

from pathlib import Path

import yaml

SOURCE = Path(__file__).resolve().parents[4] / (
    "configs/solar_wm_audio/minimax_h3/infer-stage2-source-length-audio-memory-sp4.yaml"
)


def configure(args):
    cfg = yaml.safe_load(SOURCE.read_text())
    model, train = cfg["model"], cfg["train"]
    if (
        model["camera_translation_transform"],
        train["local_window_camera"],
        train["student_sink_video_latents"],
        train["audio_condition_policy"],
        train["num_denoising_steps"],
        model["max_prior_clean_chunks"],
        train["video_timestep_shift"],
        train["audio_timestep_shift"],
        cfg["inference"]["audio"],
    ) != ("linear_d32", False, 3, "joint_generated", 4, 5, 12, 3, True):
        raise ValueError("Expected the joint Stage2 W6 + three-video-sink contract")
    model["checkpoint_path"] = str(args.base.resolve(strict=True))
    cfg["distributed"].update(world_size=8, sequence_parallel_size=8)
    spec = cfg["inference"]["memory"]
    if (
        not spec["enabled"]
        or spec["top_k"] != 5
        or spec["recent_chunks"] != 5
        or model["camera_intrinsics_mode"] != "wan_fixed"
    ):
        raise ValueError("Expected joint Memory with a five-chunk exclusion and top five")
    if not args.decode_only:
        cfg["checkpoint"].update(
            resume_from=str(args.checkpoint.resolve(strict=True)), weight_source="ema"
        )
        spec.update(path=str(args.memory.resolve(strict=True)), weight_source="ema")
    return cfg
