"""Use the source-length joint model contract; only the deployment topology changes."""

from pathlib import Path

import yaml

SOURCE = Path(__file__).resolve().parents[4] / (
    "configs/solar_wm_audio/minimax_h3/infer-stage2-source-length-audio-sp4.yaml"
)


def configure(base):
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
    model["checkpoint_path"] = str(base.resolve(strict=True))
    cfg["distributed"].update(world_size=8, sequence_parallel_size=8)
    return cfg
