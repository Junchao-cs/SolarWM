"""Shared H3 audio examples and optional CFG adapter setup for tests."""

from pathlib import Path

from solar.backends.minimax_h3 import assistant
from solar.config import load_config

AUDIO = Path(__file__).resolve().parents[3] / "configs/solar_wm_audio/minimax_h3"
STAGE0P5 = AUDIO / "stage0p5-inversecfg-158f-audio-lora384-sp2.yaml"
STAGE1 = AUDIO / "stage1-inversecfg-158f-audio-lora384-sp2.yaml"
EVENT = AUDIO / "event-stage1-inversecfg-158f-audio-lora384-sp2.yaml"
MEMORY = AUDIO / "memory-stage1-inversecfg-158f-audio-lora384-sp2.yaml"


def cfg_adapter():
    return {
        "path": "models/cfg-adapter.safetensors",
        "revision": assistant.V3_REVISION,
        "sha256": assistant.V3_SHA256,
        "format": assistant.V3_FORMAT,
        "base_manifest_sha256": "a" * 64,
    }


def legacy_stage1(path, objective):
    """Exercise the earlier W6 assistant and AnyFlow options independently of inverse CFG."""
    config = load_config(path).mutable_copy()
    config["model"].update(
        camera_translation_transform="logd4",
        max_prior_clean_chunks=5,
        training_assistant=cfg_adapter(),
    )
    video = AUDIO.parents[1] / "solar_wm/minimax_h3/stage1-158f-lora384-w6-sp2.yaml"
    train = load_config(video).mutable_copy()["train"]
    train.pop("objective_variant")
    train.update(
        objective=objective,
        speedup=True,
        audio_loss_weight=0.3,
        global_batch_size=config["distributed"]["world_size"] // 2,
    )
    config["train"] = train
    config["validation"]["num_inference_steps"] = 30 if objective == "flow_matching" else 4
    return config


def stage0p5_with_adapter():
    config = load_config(STAGE0P5, ["train.inverse_cfg.enabled=false"]).mutable_copy()
    config["model"]["training_assistant"] = cfg_adapter()
    return config
