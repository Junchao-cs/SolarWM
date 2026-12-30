"""Locations of the published solar_video recipes, grouped by backbone."""

from pathlib import Path

VIDEO_CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "solar_video_audio"
H3_RECIPES = VIDEO_CONFIGS / "minimax_h3"
H3_WHOLE_GROUP = H3_RECIPES / "stage1-varlen-sctf-whole-group-audio-full-sp8.yaml"
SIGMA_OVERRIDES = (
    "train.inverse_cfg.schedule=sigma",
    "train.inverse_cfg.scale=4.0",
    "train.inverse_cfg.drop_text_prob=0.1",
)
