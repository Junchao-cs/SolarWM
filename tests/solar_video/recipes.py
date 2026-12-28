"""Locations of the published solar_video recipes, grouped by backbone."""

from pathlib import Path

VIDEO_CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "solar_video_audio"
H3_RECIPES = VIDEO_CONFIGS / "minimax_h3"
