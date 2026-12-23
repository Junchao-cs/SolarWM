"""Opt-in semantic Event rows on the Stage1 video and AV training paths."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from solar.errors import ConfigurationError


def event_enabled(config: Mapping[str, Any]) -> bool:
    event = config.get("data", {}).get("event", {})
    return isinstance(event, Mapping) and event.get("enabled") is True


def validate_event_config(config: Mapping[str, Any]) -> None:
    event = config.get("data", {}).get("event")
    if event is None:
        return
    if (
        not isinstance(event, Mapping)
        or set(event) != {"enabled"}
        or type(event["enabled"]) is not bool
    ):
        raise ConfigurationError("data.event requires exactly one boolean enabled field")
    if not event["enabled"]:
        return
    from .audio import audio_enabled

    if (
        config.get("action") not in {"train", "infer"}
        or config.get("train", {}).get("stage") != "stage1"
        or config.get("model", {}).get("frozen_adapter") is None
    ):
        raise ConfigurationError("Event requires Stage1 and a frozen Stage1 adapter")
    if config.get("validation", {}).get("prepared_plan") is not None:
        raise ConfigurationError("Event requires indexed validation with semantic Event rows")
    if not audio_enabled(config) and (
        config["train"].get("objective") != "anyflow_forward_map"
        or config["model"].get("training_assistant") is not None
    ):
        raise ConfigurationError("Video Event requires TF-AnyFlow without a training assistant")


def event_checkpoint_config(config: Mapping[str, Any]) -> dict[str, Any] | None:
    if not event_enabled(config):
        return None
    from .audio import audio_enabled

    audio = audio_enabled(config)
    return {
        "schema": "solar.h3-event-causal.v4",
        "semantic_features": "qwen-layer50-original-C-prefix-suffix",
        "type_embedding": "none",
        "time_embedding": "none",
        "timing": "observed-point-else-left-bound-chunk17-v2",
        "conditioning": "separate-qwen-E-causal-visibility-no-type-no-time",
        "visibility": (
            "clean-noisy-av-at-or-after-onset-C-E-only-queries.v1"
            if audio
            else "clean-noisy-video-at-or-after-onset-C-E-only-queries.v1"
        ),
        "parameterization": (
            "fresh-lora-over-frozen-stage1-audio.v1"
            if audio
            else "fresh-lora-over-frozen-stage1-video.v1"
        ),
    }
