"""Stage1 audio with frozen parent weights and chunk-owned visual Memory."""

from collections.abc import Mapping

from solar.errors import ConfigurationError


def memory_enabled(config):
    memory = config.get("data", {}).get("memory", {})
    return isinstance(memory, Mapping) and memory.get("enabled") is True


def validate_memory_config(config):
    memory = config.get("data", {}).get("memory")
    if memory is None:
        return
    if (
        not isinstance(memory, Mapping)
        or set(memory) != {"enabled"}
        or type(memory["enabled"]) is not bool
    ):
        raise ConfigurationError("data.memory requires exactly one boolean enabled field")
    if not memory["enabled"]:
        return
    from .audio import audio_enabled
    from .event_config import event_enabled

    if (
        config.get("action") not in {"train", "infer"}
        or config.get("train", {}).get("stage") != "stage1"
        or not audio_enabled(config)
        or event_enabled(config)
        or config.get("model", {}).get("frozen_adapter") is None
    ):
        raise ConfigurationError(
            "Memory requires Stage1 audio and a frozen Stage1 audio adapter, without Event"
        )


def memory_checkpoint_config(config):
    if not memory_enabled(config):
        return None
    return memory_profile()


def memory_profile():
    return {
        "schema": "memory.fixed-latent.top5.v1",
        "bank_frames": 45,
        "query_chunks": 9,
        "memory_frames_per_chunk": 5,
        "memory_temporal_rope": -1,
        "history_latents": 0,
        "visibility": "own-bank;memory-reads-strict-past-video-w5;clean-causal-prefix.v1",
        "parameterization": "fresh-lora-over-frozen-stage1-audio.v1",
        "sampling": "global-memory-nonmemory-1to1;static-sekai-3to1.v1",
    }
