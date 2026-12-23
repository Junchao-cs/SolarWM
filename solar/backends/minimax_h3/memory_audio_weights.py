"""Use a Stage1 AV Memory delta on the same four-step SGF base as validation."""

from __future__ import annotations

import re

from solar.checkpoint.store import verify_checkpoint_component
from solar.errors import BackendContractError

from .memory_config import memory_profile
from .memory_contract import RETRIEVAL_REVISION
from .stage2_validation import load_adapter_pairs, merge_stage2_matrix, verify_stage2_sgf_adapter


def verify_audio_memory(config):
    """Verify both selected components. The Stage1 training parent is provenance only."""
    from .runtime import _base_model_profile

    checkpoint = config["checkpoint"]
    spec = config["inference"]["memory"]
    stage2 = verify_stage2_sgf_adapter(
        config, checkpoint["resume_from"], checkpoint["weight_source"]
    )
    component = "ema.pt" if spec.get("weight_source") == "ema" else "adapter.pt"
    memory = verify_checkpoint_component(spec["path"], component)
    for saved, recipe in ((stage2, config["inference"]), (memory, spec)):
        step = recipe.get("expected_step")
        if saved.step <= 0 or (step is not None and saved.step != step):
            raise BackendContractError(f"Expected step {step}, got {saved.step} at {saved.path}")
        encoder = saved.contract.extras.get("encoder_profile", {})
        if tuple(encoder.get(k) for k in ("pixel_frames", "height", "width")) != (158, 768, 1344):
            raise BackendContractError("Expected H3 AV 158f 768p encoder profile")

    contract = memory.contract
    extras = contract.extras
    base = dict(extras.get("base_model", {}).get("profile", {}))
    parent = base.pop("frozen_adapter", {})
    audio = extras.get("audio", {})
    if (
        contract.family != stage2.contract.family
        or contract.stage != "stage1"
        or contract.causal_mode != "teacher_forcing"
        or contract.objective != "flow_matching"
        or contract.objective_variant != "data_ward_velocity"
        or contract.parameterization != stage2.contract.parameterization
        or contract.data_generation != stage2.contract.data_generation
        or contract.camera_translation_transform != stage2.contract.camera_translation_transform
        or base != _base_model_profile(config["model"])
        or parent.get("stage") != "stage1"
        or parent.get("weight_source") not in ("live", "ema")
        or not re.fullmatch(r"[0-9a-f]{64}", str(parent.get("manifest_digest", "")))
        or audio.get("profile") != config["data"]["av"]["profile"]
        or audio.get("sampler") != "joint-stage1-fm.v1"
        or extras.get("memory") != memory_profile()
        or extras.get("event") is not None
        or extras.get("window_chunks") != 6
        or extras.get("chunk_latents") != 5
        or extras.get("target_latents") != 45
        or extras.get("rollout_latents") != 50
        or extras.get("student_rope_mode") != "native_absolute"
    ):
        raise BackendContractError("Expected a W6 Stage1 AV Memory LoRA over frozen Stage1")
    return stage2, memory


def load_audio_memory(config, lora):
    """Merge SGF into H3 in FP32 and put only the Memory delta in the active PEFT slot."""
    import torch

    from .lora import adapter_state_as_released
    from .source_length_cache import file_sha256

    stage2, memory = verify_audio_memory(config)
    base = lora.model.get_base_model()
    with torch.no_grad():
        for name, pair in load_adapter_pairs(stage2, lora).items():
            weight = base.get_submodule(name).weight
            merge_stage2_matrix(weight, name, pair, weight.float())
        parameters = adapter_state_as_released(lora.parameter_by_key)
        for name, pair in load_adapter_pairs(memory, lora).items():
            for side, value in zip("AB", pair, strict=True):
                target = parameters[f"{name}.lora_{side}.weight"]
                if value.shape != target.shape:
                    raise BackendContractError(f"Memory LoRA shape differs: {name}")
                target.copy_(value)

    spec = config["inference"]["memory"]
    identity = dict(
        schema="solarwm.h3-joint-memory-transfer.v1",
        enabled=True,
        step=memory.step,
        weight_source=spec.get("weight_source", "live"),
        adapter_sha256=file_sha256(memory.path / memory.files[0].path),
        manifest_digest=memory.manifest_digest,
        trained_parent=memory.contract.extras["base_model"]["profile"]["frozen_adapter"],
        stage2_step=stage2.step,
        stage2_weight_source=config["checkpoint"]["weight_source"],
        stage2_manifest_digest=stage2.manifest_digest,
        composition="H3 + Stage2 SGF LoRA + Memory LoRA, unit scales",
        retrieval_revision=RETRIEVAL_REVISION,
        recent_chunks=5,
        top_k=5,
        sink_video_latents=3,
        memory_temporal_rope=-1,
        save_bank=spec.get("save_bank", True),
    )
    return f"stage2:{identity['stage2_weight_source']}:step={stage2.step}", identity
