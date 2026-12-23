"""Temporarily replace the frozen Stage1 base during Event/Memory validation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

from solar.checkpoint.store import verify_checkpoint_component
from solar.errors import BackendContractError, ConfigurationError


def validate_stage2_validation_spec(config, *, require_path=False) -> bool:
    """Resolve the validation mode while allowing an unbound path in portable templates."""
    from .audio import audio_enabled
    from .event_config import event_enabled
    from .memory_config import memory_enabled

    validation = config.get("validation", {})
    spec = validation.get("stage2_adapter")
    if spec is None:
        return False
    if (
        not isinstance(spec, Mapping)
        or set(spec) - {"path", "weight_source"}
        or "path" not in spec
        or spec.get("weight_source", "ema") not in ("ema", "live")
    ):
        raise ConfigurationError("validation.stage2_adapter accepts path and weight_source")
    train = config["train"]
    path = spec["path"]
    if path is None:
        if validation.get("num_inference_steps") != 4 or train["objective"] != "flow_matching":
            return False
        if require_path:
            raise ConfigurationError(
                "Set validation.stage2_adapter.path to the Stage2 checkpoint directory "
                "for four-step SGF validation"
            )
    elif not isinstance(path, str) or not path.strip():
        raise ConfigurationError("validation.stage2_adapter.path must be a checkpoint directory")
    if (
        config["action"] != "train"
        or not audio_enabled(config)
        or not (event_enabled(config) or memory_enabled(config))
        or train["stage"] != "stage1"
        or train["objective"] != "flow_matching"
        or validation.get("num_inference_steps") != 4
    ):
        raise ConfigurationError(
            "validation.stage2_adapter requires a checkpoint directory and four-step "
            "validation during Event or Memory Stage1 flow matching"
        )
    return True


def verify_stage2_validation_assets(config):
    if not validate_stage2_validation_spec(config, require_path=True):
        raise ConfigurationError("Stage2 validation is disabled")
    spec = config["validation"]["stage2_adapter"]
    return verify_stage2_sgf_adapter(config, spec["path"], spec.get("weight_source", "ema"))


def verify_stage2_sgf_adapter(config, path, source):
    """Shared Stage2 base contract for conditioned validation and source-length inference."""
    from .runtime import _base_model_profile

    component = "ema.pt" if source == "ema" else "adapter.pt"
    saved = verify_checkpoint_component(path, component)
    contract = saved.contract
    extra = contract.extras
    train = extra.get("training_profile", {})
    model = {
        k: v
        for k, v in config["model"].items()
        if k not in ("frozen_adapter", "training_assistant")
    }
    if (
        contract.family != "minimax_h3"
        or contract.stage != "stage2"
        or contract.causal_mode != "self_gradient_forcing"
        or contract.objective != "flow_matching"
        or contract.data_generation != config["data"]["preencode_version"]
        or contract.parameterization != "peft-lora-r384-alpha384"
        or contract.camera_translation_transform != model["camera_translation_transform"]
        or extra.get("base_model", {}).get("profile") != _base_model_profile(model)
        or extra.get("student_rope_mode") != "sliding_local"
        or extra.get("window_chunks") != 6
        or extra.get("chunk_latents") != 5
        or extra.get("target_latents") != 47
        or extra.get("rollout_latents") != 50
        or extra.get("audio", {}).get("profile") != config["data"]["av"]["profile"]
        or extra.get("audio", {}).get("sampler") != "joint-sgf-raw-kv-sliding-local.v1"
        or train.get("num_denoising_steps") != 4
        or train.get("local_window_camera", False) is not False
        or train.get("student_sink_video_latents") != 3
    ):
        raise BackendContractError("incompatible Stage2 validation checkpoint for W6 Sink3 SGF")
    return saved


def load_adapter_pairs(saved, lora):
    import torch

    from .lora import adapter_state_as_released
    from .weights import canonical_lora_key

    component = saved.files[0].path
    payload = torch.load(saved.path / component, map_location="cpu", weights_only=True, mmap=True)
    ema = component == "ema.pt"
    if ema and payload.get("schema") != "solarwm.minimax-h3-ema.v1":
        raise BackendContractError("invalid H3 adapter EMA schema")
    state = payload.get("shadow" if ema else "state")
    if not isinstance(state, Mapping):
        raise BackendContractError("missing H3 adapter tensors")
    released = adapter_state_as_released({canonical_lora_key(k): v for k, v in state.items()})
    pairs = {}
    for name in lora.targets:
        a, b = (released.get(f"{name}.lora_{side}.weight") for side in "AB")
        if (
            not all(
                torch.is_tensor(x)
                and x.ndim == 2
                and x.dtype in (torch.float32, torch.bfloat16)
                and bool(torch.isfinite(x).all())
                for x in (a, b)
            )
            or a.shape[0] != lora.rank
            or b.shape[1] != lora.rank
        ):
            raise BackendContractError(f"invalid H3 LoRA pair: {name}")
        pairs[name] = (a, b)
    if not pairs or len(state) != 2 * len(pairs):
        raise BackendContractError("unexpected H3 LoRA keys")
    return pairs


def _base_name(name):
    for prefix in ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module."):
        name = name.replace(prefix, "")
    return (
        name.removeprefix("base_model.model.").removesuffix(".weight").removesuffix(".base_layer")
    )


def _load_replacement(runtime):
    saved = verify_stage2_validation_assets(runtime.config)
    if (saved.manifest_digest, saved.files) != (
        runtime.validation_base.manifest_digest,
        runtime.validation_base.files,
    ):
        raise BackendContractError("Stage2 validation checkpoint changed during training")
    pairs = load_adapter_pairs(saved, runtime.lora)
    root = Path(runtime.model_cfg["checkpoint_path"]) / runtime.model_cfg["transformer_subfolder"]
    index = json.loads((root / "diffusion_pytorch_model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    shards = {name: root / index[name + ".weight"] for name in pairs}
    if not all(path.is_file() for path in set(shards.values())):
        raise BackendContractError("missing original H3 base shard for Stage2 validation")
    return pairs, shards


def _replace_matrix(weight, name, pair, shard):
    """Start from the original H3 matrix so the Stage1 delta is never applied twice."""
    import torch
    from safetensors import safe_open

    with safe_open(str(shard), framework="pt", device="cpu") as source:
        base = source.get_tensor(name + ".weight").to(weight.device, torch.float32)
    merge_stage2_matrix(weight, name, pair, base)


def merge_stage2_matrix(weight, name, pair, base):
    """Merge once into the original H3 matrix, with the same rounding on both routes."""
    import torch

    a, b = pair
    if (
        base.shape != weight.shape
        or (b.shape[0], a.shape[1]) != weight.shape
        or weight.requires_grad
    ):
        raise BackendContractError(f"invalid frozen H3 validation matrix: {name}")
    # Both SGF and Stage1 use alpha == rank.
    delta = b.to(weight.device, torch.float32) @ a.to(weight.device, torch.float32)
    merged = (base + delta).to(weight.dtype)
    if not bool(torch.isfinite(merged).all()):
        raise BackendContractError(f"non-finite Stage2 validation matrix: {name}")
    weight.copy_(merged)


@contextmanager
def _temporary_base(runtime, pairs, shards):
    """Swap only frozen FSDP units. The trainable Event/Memory LoRA is ignored by FSDP."""
    import torch
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp._runtime_utils import _reshard

    from .runtime import _collective_call

    units = []
    for prefix, unit in runtime.model.named_modules():
        if not isinstance(unit, FSDP) or unit._handle is None:
            continue
        param = unit._handle.flat_param
        if param.requires_grad:
            raise BackendContractError("Stage2 validation requires frozen FSDP shards")
        targets = {}
        for info in param._param_infos:
            if info.param_name == "weight":
                name = _base_name(".".join(filter(None, (prefix, info.module_name, "weight"))))
                if name in pairs:
                    targets[name] = info.module
        if targets:
            units.append((unit, targets, param.detach().to("cpu", copy=True)))
    if {name for _, targets, _ in units for name in targets} != set(pairs):
        raise BackendContractError("Stage2 validation LoRA targets differ from the frozen base")

    def apply_weights():
        # Keep entering the same FSDP collectives even if a local shard read fails.
        failure = None
        for unit, targets, _ in units:
            with FSDP.summon_full_params(unit, writeback=True, recurse=False), torch.no_grad():
                if failure is None:
                    try:
                        for name, module in targets.items():
                            _replace_matrix(module.weight, name, pairs[name], shards[name])
                    except Exception as exc:
                        failure = exc
        if failure is not None:
            raise failure
        return True

    def restore():
        # Root FSDP can retain a full token-refiner buffer after a no-grad forward.
        # Discard it before copying back the original, already rounded, local shards.
        with torch.no_grad():
            for unit, _, backup in units:
                handle = unit._handle
                if handle.uses_sharded_strategy:
                    _reshard(unit, handle, True)
                param = handle.flat_param
                if param.shape != backup.shape:
                    raise BackendContractError("Stage2 validation base did not reshard")
                param.copy_(backup)
                if not torch.equal(param.detach().cpu(), backup):
                    raise BackendContractError("failed to restore frozen Stage1 shards exactly")
        return True

    try:
        _collective_call(
            apply_weights, dist=runtime.dist, topology=runtime.topology, label="Stage2 base swap"
        )
        yield
    finally:
        _collective_call(
            restore, dist=runtime.dist, topology=runtime.topology, label="Stage1 base restoration"
        )


@contextmanager
def stage2_validation(runtime):
    from .runtime import _collective_call
    from .stage2_conditions import H3ConditionedSGFCore

    pairs, shards = _collective_call(
        lambda: _load_replacement(runtime),
        dist=runtime.dist,
        topology=runtime.topology,
        label="Stage2 validation weights",
    )
    saved = runtime.validation_base
    if runtime.dist.is_initialized():
        identities = [None] * runtime.topology.raw_world_size
        runtime.dist.all_gather_object(identities, (saved.manifest_digest, saved.files[0].path))
        if len(set(identities)) != 1:
            raise BackendContractError("Stage2 validation weights differ across ranks")
    # SGF uses its own video/audio schedule and sink. Never modify the Stage1 train mapping.
    core = H3ConditionedSGFCore(
        runtime.model,
        runtime.silence,
        runtime.device,
        saved.contract.extras["training_profile"],
        camera_translation_transform=saved.contract.camera_translation_transform,
        latent_height=runtime.model_cfg["latent_height"],
        latent_width=runtime.model_cfg["latent_width"],
    )
    previous = runtime.core
    with _temporary_base(runtime, pairs, shards):
        runtime.core = core
        try:
            yield
        finally:
            runtime.core = previous
