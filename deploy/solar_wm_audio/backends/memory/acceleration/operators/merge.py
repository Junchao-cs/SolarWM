"""Fuse both main-block deltas before rounding the original H3 weight once."""

import torch

from solar.backends.minimax_h3.lora import H3_LORA_SUFFIXES
from solar.backends.minimax_h3.memory_audio_weights import verify_audio_memory
from solar.backends.minimax_h3.memory_contract import RETRIEVAL_REVISION
from solar.backends.minimax_h3.source_length_cache import file_sha256
from solar.backends.minimax_h3.stage2_validation import load_adapter_pairs, merge_stage2_matrix

from ..compile.projections import check_adapters


def fuse(layer, stage, memory, method, witness):
    base = layer.get_base_layer()
    weight = base.weight
    if (
        type(base) is not torch.nn.Linear
        or layer.fan_in_fan_out
        or layer.use_dora.get("default", False)
        or weight.requires_grad
    ):
        raise ValueError("Expected frozen main linear")
    factors = []
    for a, b in (stage, memory):
        if a.shape != (384, weight.size(1)) or b.shape != (weight.size(0), 384):
            raise ValueError("Adapter shape mismatch")
        # Old implementation loaded both factors into BF16 PEFT slots.
        dtype = torch.float32 if method == "ema32" else torch.bfloat16
        factors.append((a.to(weight.device, dtype).float(), b.to(weight.device, dtype).float()))
    (a, b), (ma, mb) = factors
    for start in range(0, len(weight), 256):
        rows = slice(start, start + 256)
        accum = weight[rows].float()
        accum.addmm_(b[rows], a)
        if start == 0 and witness is not None:
            half = accum.bfloat16()
            twice = half.float().addmm_(mb[rows], ma).bfloat16()
        if method == "twice":
            accum = accum.bfloat16().float()
        accum.addmm_(mb[rows], ma)
        weight[rows].copy_(accum)
        if start == 0 and witness is not None:
            witness.append(
                torch.stack(
                    (
                        (half != weight[rows]).sum(),
                        (twice != weight[rows]).sum(),
                        half.new_tensor(half.numel(), dtype=torch.long),
                    )
                )
            )
    if not torch.isfinite(weight).all():
        raise FloatingPointError("Nonfinite merged weight")
    return base


@torch.no_grad()
def load_fused(config, lora, method):
    if method not in {"once", "ema32", "twice"}:
        raise ValueError(method)
    stage2, memory = verify_audio_memory(config)
    base = lora.model.get_base_model()
    check_adapters(base)
    sgf = load_adapter_pairs(stage2, lora)
    mem = load_adapter_pairs(memory, lora)
    main = {f"transformer_blocks.{i}.{path}" for i in range(50) for path in H3_LORA_SUFFIXES}
    refiners = {
        f"token_refiner.refiner_blocks.{i}.{path}" for i in range(2) for path in H3_LORA_SUFFIXES
    }
    if set(sgf) != main | refiners or set(mem) != set(sgf) or len(main) != 300:
        raise ValueError("Unexpected AV LoRA targets")
    if len({base.get_submodule(key).weight.data_ptr() for key in sgf}) != 312:
        raise ValueError("Aliased AV weights")
    for key in sorted(refiners):
        layer = base.get_submodule(key)
        merge_stage2_matrix(layer.weight, key, sgf[key], layer.weight.float())
        for slot, value in zip((layer.lora_A, layer.lora_B), mem[key], strict=True):
            target = slot["default"].weight
            if value.shape != target.shape:
                raise ValueError(key)
            target.copy_(value)
    precision = torch.backends.cuda.matmul.fp32_precision
    witness = []
    try:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        for key in sorted(main):
            parent, leaf = key.rsplit(".", 1)
            layer = base.get_submodule(key)
            linear = fuse(layer, sgf[key], mem[key], method, witness)
            setattr(base.get_submodule(parent), leaf, linear)
    finally:
        torch.backends.cuda.matmul.fp32_precision = precision
    evidence = torch.stack(witness)
    if not (evidence[:, 0] > 0).all():
        raise ValueError("Missing Memory contribution to a main projection")
    if torch.distributed.get_rank() == 0:
        print(
            "fusion",
            method,
            len(witness),
            "main, first 256 rows per layer:",
            "changed from SGF, changed from twice-rounded, total",
            evidence.sum(0).tolist(),
            flush=True,
        )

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
