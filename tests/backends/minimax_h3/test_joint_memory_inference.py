"""Joint AV source-length inference with causal Memory and the Stage2 video sink."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import yaml

from solar.backends import load_backend
from solar.backends.minimax_h3.memory_audio_weights import load_audio_memory, verify_audio_memory
from solar.backends.minimax_h3.memory_inference import save_memory_trace
from solar.backends.minimax_h3.runtime import _base_model_profile, _checkpoint_contract
from solar.checkpoint.store import CheckpointTransaction
from solar.config import load_config
from solar.errors import BackendContractError, ConfigurationError
from tests.backends.minimax_h3.audio_recipes import AUDIO, MEMORY

torch = pytest.importorskip("torch")
RECIPE = AUDIO / "infer-stage2-source-length-audio-memory-sp4.yaml"


def test_audio_memory_recipe_and_overrides():
    template = yaml.safe_load(RECIPE.read_text())
    inference = template["inference"]
    assert template["checkpoint"]["weight_source"] == "ema/live"
    assert inference["memory"]["weight_source"] == "ema/live"
    assert inference["expected_step"] is None and inference["memory"]["expected_step"] is None
    cfg = load_config(RECIPE).mutable_copy()
    backend = load_backend("minimax_h3")
    backend.validate_config(cfg)
    for stage2, memory in (("live", "ema"), ("ema", "live")):
        resolved = load_config(
            RECIPE,
            [f"checkpoint.weight_source={stage2}", f"inference.memory.weight_source={memory}"],
        ).values
        backend.validate_config(resolved)
        assert resolved["checkpoint"]["weight_source"] == stage2
        assert resolved["inference"]["memory"]["weight_source"] == memory
    assert cfg["train"]["student_sink_video_latents"] == 3
    assert cfg["model"]["max_prior_clean_chunks"] == 5
    assert cfg["inference"]["audio"] is True
    for key, value in (("weight_source", "bad"), ("expected_step", 0), ("path", ""), ("top_k", 4)):
        bad = load_config(RECIPE).mutable_copy()
        bad["inference"]["memory"][key] = value
        with pytest.raises(ConfigurationError):
            backend.validate_config(bad)
    cfg["inference"]["memory"]["enabled"] = False
    backend.validate_config(cfg)


def _checkpoint(path, recipe, step, *, window=6):
    cfg = load_config(recipe).mutable_copy()
    cfg["model"]["max_prior_clean_chunks"] = window - 1
    contract = _checkpoint_contract(
        config=cfg,
        encoder_profile=dict(pixel_frames=158, height=768, width=1344),
        silence_profile={},
        base_model={"profile": _base_model_profile(cfg["model"])},
    )

    def state(factor, dtype):
        return {
            "base_model.model.proj.lora_A.weight": torch.eye(2, dtype=dtype),
            "base_model.model.proj.lora_B.weight": torch.eye(2, dtype=dtype) * factor,
        }

    with CheckpointTransaction(path) as tx:
        torch.save({"state": state(2, torch.bfloat16)}, tx.path / "adapter.pt")
        torch.save(
            {"schema": "solarwm.minimax-h3-ema.v1", "shadow": state(5, torch.float32)},
            tx.path / "ema.pt",
        )
        return tx.commit(
            step=step, contract=contract, required_components=("adapter.pt", "ema.pt"), metadata={}
        )


@pytest.mark.parametrize(("source", "delta"), [("live", 2), ("ema", 5)])
def test_stage2_replaces_stage1_before_memory_is_applied(tmp_path, source, delta):
    peft = pytest.importorskip("peft")
    sgf = _checkpoint(tmp_path / "sgf", AUDIO / "stage2-158f-audio-lora384-sp4.yaml", 17)
    mem = _checkpoint(tmp_path / "mem", MEMORY, 9)
    cfg = load_config(RECIPE).mutable_copy()
    cfg["checkpoint"]["resume_from"] = str(sgf.path)
    cfg["inference"]["expected_step"] = sgf.step
    cfg["inference"]["memory"].update(
        path=str(mem.path), expected_step=mem.step, weight_source=source
    )
    base = torch.nn.Sequential()
    base.add_module("proj", torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16))
    base.proj.weight.data.copy_(torch.eye(2) * 3)
    wrapped = peft.get_peft_model(
        base,
        peft.LoraConfig(r=2, lora_alpha=2, target_modules=["proj"]),
        autocast_adapter_dtype=False,
    )
    params = peft.get_peft_model_state_dict(
        wrapped, state_dict=wrapped.state_dict(keep_vars=True), save_embedding_layers=False
    )
    lora = SimpleNamespace(model=wrapped, targets=("proj",), rank=2, parameter_by_key=params)
    name, identity = load_audio_memory(cfg, lora)
    assert name == f"stage2:{cfg['checkpoint']['weight_source']}:step={sgf.step}"
    assert identity["manifest_digest"] == mem.manifest_digest
    assert identity["stage2_manifest_digest"] == sgf.manifest_digest
    assert identity["weight_source"] == source
    x = torch.ones(1, 2, dtype=torch.bfloat16)
    assert torch.equal(base.proj.weight, torch.eye(2) * 8)
    assert torch.equal(wrapped(x), x * (3 + 5 + delta))
    cfg["inference"]["memory"]["expected_step"] = mem.step + 1
    with pytest.raises(BackendContractError, match="Expected step"):
        verify_audio_memory(cfg)
    bad = _checkpoint(tmp_path / "w9", MEMORY, 9, window=9)
    cfg["inference"]["memory"].update(path=str(bad.path), expected_step=mem.step)
    with pytest.raises(BackendContractError, match="W6 Stage1 AV Memory"):
        verify_audio_memory(cfg)


def test_online_av_memory_rollout_is_causal_beyond_ten_chunks(tmp_path, monkeypatch):
    from solar.backends.minimax_h3 import fast_attention, stage2_audio_attention
    from solar.backends.minimax_h3.joint_layout import audio_edge
    from solar.backends.minimax_h3.memory_stage2_rollout import OnlineMemory
    from solar.backends.minimax_h3.stage2_conditions import (
        ConditionedSGFAttention,
        H3ConditionedSGFCore,
        OnlineMemoryInputs,
    )
    from tests.backends.minimax_h3.test_event_stage1 import tiny_model

    def attention(q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)

    monkeypatch.setattr(fast_attention, "attention", attention)
    monkeypatch.setattr(stage2_audio_attention, "_PLAN_ENABLED", True)
    monkeypatch.setattr(stage2_audio_attention, "_KV_WINDOW", True)
    cfg = load_config(RECIPE).mutable_copy()
    model = tiny_model(torch, head_dim=128)
    model.event_enabled = False
    core = H3ConditionedSGFCore(
        model,
        None,
        "cpu",
        cfg["train"],
        latent_height=2,
        latent_width=2,
        camera_translation_transform="linear_d32",
    )
    chunks = 12
    views = torch.eye(4).repeat(1, 1 + chunks * 5, 1, 1)
    views[0, 1:, 0, 3] = torch.arange(5 * chunks) / 100
    K = torch.eye(3).repeat(1, views.shape[1], 1, 1)
    memory = OnlineMemory(torch.linalg.inv(views[0, 1:]).numpy(), K[0, 1:].numpy(), sink_latents=3)
    inputs = OnlineMemoryInputs(
        torch.zeros(1, 3, 5120),
        torch.tensor([1, 0, 1]),
        torch.zeros(1, 1, 96),
        views,
        K,
        memory=memory,
    )
    calls = []

    def check(module, args, kwargs):
        ctrl = kwargs["sgf_attention"]
        j = ctrl.layout.segments[-1][1]
        calls.append(j)
        assert len(memory.bank.chunks) == j
        assert ctrl.sink_rows == 3
        ids = memory.select(j)
        assert isinstance(ctrl, ConditionedSGFAttention) == (j >= 6)
        if len(ids):
            assert ctrl.cache.sink[0][0].shape[1] == 3
            assert len(ids) == (2 if j == 6 else 5)
            assert all(3 <= i < (j - 5) * 5 for i in ids)
            assert torch.equal(ctrl.viewmats[:, 61:], views[:, ids + 1])
            assert ctrl.layout.packed.camera_frames.tolist() == [
                0,
                *range(61, 61 + len(ids)),
                *range(1 + 5 * j, 6 + 5 * j),
            ]

    model.register_forward_pre_hook(check, with_kwargs=True)
    result = core.rollout(
        inputs,
        generator=torch.Generator().manual_seed(1),
        exit_index=3,
        total_chunks=chunks,
        inference_full_length=True,
        output_device="cpu",
    )
    assert calls == [chunk for chunk in range(chunks) for _ in range(5)]
    assert len(memory.records) == chunks
    video, audio = result.clean
    assert torch.equal(torch.cat(memory.bank.chunks, dim=2), video.bfloat16())
    assert audio.shape == (1, 2, audio_edge(chunks), 32)
    assert video.isfinite().all() and audio.isfinite().all()
    save_memory_trace(tmp_path, "example", memory, {"save_bank": False, "sink_video_latents": 3})
    records = json.loads((tmp_path / "example.memory.json").read_text())["records"]
    assert records[6]["memory_latent_indices"] == [4, 3]
    assert records[-1]["cached_chunks_per_layer"] == 5
    assert not (tmp_path / "example.memory-bank.safetensors").exists()
