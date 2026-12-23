"""A pinned audio task LoRA becomes the frozen base of a fresh Event/Memory LoRA."""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest

from solar.backends.minimax_h3.artifacts import h3_encoder_contract
from solar.backends.minimax_h3.frozen_adapter import _source_values, merge_frozen_adapter
from solar.backends.minimax_h3.runtime import _base_model_profile, _checkpoint_contract
from solar.checkpoint import CheckpointTransaction, assert_resume_compatible
from solar.config import load_config
from solar.errors import BackendContractError, CheckpointError
from tests.backends.minimax_h3.audio_recipes import EVENT, MEMORY, STAGE1, cfg_adapter


def contract(config):
    profile = h3_encoder_contract(
        audio_enabled=True,
        audio_vae={
            "schema": "solar.h3-audio-vae.v1",
            "files": {"config.json": "a" * 64, "model.safetensors": "b" * 64},
        },
    ).as_dict()
    return _checkpoint_contract(
        config=config,
        encoder_profile=profile,
        silence_profile={},
        base_model={"profile": _base_model_profile(config["model"])},
    )


def source_checkpoint(tmp_path, *, source="ema", source_contract=None, values=None, recipe=EVENT):
    torch = pytest.importorskip("torch")
    config = load_config(recipe).mutable_copy()
    values = values or {
        "base_model.model.proj.lora_A.default.weight": torch.full((384, 3), 0.01),
        "base_model.model.proj.lora_B.default.weight": torch.full((2, 384), 0.02),
    }
    with CheckpointTransaction(tmp_path / "audio") as tx:
        torch.save({"state": values}, tx.path / "adapter.pt")
        torch.save(
            {
                "schema": "solarwm.minimax-h3-ema.v1",
                "shadow": {k: v * 2 for k, v in values.items()},
            },
            tx.path / "ema.pt",
        )
        saved = tx.commit(
            step=10,
            contract=source_contract or contract(load_config(STAGE1).values),
            required_components=("adapter.pt", "ema.pt"),
            metadata={},
        )
    config["model"]["frozen_adapter"].update(
        path=str(saved.path), manifest_digest=saved.manifest_digest, weight_source=source
    )
    return config


@pytest.mark.parametrize("source", ["live", "ema"])
@pytest.mark.parametrize("assistant", [True, False])
@pytest.mark.parametrize("route", ["event", "memory"])
def test_merge_uses_selected_source_and_only_fresh_lora_is_trainable(
    tmp_path, monkeypatch, source, assistant, route
):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    recipe = MEMORY if route == "memory" else EVENT
    config = source_checkpoint(tmp_path, source=source, recipe=recipe)
    if assistant:
        config["train"]["inverse_cfg"]["enabled"] = False
        config["model"]["training_assistant"] = cfg_adapter()
    model = torch.nn.Sequential()
    model.add_module("proj", torch.nn.Linear(3, 2, bias=False))
    original = model.proj.weight.detach().clone()
    values = _source_values(config=config)
    monkeypatch.setattr(
        "solar.backends.minimax_h3.lora.discover_h3_lora_targets", lambda _: ("proj",)
    )
    merge_frozen_adapter(model=model, config=config)
    a, b = (values[f"base_model.model.proj.lora_{side}.weight"] for side in "AB")
    torch.testing.assert_close(model.proj.weight, original + b @ a, rtol=0, atol=0)
    assert not any(p.requires_grad for p in model.parameters())
    with pytest.raises(BackendContractError, match="already merged"):
        merge_frozen_adapter(model=model, config=config)
    wrapped = peft.get_peft_model(
        model, peft.LoraConfig(r=384, lora_alpha=384, target_modules=["proj"])
    )
    inputs = torch.randn(4, 3)
    torch.testing.assert_close(wrapped(inputs), inputs @ (original + b @ a).T)
    if assistant:
        from solar.runtime.auxiliary_lora import attach_auxiliary_lora

        control = attach_auxiliary_lora(
            model=wrapped.get_base_model(),
            pairs={"proj": {"A": torch.ones(1, 3), "B": torch.ones(2, 1)}},
            scale=1.0,
        )
        with control.disabled():
            torch.testing.assert_close(wrapped(inputs), inputs @ (original + b @ a).T)
    trained = {name: p for name, p in wrapped.named_parameters() if p.requires_grad}
    assert set(trained) == {f"base_model.model.proj.lora_{side}.default.weight" for side in "AB"}
    frozen = {
        name: p.detach().clone() for name, p in wrapped.named_parameters() if not p.requires_grad
    }
    before = {name: p.detach().clone() for name, p in trained.items()}
    optimizer = torch.optim.AdamW(trained.values(), lr=1e-3)
    wrapped(inputs).square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in trained.values())
    assert model.proj.base_layer.weight.grad is None
    optimizer.step()
    for name, parameter in wrapped.named_parameters():
        if name in frozen:
            assert parameter.grad is None
            torch.testing.assert_close(parameter, frozen[name], rtol=0, atol=0)
    assert any(not torch.equal(parameter, before[name]) for name, parameter in trained.items())


@pytest.mark.parametrize("recipe", [EVENT, MEMORY], ids=["event", "memory"])
@pytest.mark.parametrize("parent_window", [6, 9])
def test_frozen_parent_does_not_change_stage1_window(tmp_path, recipe, parent_window):
    parent = load_config(STAGE1, [f"model.max_prior_clean_chunks={parent_window - 1}"])
    config = source_checkpoint(tmp_path, recipe=recipe, source_contract=contract(parent.values))
    assert _source_values(config=config)
    assert contract(config).extras["window_chunks"] == 6
    assert "student_sink_video_latents" not in config["train"]


@pytest.mark.parametrize(
    "mutation", ["stage", "event", "memory", "window", "camera", "base", "audio", "manifest"]
)
def test_incompatible_source_is_rejected_before_merge(tmp_path, mutation):
    saved = contract(load_config(STAGE1).values)
    extras = copy.deepcopy(saved.extras)
    if mutation == "stage":
        saved = replace(saved, stage="stage0p5")
    elif mutation == "event":
        extras["event"] = {"schema": "solar.h3-event-causal.v4"}
    elif mutation == "memory":
        extras["memory"] = {"schema": "memory.fixed-latent.top5.v1"}
    elif mutation == "window":
        extras["window_chunks"] = 7
    elif mutation == "camera":
        saved = replace(saved, camera_translation_transform="logd4")
    elif mutation == "base":
        extras["base_model"]["profile"]["revision"] = "different"
    elif mutation == "audio":
        extras["audio"]["loss_weight"] = 0.3
    config = source_checkpoint(tmp_path, source_contract=replace(saved, extras=extras))
    if mutation == "manifest":
        config["model"]["frozen_adapter"]["manifest_digest"] = "0" * 64
    with pytest.raises(BackendContractError):
        _source_values(config=config)


@pytest.mark.parametrize("mutation", ["missing", "extra", "shape", "nan", "overflow"])
def test_malformed_lora_never_changes_base(tmp_path, monkeypatch, mutation):
    torch = pytest.importorskip("torch")
    values = {
        "base_model.model.proj.lora_A.weight": torch.ones(384, 3),
        "base_model.model.proj.lora_B.weight": torch.ones(2, 384),
    }
    if mutation == "missing":
        del values["base_model.model.proj.lora_B.weight"]
    elif mutation == "extra":
        values["time_gate"] = torch.ones(1)
    elif mutation == "shape":
        values["base_model.model.proj.lora_A.weight"] = torch.ones(383, 3)
    elif mutation == "overflow":
        for value in values.values():
            value.fill_(1e30)
    else:
        values["base_model.model.proj.lora_A.weight"][0, 0] = float("nan")
    config = source_checkpoint(tmp_path, values=values)
    model = torch.nn.Sequential()
    model.add_module("proj", torch.nn.Linear(3, 2, bias=False))
    original = model.proj.weight.detach().clone()
    monkeypatch.setattr(
        "solar.backends.minimax_h3.lora.discover_h3_lora_targets", lambda _: ("proj",)
    )
    with pytest.raises(BackendContractError):
        merge_frozen_adapter(model=model, config=config)
    assert torch.equal(model.proj.weight, original)


@pytest.mark.parametrize("route", ["event", "memory"])
def test_resume_binds_source_and_conditioning_semantics_but_allows_relocated_source(route):
    config = load_config(MEMORY if route == "memory" else EVENT).mutable_copy()
    expected = contract(config)
    if route == "event":
        assert expected.extras["event"]["type_embedding"] == "none"
        assert expected.extras["event"]["time_embedding"] == "none"
    else:
        assert expected.extras["memory"]["memory_temporal_rope"] == -1
        assert expected.extras["memory"]["memory_frames_per_chunk"] == 5
    moved = copy.deepcopy(config)
    moved["model"]["frozen_adapter"]["path"] = "/different/mount/audio"
    assert_resume_compatible(expected, contract(moved))
    for field, value in (("weight_source", "live"), ("manifest_digest", "1" * 64)):
        changed = copy.deepcopy(config)
        changed["model"]["frozen_adapter"][field] = value
        with pytest.raises(CheckpointError):
            assert_resume_compatible(expected, contract(changed))
    with pytest.raises(CheckpointError):
        assert_resume_compatible(expected, contract(load_config(STAGE1).values))
