"""Event and Memory adapters can be validated on a temporary joint SGF base."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from solar.backends.minimax_h3.config import validate_h3_config
from solar.backends.minimax_h3.runtime import (
    H3TrainingRuntime,
    _base_model_profile,
    _checkpoint_contract,
)
from solar.backends.minimax_h3.stage2_validation import (
    stage2_validation,
    verify_stage2_validation_assets,
)
from solar.checkpoint.store import CheckpointTransaction
from solar.config import load_config
from solar.errors import BackendContractError, ConfigurationError
from tests.backends.minimax_h3.audio_recipes import AUDIO, EVENT, MEMORY, STAGE1

torch = pytest.importorskip("torch")
STAGE2 = AUDIO / "stage2-158f-audio-lora384-sp4.yaml"


def _config(recipe, path, source=None):
    overrides = [f"validation.stage2_adapter.path={path}"]
    if source is not None:
        overrides.append(f"validation.stage2_adapter.weight_source={source}")
    return load_config(recipe, overrides).mutable_copy()


@pytest.mark.parametrize("recipe", [EVENT, MEMORY])
def test_four_step_validation_requires_a_stage2_path_at_launch(recipe):
    original = load_config(recipe).mutable_copy()
    validate_h3_config(original)
    assert original["distributed"]["world_size"] == 128
    assert original["distributed"]["sequence_parallel_size"] == 2
    assert original["train"]["gradient_accumulation_steps"] == 1
    assert original["train"]["global_batch_size"] == 64
    assert original["checkpoint"]["save_every_steps"] == 200
    assert original["validation"]["validate_every_steps"] == 200
    assert original["validation"]["num_inference_steps"] == 4
    assert original["validation"]["stage2_adapter"]["path"] is None
    with pytest.raises(ConfigurationError, match=r"validation\.stage2_adapter\.path"):
        H3TrainingRuntime(original)
    cfg = _config(recipe, "checkpoint")
    validate_h3_config(cfg)
    assert cfg["validation"]["num_inference_steps"] == 4
    assert cfg["validation"]["stage2_adapter"] == {"path": "checkpoint", "weight_source": "ema"}
    assert cfg["train"] == original["train"]
    assert cfg["model"] == original["model"]
    assert cfg["model"]["max_prior_clean_chunks"] == 5
    assert not cfg["train"].get("student_sink_video_latents")
    assert cfg["train"]["inverse_cfg"]["enabled"]
    for key, value in (("path", ""), ("step", 3), ("weight_source", "bad")):
        bad = _config(recipe, "checkpoint")
        bad["validation"]["stage2_adapter"][key] = value
        with pytest.raises(ConfigurationError, match="stage2_adapter"):
            validate_h3_config(bad)
    with pytest.raises(ConfigurationError, match="stage2_adapter"):
        validate_h3_config(_config(STAGE1, "checkpoint"))


def _checkpoint(path, **overrides):
    cfg = load_config(STAGE2).mutable_copy()
    cfg["train"].update(overrides)
    contract = _checkpoint_contract(
        config=cfg,
        encoder_profile={},
        silence_profile={},
        base_model={"profile": _base_model_profile(cfg["model"])},
    )

    def state(value):
        return {
            "base_model.model.proj.lora_A.weight": torch.eye(2),
            "base_model.model.proj.lora_B.weight": torch.eye(2) * value,
        }

    with CheckpointTransaction(path) as tx:
        torch.save({"state": state(1)}, tx.path / "adapter.pt")
        torch.save({"schema": "solarwm.minimax-h3-ema.v1", "shadow": state(2)}, tx.path / "ema.pt")
        return tx.commit(
            step=17, contract=contract, required_components=("adapter.pt", "ema.pt"), metadata={}
        )


@pytest.mark.parametrize(
    "change",
    [{"student_sink_video_latents": 0}, {"local_window_camera": True}, {"num_denoising_steps": 8}],
)
def test_incompatible_stage2_validation_base_is_rejected(tmp_path, change):
    saved = _checkpoint(tmp_path / "source", **change)
    with pytest.raises(BackendContractError, match="Stage2 validation checkpoint"):
        verify_stage2_validation_assets(_config(MEMORY, saved.path))


def _swap_worker(rank, tmp):
    from datetime import timedelta

    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    from solar.backends.minimax_h3.stage2_conditions import H3ConditionedSGFCore

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(2, 2, bias=False)
            self.proj.weight.requires_grad_(False)
            self.proj.weight.copy_(torch.eye(2) * 9)
            self.adapter = torch.nn.Parameter(torch.ones(2))

        def forward(self, x):
            return self.proj(x) + self.adapter

    dist.init_process_group(
        "gloo",
        init_method=(tmp / "init").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        model = Tiny()
        adapter = model.adapter
        wrapped = FSDP(
            model, device_id=torch.device("cpu"), use_orig_params=True, ignored_states=[adapter]
        )
        previous = object()
        x = torch.ones(1, 2)
        wrapped(x).sum().backward()
        original = wrapped(x).detach()
        before = wrapped._handle.flat_param.detach().clone()
        for recipe, source, value in [(MEMORY, "ema", 2), (EVENT, "live", 1)]:
            cfg = _config(recipe, tmp / "source", source)
            cfg["model"]["checkpoint_path"] = str(tmp)
            runtime = SimpleNamespace(
                model=wrapped,
                config=cfg,
                model_cfg=cfg["model"],
                dist=dist,
                device="cpu",
                lora=SimpleNamespace(targets=("proj",), rank=2),
                topology=SimpleNamespace(raw_world_size=2, raw_rank=rank),
                silence=None,
                core=previous,
                validation_base=verify_stage2_validation_assets(cfg),
            )
            for fail in (False, True):
                try:
                    with stage2_validation(runtime), torch.no_grad():
                        assert isinstance(runtime.core, H3ConditionedSGFCore)
                        assert runtime.core.student_sink_video_latents == 3
                        torch.testing.assert_close(wrapped(x), x * (3 + value + 1))
                        if fail:
                            raise InterruptedError("validation interrupted")
                except InterruptedError:
                    assert fail
                assert runtime.core is previous
                assert torch.equal(wrapped._handle.flat_param, before)
                with torch.no_grad():
                    assert torch.equal(wrapped(x), original)
                assert torch.equal(adapter.grad, torch.ones(2))
                assert torch.equal(adapter, torch.ones(2))
        if rank == 0:
            runtime.config = _config(MEMORY, tmp / "source", "ema")
            runtime.validation_base = verify_stage2_validation_assets(runtime.config)
        with (
            pytest.raises(BackendContractError, match="differ across ranks"),
            stage2_validation(runtime),
        ):
            pytest.fail("inconsistent Stage2 weights were applied")
        assert torch.equal(wrapped._handle.flat_param, before)
    finally:
        dist.destroy_process_group()


def test_two_rank_validation_restores_stage1_on_success_and_failure(tmp_path):
    from safetensors.torch import save_file

    _checkpoint(tmp_path / "source")
    base = tmp_path / "transformer"
    base.mkdir()
    save_file({"proj.weight": torch.eye(2) * 3}, base / "shard.safetensors")
    (base / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"proj.weight": "shard.safetensors"}})
    )
    torch.multiprocessing.spawn(_swap_worker, args=(tmp_path,), nprocs=2)


@pytest.mark.parametrize("recipe", [EVENT, MEMORY])
def test_conditioned_sgf_rollout_keeps_onset_bank_and_sink(recipe, monkeypatch):
    from solar.backends.minimax_h3 import fast_attention
    from solar.backends.minimax_h3.memory_data import MemoryCondition
    from solar.backends.minimax_h3.stage2_conditions import (
        ConditionedSGFAttention,
        H3ConditionedSGFCore,
    )
    from solar.data.event import EventCondition
    from tests.backends.minimax_h3.test_event_stage1 import tiny_model
    from tests.backends.minimax_h3.test_stage1_audio import fixture

    def attention(q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)

    monkeypatch.setattr(fast_attention, "attention", attention)
    torch.manual_seed(8)
    cfg = load_config(STAGE2).values
    model = tiny_model(torch, head_dim=128)
    model.event_enabled = recipe == EVENT
    _, _, _, batch = fixture("flow_matching")
    if recipe == EVENT:
        batch.source_frame_indices = torch.arange(158)
        batch.event = EventCondition(torch.randn(3, 5120), 51, "event")
        changed = batch.event.embeddings
        onset = 3
    else:
        views = torch.eye(4).repeat(93, 1, 1)
        views[1:46, 0, 3] = -1
        views[46:, 0, 3] = torch.arange(47)
        batch.memory = MemoryCondition(
            torch.randn(24, 45, 2, 2), views, torch.eye(3).repeat(93, 1, 1), "bank"
        )
        changed = batch.memory.latents[:, 35:40]
        onset = 7
    core = H3ConditionedSGFCore(
        model,
        None,
        "cpu",
        cfg["train"],
        latent_height=2,
        latent_width=2,
        camera_translation_transform=cfg["model"]["camera_translation_transform"],
    )
    calls = []

    def check(module, args, kwargs):
        ctrl = kwargs["sgf_attention"]
        chunk = ctrl.layout.segments[-1][1]
        calls.append(chunk)
        assert ctrl.sink_video_latents == 3 and not ctrl.local_window_camera
        assert ctrl.camera_translation_transform == "linear_d32"
        if chunk >= 6:
            assert ctrl.cache.sink[0][0].shape[1] == 3
        if recipe == EVENT:
            assert ("event_indices" in kwargs) == (chunk >= onset)
        else:
            assert isinstance(ctrl, ConditionedSGFAttention) == (chunk < 9)
            assert ctrl.viewmats[0, 1, 0, 3] == 0
            assert ctrl.viewmats[0, 50, 0, 3] == 46

    model.register_forward_pre_hook(check, with_kwargs=True)
    result = core.generate(batch, noise_seed=1, num_inference_steps=4)
    assert calls == [chunk for chunk in range(10) for _ in range(5)]
    assert result.video.shape == (1, 24, 47, 2, 2) and result.audio_rows.shape == (1, 526, 32)
    assert result.video.isfinite().all() and result.audio_rows.isfinite().all()
    changed.mul_(-1)
    other = core.generate(batch, noise_seed=1, num_inference_steps=4)
    assert torch.equal(result.video[:, :, : 5 * onset], other.video[:, :, : 5 * onset])
    assert not torch.equal(result.video[:, :, 5 * onset :], other.video[:, :, 5 * onset :])
