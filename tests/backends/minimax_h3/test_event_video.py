"""Video Event preserves v1 AnyFlow while training only a fresh adapter."""

from dataclasses import replace

import numpy as np
import pytest

from solar.backends.minimax_h3.artifacts import h3_encoder_contract
from solar.backends.minimax_h3.config import validate_h3_config
from solar.backends.minimax_h3.event_video import event_video_layout
from solar.backends.minimax_h3.frozen_adapter import _source_values, merge_frozen_adapter
from solar.backends.minimax_h3.layout import build_stage1_layout
from solar.backends.minimax_h3.mask import build_stage1_window_mask
from solar.config import load_config
from solar.errors import BackendContractError
from tests.backends.minimax_h3.test_frozen_audio_adapter import contract, source_checkpoint
from tests.backends.minimax_h3.test_stage1_audio import configuration


def video_config():
    return load_config(
        "configs/solar_wm/minimax_h3/event-stage1-158f-lora384-w6-sp2.yaml"
    ).mutable_copy()


def dense(plan):
    result = np.zeros((plan.sequence_length, plan.sequence_length), dtype=bool)
    for a, b, spans, _, _ in plan.segments:
        for c, d in spans:
            result[a:b, c:d] = True
    return result


def test_video_example_and_inference_resolve():
    cfg = video_config()
    assert validate_h3_config(cfg).stage == "stage1"
    assert cfg["train"]["objective"] == "anyflow_forward_map"
    assert cfg["train"]["audio_loss_weight"] == 0
    assert cfg["model"].get("training_assistant") is None
    assert cfg["distributed"]["world_size"] // cfg["distributed"]["sequence_parallel_size"] == 64
    cfg["action"] = "infer"
    cfg["checkpoint"]["resume_from"] = "/path/to/event-checkpoint"
    assert validate_h3_config(cfg).stage == "stage1"


@pytest.mark.parametrize("onset", [0, 3, 8, 9])
@pytest.mark.parametrize("first_chunk", [0, 2, 4])
def test_video_event_keeps_native_w6_and_absolute_onset(onset, first_chunk):
    base = build_stage1_layout([1, 0, 1], 30, 2, 2, 10)
    layout, plan, event = event_video_layout(
        base.to("cpu"), length=3, onset=onset, first_chunk=first_chunk
    )
    visible = dense(plan)
    n = base.sequence_length
    np.testing.assert_array_equal(visible[:n, :n], build_stage1_window_mask(base))
    eligible = np.isin(base.row_roles, (2, 3)) & (
        base.target_video_chunk_ids + first_chunk >= onset
    )
    np.testing.assert_array_equal(visible[:n, n:], np.repeat(eligible[:, None], 3, 1))
    expected = np.zeros(n + 3, dtype=bool)
    expected[base.text_indices] = True
    expected[n:] = True
    np.testing.assert_array_equal(visible[n:], np.repeat(expected[None], 3, 0))
    np.testing.assert_array_equal(layout.position_ids[:n], base.position_ids)
    assert event.tolist() == list(range(n, n + 3))


@pytest.mark.parametrize("identity", ["official-minimax-h3", "official-minimax-h3-codec"])
def test_video_source_merge_starts_zero_delta_lora(tmp_path, monkeypatch, identity):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    source = contract(configuration("anyflow_forward_map"))
    extras = dict(
        source.extras, encoder_profile=h3_encoder_contract(encoder_identity=identity).as_dict()
    )
    extras.pop("audio")
    extras.pop("base_model")  # Released v1 packages predate base receipts.
    source = replace(source, data_generation="h3.158f.v1", extras=extras)
    cfg = video_config()
    cfg["model"]["frozen_adapter"] = source_checkpoint(tmp_path, source_contract=source)["model"][
        "frozen_adapter"
    ]
    model = torch.nn.Sequential()
    model.add_module("proj", torch.nn.Linear(3, 2, bias=False))
    original = model.proj.weight.detach().clone()
    monkeypatch.setattr(
        "solar.backends.minimax_h3.lora.discover_h3_lora_targets", lambda _: ("proj",)
    )
    values = _source_values(config=cfg)
    merge_frozen_adapter(model=model, config=cfg)
    a, b = (values[f"base_model.model.proj.lora_{side}.weight"] for side in "AB")
    expected = original + b @ a
    torch.testing.assert_close(model.proj.weight, expected, rtol=0, atol=0)
    wrapped = peft.get_peft_model(
        model, peft.LoraConfig(r=384, lora_alpha=384, target_modules=["proj"])
    )
    x = torch.randn(4, 3)
    torch.testing.assert_close(wrapped(x), x @ expected.T)
    wrapped(x).square().mean().backward()
    assert model.proj.base_layer.weight.grad is None
    assert model.proj.lora_B.default.weight.grad.abs().sum() > 0
    for name, parameter in wrapped.named_parameters():
        assert parameter.requires_grad == ("lora_" in name)


def test_video_route_rejects_audio_parent(tmp_path):
    cfg = video_config()
    cfg["model"]["frozen_adapter"] = source_checkpoint(tmp_path)["model"]["frozen_adapter"]
    with pytest.raises(BackendContractError):
        _source_values(config=cfg)


def test_video_reader_preserves_event_without_audio(monkeypatch):
    from solar.backends.minimax_h3 import runtime
    from solar.runtime.topology import Topology

    seen = []
    monkeypatch.setattr(runtime, "H3PreencodedStream", lambda **kwargs: seen.append(kwargs))
    runtime._reader(
        video_config(),
        Topology(128, 0, 8, 0, sp_size=2),
        fixed_validation=True,
        fixed_validation_sample_count=128,
    )
    assert seen[0]["event_enabled"] is True
    assert not seen[0].get("audio_enabled", False)
    assert seen[0]["fixed_validation"] is True


def test_video_anyflow_event_and_replay_have_identical_loss_without_event_response():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from solar.backends.minimax_h3.stage1 import H3Stage1Core
    from solar.data.event import EventCondition

    class Denoiser(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.2))
            self.calls = []

        def forward(self, **kwargs):
            self.calls.append(kwargs)
            return kwargs["hidden_states"] * self.scale, kwargs["audio_hidden_states"] * self.scale

    model = Denoiser()
    core = H3Stage1Core(
        model, torch.zeros(2, 32, 255), "cpu", video_config()["train"], event_enabled=True
    )
    core.layout = lambda tags: build_stage1_layout(tags.numpy(), 45, 2, 2, 255).to("cpu")
    batch = SimpleNamespace(
        target_latents=torch.randn(24, 47, 2, 2),
        anchor_latents=torch.randn(24, 1, 2, 2),
        prompt_embeds=torch.randn(3, 5120),
        text_token_tags=torch.tensor([1, 0, 1]),
        camera_viewmats=torch.eye(4).repeat(47, 1, 1),
        camera_K=torch.eye(3).repeat(47, 1, 1),
        source_frame_indices=torch.arange(158),
        event=None,
    )
    plain = core.forward_loss(batch, noise_seed=5)
    batch.event = EventCondition(torch.randn(3, 5120), 51, "event-id")
    conditioned = core.forward_loss(batch, noise_seed=5)
    torch.testing.assert_close(conditioned, plain, rtol=0, atol=0)
    conditioned.backward()
    assert model.scale.grad.isfinite() and model.scale.grad != 0
    assert model.calls[-1]["event_hidden_states"].shape == (1, 3, 5120)
    assert model.calls[-1]["event_indices"].numel() == 3
    assert core.audio_enabled is False
    assert core.audio_loss_weight == 0


def test_real_video_event_is_causal_and_replay_matches_baseline():
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.torch_layout import build_stage1_row_time_pairs
    from tests.backends.minimax_h3.test_event_stage1 import tiny_model

    torch.set_num_threads(1)
    model = tiny_model(torch)
    model.enable_anyflow()
    base = build_stage1_layout([1, 0, 1], 10, 2, 2, 10).to("cpu")
    layout, plan, event_indices = event_video_layout(base, length=3, onset=1)
    times, ends, indices = build_stage1_row_time_pairs(
        layout,
        torch.tensor(0.4),
        torch.tensor(0.6),
        torch.tensor(0.5),
        keyframe_timestep=0.999,
        device="cpu",
    )
    kwargs = dict(
        hidden_states=torch.randn(1, len(base.video_indices), 96),
        audio_hidden_states=torch.randn(1, len(base.audio_indices), 32),
        encoder_hidden_states=torch.randn(1, 3, 5120),
        timestep=times,
        r_timestep=ends,
        timestep_indices=indices,
        attention_mask=plan,
        event_hidden_states=torch.randn(1, 3, 5120),
        event_indices=event_indices,
        return_dict=False,
        **layout.transformer_kwargs(),
    )
    first = model(**kwargs)
    second = model(**{**kwargs, "event_hidden_states": kwargs["event_hidden_states"] + 10})
    early = base.target_video_chunk_ids[base.video_indices] < 1
    torch.testing.assert_close(first[0][:, early], second[0][:, early], rtol=0, atol=0)
    assert not torch.equal(first[0][:, ~early], second[0][:, ~early])
    torch.testing.assert_close(first[1], second[1], rtol=0, atol=0)
    first[0].square().mean().backward()
    assert model.proj_out.weight.grad.abs().sum() > 0
    replay, replay_plan, _ = event_video_layout(base, length=0, onset=None)
    t, r, ix = build_stage1_row_time_pairs(
        replay,
        torch.tensor(0.4),
        torch.tensor(0.6),
        torch.tensor(0.5),
        keyframe_timestep=0.999,
        device="cpu",
    )
    plain = {k: v for k, v in kwargs.items() if k not in {"event_hidden_states", "event_indices"}}
    plain.update(
        **replay.transformer_kwargs(),
        timestep=t,
        r_timestep=r,
        timestep_indices=ix,
        attention_mask=replay_plan,
    )
    actual = model(**plain)
    model.event_enabled = False
    for a, b in zip(actual, model(**plain), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def _video_sp_worker(rank, rendezvous):
    import tests.backends.minimax_h3.test_event_stage1 as existing

    def inputs(torch, present=True):
        from solar.backends.minimax_h3.torch_layout import build_stage1_row_timesteps

        base = build_stage1_layout([1, 0, 1], 10, 2, 2, 10).to("cpu")
        layout, plan, indices = event_video_layout(base, length=3 if present else 0, onset=1)
        times, time_indices = build_stage1_row_timesteps(
            layout,
            torch.tensor([0.4, 0.6]),
            torch.tensor(0.5),
            keyframe_timestep=0.999,
            device="cpu",
        )
        generator = torch.Generator().manual_seed(31)
        kwargs = dict(
            hidden_states=torch.randn(1, len(base.video_indices), 96, generator=generator),
            audio_hidden_states=torch.randn(1, len(base.audio_indices), 32, generator=generator),
            encoder_hidden_states=torch.randn(1, 3, 5120, generator=generator),
            timestep=times,
            timestep_indices=time_indices,
            attention_mask=plan,
            return_dict=False,
            **layout.transformer_kwargs(),
        )
        if present:
            kwargs.update(
                event_hidden_states=torch.randn(1, 3, 5120, generator=generator),
                event_indices=indices,
            )
        return base, kwargs

    existing.model_inputs = inputs
    existing._sp_worker(rank, rendezvous)


def test_video_event_sp2_matches_sp1_outputs_and_gradients(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
    torch.multiprocessing.spawn(_video_sp_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2)
