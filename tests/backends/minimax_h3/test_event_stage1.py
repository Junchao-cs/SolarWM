"""Event visibility, baseline parity and real H3/SP execution."""

from __future__ import annotations

import numpy as np
import pytest

from solar.backends.minimax_h3.config import validate_h3_config
from solar.backends.minimax_h3.joint_layout import CLEAN, NOISY, build_joint_layout, with_event
from solar.config import load_config
from solar.errors import ConfigurationError
from tests.backends.minimax_h3.audio_recipes import EVENT, STAGE1, legacy_stage1
from tests.backends.minimax_h3.test_stage1_audio import configuration, fixture, mask


def event_config():
    return load_config(EVENT).mutable_copy()


def test_event_config_preserves_the_audio_stage1_contract():
    config = event_config()
    baseline = load_config(STAGE1).values
    assert config["train"] == {**baseline["train"], "global_batch_size": 64, "max_steps": 2000}
    assert config["distributed"] == {**baseline["distributed"], "world_size": 128}
    assert config["validation"] == {
        **baseline["validation"],
        "num_inference_steps": 4,
        "validate_every_steps": 200,
        "stage2_adapter": {"path": None, "weight_source": "ema"},
    }
    frozen = config["model"].pop("frozen_adapter")
    assert frozen["weight_source"] == "ema"
    assert config["model"] == {**baseline["model"], "max_prior_clean_chunks": 5}
    assert "initialization" not in config["checkpoint"]


@pytest.mark.parametrize("objective", ["flow_matching", "anyflow_forward_map"])
@pytest.mark.parametrize("assistant", ["enabled", "null", "absent"])
@pytest.mark.parametrize("action", ["train", "infer"])
def test_event_legacy_routes(objective, assistant, action):
    config = legacy_stage1(EVENT, objective)
    config["action"] = action
    if action == "infer":
        config["checkpoint"]["resume_from"] = "/path/to/event-checkpoint"
    if assistant == "null":
        config["model"]["training_assistant"] = None
    elif assistant == "absent":
        del config["model"]["training_assistant"]
    assert validate_h3_config(config).stage == "stage1"


@pytest.mark.parametrize("change", ["source", "stage", "audio", "prepared", "initialization"])
def test_invalid_event_routes_fail_early(change):
    config = event_config()
    if change == "source":
        del config["model"]["frozen_adapter"]
    elif change == "stage":
        config["train"]["stage"] = "stage0p5"
    elif change == "audio":
        config["data"]["av"]["enabled"] = False
    elif change == "prepared":
        config["validation"]["prepared_plan"] = "/path/to/plan"
    else:
        config["checkpoint"]["initialization"] = configuration()["checkpoint"]["initialization"]
    with pytest.raises(ConfigurationError):
        validate_h3_config(config)


@pytest.mark.parametrize("onset", [0, 1, 5, 8, 9])
def test_event_only_adds_requested_edges_and_keeps_w6(onset):
    base = build_joint_layout([1, 0, 1], chunks=9, current_only=False, height=2, width=2)
    layout = with_event(base, length=3, chunk=onset)
    visible, original = mask(layout), len(base.tags)
    np.testing.assert_array_equal(visible[:original, :original], mask(base))
    allowed = np.isin(base.roles, (CLEAN, NOISY)) & (base.chunks >= onset)
    np.testing.assert_array_equal(visible[:original, original:], np.repeat(allowed[:, None], 3, 1))
    expected = np.zeros(original + 3, dtype=bool)
    expected[base.text_indices] = True
    expected[original:] = True
    np.testing.assert_array_equal(visible[original:], np.repeat(expected[None], 3, 0))
    np.testing.assert_array_equal(layout.positions[:original], base.positions)
    for name in (
        "video_indices",
        "audio_indices",
        "text_indices",
        "camera_indices",
        "camera_frames",
    ):
        np.testing.assert_array_equal(getattr(base, name), getattr(layout, name))


@pytest.mark.parametrize("chunk", [0, 3, 5, 8])
@pytest.mark.parametrize("onset", [0, 3, 9])
def test_event_training_and_sampling_use_identical_positions_and_keys(chunk, onset):
    full = with_event(
        build_joint_layout([1, 0, 1], chunks=9, current_only=False, height=2, width=2),
        length=3,
        chunk=onset,
    )
    prefix = with_event(
        build_joint_layout([1, 0, 1], chunks=chunk + 1, current_only=True, height=2, width=2),
        length=3,
        chunk=onset,
    )
    for name in ("video_indices", "audio_indices"):
        fi, pi = getattr(full, name), getattr(prefix, name)
        fi = fi[(full.roles[fi] == NOISY) & (full.chunks[fi] == chunk)]
        pi = pi[prefix.roles[pi] == NOISY]
        np.testing.assert_array_equal(full.positions[fi], prefix.positions[pi])
        fk, pk = np.flatnonzero(mask(full)[fi[0]]), np.flatnonzero(mask(prefix)[pi[0]])
        np.testing.assert_array_equal(full.positions[fk], prefix.positions[pk])
        np.testing.assert_array_equal(full.roles[fk], prefix.roles[pk])


@pytest.mark.parametrize("objective", ["flow_matching", "anyflow_forward_map"])
def test_event_and_replay_batches_share_the_original_objective(objective):
    from solar.data.event import EventCondition

    torch, model, core, batch = fixture(objective)
    plain = core.forward_loss(batch, noise_seed=5)
    batch.source_frame_indices = torch.arange(158)
    batch.event = EventCondition(torch.randn(3, 5120), 51, "event-id")
    calls = []
    original_forward = model.forward

    def forward(**kw):
        calls.append(kw)
        return original_forward(**kw)

    model.forward = forward
    loss = core.forward_loss(batch, noise_seed=5)
    # The toy denoiser ignores E: only the conditioning inputs may differ.
    torch.testing.assert_close(loss, plain, rtol=0, atol=0)
    loss.backward()
    assert model.scale.grad.isfinite() and model.scale.grad != 0
    for call in calls:
        assert call["event_hidden_states"].shape == (1, 3, 5120)
        assert call["event_indices"].numel() == 3
    core.generate(
        batch, noise_seed=7, num_inference_steps=30 if objective == "flow_matching" else 4
    )
    assert len(calls) > 10


def tiny_model(torch, *, head_dim=32):
    pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
    from solar.backends.minimax_h3.model import SolarMiniMaxH3Transformer3DModel

    model = SolarMiniMaxH3Transformer3DModel.from_config(
        {
            "num_attention_heads": 2,
            "attention_head_dim": head_dim,
            "hidden_size": 48,
            "num_layers": 2,
            "num_refiner_layers": 1,
            "ffn_dim": 80,
            "text_dim": 5120,
            "freq_dim": 32,
            "time_embed_hidden_dim": 32,
            "time_embed_dim": 16,
            "rope_freq_dim": head_dim // 8,
        }
    ).float()
    model.set_attention_backend("native")
    generator = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.2)
    model.requires_grad_(False)
    model.proj_out.weight.requires_grad_(True)
    model.audio_proj_out.weight.requires_grad_(True)
    model.event_enabled = True
    return model


def model_inputs(torch, present=True):
    base = build_joint_layout([1, 0, 1], chunks=2, current_only=False, height=2, width=2)
    layout = (with_event(base, length=3, chunk=1) if present else base).to("cpu")
    generator = torch.Generator().manual_seed(31)
    times, _, indices = layout.times(torch.tensor(0.4), torch.tensor(0.6))
    kwargs = dict(
        hidden_states=torch.randn(1, len(base.video_indices), 96, generator=generator),
        audio_hidden_states=torch.randn(1, len(base.audio_indices), 32, generator=generator),
        encoder_hidden_states=torch.randn(1, 3, 5120, generator=generator),
        timestep=times,
        timestep_indices=indices,
        attention_mask=layout.plan,
        return_dict=False,
        **layout.transformer_kwargs(),
    )
    if present:
        kwargs.update(
            event_hidden_states=torch.randn(1, 3, 5120, generator=generator),
            event_indices=layout.event_indices,
        )
    return base, kwargs


def test_real_h3_event_causality_and_no_event_exact_parity():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    model = tiny_model(torch)
    base, kwargs = model_inputs(torch)
    calls = []
    hook = model.token_refiner.register_forward_hook(lambda *_: calls.append(True))
    first = model(**kwargs)
    assert len(calls) == 2
    second = model(**{**kwargs, "event_hidden_states": kwargs["event_hidden_states"] + 10})
    for indices, a, b in zip((base.video_indices, base.audio_indices), first, second, strict=True):
        early = base.chunks[indices] < 1
        torch.testing.assert_close(a[:, early], b[:, early], rtol=0, atol=0)
        assert not torch.equal(a[:, ~early], b[:, ~early])
    sum(v.square().mean() for v in first).backward()
    assert model.proj_out.weight.grad.abs().sum() > 0
    assert model.audio_proj_out.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="visibility plan"):
        model(**{**kwargs, "attention_mask": None})
    _, empty = model_inputs(torch, present=False)
    calls.clear()
    replay = model(**empty)
    assert len(calls) == 2
    hook.remove()
    model.event_enabled = False
    for a, b in zip(replay, model(**empty), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def _sp_worker(rank, rendezvous):
    from datetime import timedelta

    import torch
    import torch.distributed as dist

    import solar.backends.minimax_h3.distributed as parallel
    from solar.backends.minimax_h3.distributed import init_sequence_parallel

    def register_cpu_length(length):
        current = parallel.state()
        value = torch.tensor([length], dtype=torch.int64)
        values = [torch.empty_like(value) for _ in range(current.sp_size)]
        dist.all_gather(values, value, group=current.sp_group)
        current.sequence_lengths = tuple(int(v.item()) for v in values)
        return current.sequence_lengths

    parallel.register_sequence_length = register_cpu_length
    # NCCL accepts the stacked form; Gloo requires the equivalent concatenation.
    reduce_scatter = dist.reduce_scatter_tensor

    def reduce_scatter_cpu(output, values, **kwargs):
        if values.ndim == output.ndim + 1:
            values = values.flatten(0, 1)
        return reduce_scatter(output, values, **kwargs)

    dist.reduce_scatter_tensor = reduce_scatter_cpu
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        model = tiny_model(torch)
        trained = [p for p in model.parameters() if p.requires_grad]
        for present in (True, False):
            _, kwargs = model_inputs(torch, present)
            init_sequence_parallel(1)
            model.zero_grad(set_to_none=True)
            expected = model(**kwargs)
            sum(v.square().mean() for v in expected).backward()
            gradients = [p.grad.clone() for p in trained]
            init_sequence_parallel(2)
            model.zero_grad(set_to_none=True)
            actual = model(**kwargs, packed_sequence_parallel=True)
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
            (sum(v.square().mean() for v in actual) / 2).backward()
            for p, expected_grad in zip(trained, gradients, strict=True):
                dist.all_reduce(p.grad)
                torch.testing.assert_close(p.grad, expected_grad, rtol=1e-4, atol=1e-5)
    finally:
        dist.destroy_process_group()


def test_event_and_replay_sp2_match_sp1_outputs_and_gradients(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
    if not torch.distributed.is_gloo_available():
        pytest.skip("CPU distributed backend unavailable")
    torch.multiprocessing.spawn(_sp_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2)
