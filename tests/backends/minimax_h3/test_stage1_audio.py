"""Joint Stage1 configuration, causal attention, objectives and sampling oracles."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from solar.backends.minimax_h3.config import validate_h3_config
from solar.backends.minimax_h3.joint_layout import (
    CLEAN,
    CONDITION,
    NOISY,
    audio_edge,
    build_joint_layout,
)
from solar.config import load_config
from solar.errors import ConfigurationError
from tests.backends.minimax_h3.audio_recipes import STAGE1, legacy_stage1


def configuration(objective="flow_matching"):
    return legacy_stage1(STAGE1, objective)


@pytest.mark.parametrize("objective", ["flow_matching", "anyflow_forward_map"])
@pytest.mark.parametrize("assistant", ["enabled", "null", "absent"])
@pytest.mark.parametrize("action", ["train", "infer"])
def test_routes_and_optional_assistant_resolve(tmp_path, objective, assistant, action):
    import yaml

    config = configuration(objective)
    config["action"] = action
    if action == "infer":
        config["checkpoint"]["resume_from"] = "/path/to/stage1-audio"
    if assistant == "null":
        config["model"]["training_assistant"] = None
    elif assistant == "absent":
        del config["model"]["training_assistant"]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    resolved = load_config(path)
    assert validate_h3_config(resolved.mutable_copy()).stage == "stage1"


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("data", "event", {"enabled": True}),
        ("model", "task", "ref2va_stream"),
        ("train", "stage", "stage2"),
        ("validation", "num_inference_steps", 4),
        ("data", "av", {"profile": "native24_158f_v1", "enabled": False}),
    ],
)
def test_invalid_routes_fail_before_runtime(section, key, value):
    config = configuration()
    config[section][key] = value
    with pytest.raises(ConfigurationError):
        validate_h3_config(config)


def mask(layout):
    result = np.zeros((len(layout.tags), len(layout.tags)), dtype=bool)
    for start, stop, spans, _, _ in layout.plan.segments:
        for a, b in spans:
            result[start:stop, a:b] = True
    return result


def test_both_modalities_have_causal_visibility_and_no_indirect_future_leak():
    layout = build_joint_layout([1], chunks=9, current_only=False, height=2, width=2)
    visible = mask(layout)
    q, k = layout.roles[:, None], layout.roles[None, :]
    qc, kc = layout.chunks[:, None], layout.chunks[None, :]
    expected = (
        (k == CONDITION)
        | ((q == CLEAN) & (k == CLEAN) & (kc <= qc))
        | ((q == NOISY) & (k == CLEAN) & (qc - kc >= 1) & (qc - kc < 6))
        | ((q == NOISY) & (k == NOISY) & (qc == kc))
    )
    np.testing.assert_array_equal(visible, expected)
    # Every allowed edge stays at or before the query chunk; conditions only
    # read conditions. This invariant remains true through any number of layers.
    assert not (visible & (kc > qc)).any()
    assert layout.clean_video_rows == 45 and layout.clean_audio_rows == 510
    assert layout.noisy_audio_steps == 255
    assert [audio_edge(k + 1) - audio_edge(k) for k in range(6)] == [28, 28, 29, 28, 28, 29]


@pytest.mark.parametrize("chunk", [0, 3, 5, 8])
def test_training_and_sampling_have_identical_positions_and_keys(chunk):
    full = build_joint_layout([1, 0, 1], chunks=9, current_only=False, height=2, width=2)
    prefix = build_joint_layout([1, 0, 1], chunks=chunk + 1, current_only=True, height=2, width=2)
    fm, pm = mask(full), mask(prefix)
    for name in ["video_indices", "audio_indices"]:
        fi, pi = getattr(full, name), getattr(prefix, name)
        fi = fi[(full.roles[fi] == NOISY) & (full.chunks[fi] == chunk)]
        pi = pi[prefix.roles[pi] == NOISY]
        np.testing.assert_array_equal(full.positions[fi], prefix.positions[pi])
        fk, pk = np.flatnonzero(fm[fi[0]]), np.flatnonzero(pm[pi[0]])
        np.testing.assert_array_equal(full.positions[fk], prefix.positions[pk])
        np.testing.assert_array_equal(full.roles[fk], prefix.roles[pk])


def fixture(objective, *, constant=False):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.stage1_audio import H3JointStage1Core

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.01))
            self.calls = []

        def forward(self, **kw):
            self.calls.append((torch.is_grad_enabled(), "r_timestep" in kw))
            v, a = kw["hidden_states"], kw["audio_hidden_states"]
            if constant:
                return torch.ones_like(v), torch.ones_like(a)
            return self.scale * v, self.scale * a

    model = Model()
    core = H3JointStage1Core(
        model,
        torch.zeros(2, 32, 263),
        "cpu",
        configuration(objective)["train"],
        latent_height=2,
        latent_width=2,
    )
    batch = SimpleNamespace(
        target_latents=torch.randn(24, 47, 2, 2),
        anchor_latents=torch.randn(24, 1, 2, 2),
        prompt_embeds=torch.zeros(3, 5120, dtype=torch.bfloat16),
        text_token_tags=torch.tensor([1, 0, 1]),
        camera_viewmats=torch.eye(4).repeat(47, 1, 1),
        camera_K=torch.eye(3).repeat(47, 1, 1),
        has_audio=True,
        audio_latents=torch.randn(2, 32, 263).to(torch.bfloat16),
        audio_valid_fraction=torch.ones(263),
    )
    return torch, model, core, batch


@pytest.mark.parametrize("objective", ["flow_matching", "anyflow_forward_map"])
def test_both_objectives_supervise_exact_target_span_and_backpropagate(objective):
    torch, model, core, batch = fixture(objective)
    batch.target_latents.requires_grad_(True)
    batch.audio_latents.requires_grad_(True)
    loss = core.forward_loss(batch, noise_seed=5)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(model.scale.grad) and model.scale.grad != 0
    assert batch.target_latents.grad[:, :45].abs().flatten(2).sum((0, 2)).min() > 0
    assert batch.target_latents.grad[:, 45:].count_nonzero() == 0
    assert batch.audio_latents.grad[..., :255].abs().sum((0, 1)).min() > 0
    assert batch.audio_latents.grad[..., 255:].count_nonzero() == 0
    assert model.calls == (
        [(True, False)] if objective == "flow_matching" else [(False, True)] * 3 + [(True, True)]
    )


@pytest.mark.parametrize("objective", ["flow_matching", "anyflow_forward_map"])
def test_missing_recordings_and_cropped_audio_have_no_audio_loss(objective):
    torch, model, core, batch = fixture(objective)
    batch.has_audio = False
    batch.audio_latents = batch.audio_valid_fraction = None
    core.forward_loss(batch, noise_seed=5).backward()
    assert core.last_losses["audio_loss"] == 0 and torch.isfinite(model.scale.grad)
    batch.has_audio = True
    batch.audio_latents = torch.zeros(2, 32, 263, dtype=torch.bfloat16)
    batch.audio_valid_fraction = torch.ones(263)
    core.forward_loss(batch, noise_seed=5)
    assert core.last_losses["audio_loss"] > 0
    batch.audio_valid_fraction[:255] = 0
    core.forward_loss(batch, noise_seed=5)
    assert core.last_losses["audio_loss"] == 0 and core.last_losses["has_audio"] == 0


@pytest.mark.parametrize("objective,steps", [("flow_matching", 30), ("anyflow_forward_map", 4)])
def test_rollout_integrates_both_modalities_without_reading_targets(objective, steps):
    torch, model, core, batch = fixture(objective, constant=True)
    # A generation case carries conditions only, so any target access fails.
    for name in ["target_latents", "has_audio", "audio_latents", "audio_valid_fraction"]:
        delattr(batch, name)
    result = core.generate(batch, noise_seed=9, num_inference_steps=steps)
    rng = torch.Generator().manual_seed(9)
    torch.randn((1, 24, 1, 2, 2), generator=rng)
    videos, audios = [], []
    for chunk in range(10):
        videos.append(torch.randn((1, 24, 5, 2, 2), generator=rng) + 1)
        audios.append(
            torch.randn((1, 2, audio_edge(chunk + 1) - audio_edge(chunk), 32), generator=rng) + 1
        )
    torch.testing.assert_close(result.video, torch.cat(videos, 2)[:, :, :47], rtol=3e-6, atol=3e-6)
    torch.testing.assert_close(
        result.audio_rows, torch.cat(audios, 2)[:, :, :263].flatten(1, 2), rtol=3e-6, atol=3e-6
    )
    assert model.calls == [(False, objective == "anyflow_forward_map")] * (10 * steps)


def test_audio_reader_and_core_selection_use_joint_path(monkeypatch):
    from solar.backends.minimax_h3 import runtime
    from solar.backends.minimax_h3.stage1_audio import H3JointStage1Core

    torch = pytest.importorskip("torch")
    config = configuration()
    config["data"]["raw_test_index"] = "/must/not/read"
    calls = []
    monkeypatch.setattr(runtime, "H3PreencodedStream", lambda **kw: calls.append(kw))
    runtime._reader(
        config,
        object(),
        fixed_validation=True,
        index_field="test_index",
        fixed_validation_sample_count=128,
    )
    assert calls[0]["audio_enabled"] and calls[0]["fixed_validation"]
    instance = runtime.H3TrainingRuntime.__new__(runtime.H3TrainingRuntime)
    instance.config, instance.stage, instance.train_cfg = config, "stage1", config["train"]
    instance.model, instance.silence, instance.device = object(), torch.zeros(2, 32, 263), "cpu"
    assert isinstance(instance._make_core(), H3JointStage1Core)


def test_resume_contract_rejects_objective_audio_and_assistant_changes():
    from solar.backends.minimax_h3.runtime import _base_model_profile, _checkpoint_contract
    from solar.checkpoint import assert_resume_compatible

    def contract(config):
        return _checkpoint_contract(
            config=config,
            encoder_profile={},
            silence_profile={},
            base_model=_base_model_profile(config["model"]),
        )

    original = configuration()
    for change in ["objective", "audio", "assistant"]:
        altered = copy.deepcopy(original)
        if change == "objective":
            altered = configuration("anyflow_forward_map")
        elif change == "audio":
            altered["data"]["av"]["enabled"] = False
        else:
            altered["model"]["training_assistant"] = None
        with pytest.raises(Exception, match=r"objective|extras|data_generation"):
            assert_resume_compatible(contract(original), contract(altered))


def test_segmented_joint_attention_matches_dense_forward_and_backward():
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.segmented_attention import segment_attention

    layout = build_joint_layout([1], chunks=3, current_only=False, height=2, width=2)
    assert len(layout.plan.segments) == 7
    shape = (1, len(layout.tags), 2, 4)
    q, k, v = [torch.randn(shape, requires_grad=True) for _ in range(3)]
    actual = segment_attention(q, k, v, layout.plan, 0)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=torch.from_numpy(mask(layout)),
    ).transpose(1, 2)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    grad = torch.randn_like(actual)
    ag = torch.autograd.grad((actual * grad).sum(), (q, k, v), retain_graph=True)
    eg = torch.autograd.grad((expected * grad).sum(), (q, k, v))
    for a, e in zip(ag, eg, strict=True):
        torch.testing.assert_close(a, e, rtol=2e-4, atol=2e-6)


@pytest.mark.parametrize("source", ["live", "ema"])
def test_joint_checkpoint_inference_selects_weights_after_contract_check(
    tmp_path, monkeypatch, source
):
    from collections import OrderedDict

    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3 import runtime
    from solar.backends.minimax_h3.lora import H3LoRARuntime

    config = configuration()
    contract = runtime._checkpoint_contract(
        config=config, encoder_profile={}, silence_profile={}, base_model={}
    )
    key = "base_model.model.projection.lora_A.weight"
    parameter = torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.bfloat16))
    lora = H3LoRARuntime(
        model=None,
        targets=(),
        parameter_by_key=OrderedDict([(key, parameter)]),
        peft_config=None,
        peft_module=SimpleNamespace(__version__="0.20.0"),
        base_identity={},
        rank=384,
        alpha=384,
    )
    torch.save(
        {"metadata": lora.metadata(), "state": {key: torch.ones_like(parameter)}},
        tmp_path / "adapter.pt",
    )
    shadow_key = "base_model.model._fsdp_wrapped_module.projection.lora_A.default.weight"
    torch.save(
        {
            "schema": "solarwm.minimax-h3-ema.v1",
            "shadow": {shadow_key: torch.full((2, 3), 2.0, dtype=torch.float32)},
        },
        tmp_path / "ema.pt",
    )
    monkeypatch.setattr(
        runtime,
        "verify_checkpoint",
        lambda _: SimpleNamespace(path=tmp_path, contract=contract, manifest_digest="verified"),
    )
    assert (
        runtime._load_adapter_checkpoint(
            str(tmp_path),
            lora,
            torch=torch,
            expected_contract=contract,
            weight_source=source,
            broadcast=False,
        )
        == "verified"
    )
    assert parameter.dtype == torch.bfloat16
    assert bool((parameter == (1 if source == "live" else 2)).all())
    before = parameter.detach().clone()
    changed = runtime._checkpoint_contract(
        config=configuration("anyflow_forward_map"),
        encoder_profile={},
        silence_profile={},
        base_model={},
    )
    with pytest.raises(Exception, match="objective"):
        runtime._load_adapter_checkpoint(
            str(tmp_path), lora, torch=torch, expected_contract=changed, weight_source=source
        )
    torch.testing.assert_close(parameter, before)
