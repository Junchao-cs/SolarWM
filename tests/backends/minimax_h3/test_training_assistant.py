"""Training-only assistant config, portable checkpoints and CPU lifecycle wiring."""

from __future__ import annotations

import copy
import hashlib
import random
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from solar.backends.minimax_h3 import assistant
from solar.backends.minimax_h3.config import validate_h3_config
from solar.backends.minimax_h3.runtime import H3TrainingRuntime, _checkpoint_contract
from solar.backends.minimax_h3.runtime import _base_model_profile as base_model_profile
from solar.errors import BackendContractError, ConfigurationError
from tests.backends.minimax_h3.audio_recipes import stage0p5_with_adapter

_REVISION = "a7203c31a0016c73d1e8f8df7cc119a880015621"
_SHA256 = "f624cd38b5540d4b1164bbf2d06ac3bb508594dd1a08229981180c45ec8ca3b1"
_FORMAT = "ostris-h3-v3-convrot-to-diffusers.v1"
_FIELDS = ("path", "revision", "sha256", "base_manifest_sha256", "format")


@pytest.fixture
def config():
    cfg = stage0p5_with_adapter()
    cfg["model"]["training_assistant"] = {
        "path": "/unmounted/assistant.safetensors",
        "revision": _REVISION,
        "sha256": _SHA256,
        "base_manifest_sha256": "a" * 64,
        "format": _FORMAT,
    }
    return cfg


def _unexpected(*args, **kwargs):
    pytest.fail("unexpected asset access or heavy runtime operation")


@pytest.mark.parametrize("action", ("train", "infer"))
def test_config_accepts_pinned_camera_audio_without_asset_io(config, monkeypatch, action):
    config["action"] = action
    if action == "infer":
        config["checkpoint"]["resume_from"] = "/unmounted/task-checkpoint"
    original = copy.deepcopy(config)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", _unexpected)
        patch.setattr(Path, "stat", _unexpected)
        assistant.validate_assistant_config(config=config)
        validate_h3_config(config)
    assert config == original


def test_stage0p5_cfg_adapter_switch_resolves_with_the_reviewed_pins():
    cfg = stage0p5_with_adapter()
    assert cfg["train"]["inverse_cfg"]["enabled"] is False
    assert "initialization" not in cfg["checkpoint"]
    spec = cfg["model"]["training_assistant"]
    assert set(spec) == set(_FIELDS)
    assert (spec["revision"], spec["sha256"], spec["format"]) == (_REVISION, _SHA256, _FORMAT)
    assistant.validate_assistant_config(config=cfg)
    validate_h3_config(cfg)


@pytest.mark.parametrize("field", _FIELDS)
def test_config_rejects_missing_assistant_fields(config, field):
    del config["model"]["training_assistant"][field]
    with pytest.raises(ConfigurationError, match="training_assistant"):
        assistant.validate_assistant_config(config=config)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("path", ""),
        ("path", "  "),
        ("path", None),
        ("path", 123),
        ("revision", "b" * 40),
        ("sha256", "b" * 64),
        ("format", "ostris-h3-v2"),
        ("base_manifest_sha256", "a" * 63),
        ("base_manifest_sha256", "a" * 65),
        ("base_manifest_sha256", "g" * 64),
        ("base_manifest_sha256", "A" * 64),
        ("base_manifest_sha256", None),
        ("base_manifest_sha256", 123),
        ("rank", 32),
        ("alpha", 32),
        ("multiplier", 1.0),
        ("guidance_loss", False),
        ("enabled", True),
    ),
)
def test_config_rejects_tampered_pins_and_extra_fields(config, field, value):
    config["model"]["training_assistant"][field] = value
    with pytest.raises(ConfigurationError, match="training_assistant"):
        assistant.validate_assistant_config(config=config)


@pytest.mark.parametrize("spec", (False, True, "v3", [], 32))
def test_config_rejects_non_mapping_spec(config, spec):
    config["model"]["training_assistant"] = spec
    with pytest.raises(ConfigurationError, match="training_assistant"):
        assistant.validate_assistant_config(config=config)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    (
        ("model", "task", "ref2va_stream"),
        ("model", "transformer_subfolder", "another-transformer"),
        ("model", "training_mode", "full"),
        ("model", "frozen_adapter", {}),
        ("model", "event_adapter_initialization", {}),
        ("train", "stage", "stage1"),
        ("train", "stage", "stage2"),
        ("train", "causal_mode", "teacher_forcing"),
        ("train", "objective", "anyflow_forward_map"),
        ("train", "do_guidance_loss", True),
        ("train", "guidance_loss_target", None),
        ("data", "event", {"enabled": True}),
        ("checkpoint", "initialization", {"student": {"path": "/old"}}),
    ),
)
def test_config_rejects_unsupported_routes(config, section, key, value):
    config[section][key] = value
    with pytest.raises(ConfigurationError, match="training_assistant"):
        assistant.validate_assistant_config(config=config)


def test_config_rejects_preencode(config):
    config["action"] = "preencode"
    with pytest.raises(ConfigurationError, match="training_assistant"):
        assistant.validate_assistant_config(config=config)


def test_backend_config_validator_enforces_assistant_pin(config):
    config["model"]["training_assistant"]["revision"] = "wrong"
    with pytest.raises(ConfigurationError, match="training_assistant"):
        validate_h3_config(config)


@pytest.mark.parametrize("explicit_none", (False, True))
def test_absent_assistant_preserves_existing_routes_without_io(config, monkeypatch, explicit_none):
    if explicit_none:
        config["model"]["training_assistant"] = None
    else:
        del config["model"]["training_assistant"]
    config["train"]["stage"] = "stage1"
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", _unexpected)
        patch.setattr(Path, "stat", _unexpected)
        assistant.validate_assistant_config(config=config)
        assistant.verify_assistant_assets(config=config)
        assert assistant.assistant_profile(model=config["model"]) is None
        assert assistant.attach_training_assistant(model=object(), config=config) is None
    assert "training_assistant" not in base_model_profile(config["model"])


def test_assistant_identity_is_portable_and_embedded_in_base_profile(config):
    model = config["model"]
    profile = assistant.assistant_profile(model=model)
    assert profile == {
        "revision": _REVISION,
        "sha256": _SHA256,
        "base_manifest_sha256": "a" * 64,
        "format": _FORMAT,
        "rank": 32,
        "alpha": 32,
        "multiplier": 1.0,
        "training_enabled": True,
        "sampling_enabled": False,
        "guidance_loss": False,
    }
    assert base_model_profile(model)["training_assistant"] == profile
    relocated = copy.deepcopy(model)
    relocated["checkpoint_path"] = "/another/base"
    relocated["training_assistant"]["path"] = "/another/assistant.safetensors"
    assert base_model_profile(model) == base_model_profile(relocated)
    profile["revision"] = "changed returned mapping"
    assert model["training_assistant"]["revision"] == _REVISION


def _joint_contract(config):
    return _checkpoint_contract(
        config=config,
        encoder_profile={"height": config["data"]["height"], "width": config["data"]["width"]},
        silence_profile={},
        base_model={"profile": base_model_profile(config["model"])},
    )


@pytest.fixture
def assets(config, tmp_path):
    manifest = tmp_path / "base" / "assets-manifest.json"
    manifest.parent.mkdir()
    manifest.write_bytes(b'{"release":"unit-test-base"}\n')
    adapter = tmp_path / "assistant.safetensors"
    adapter.write_bytes(b"unit-test assistant bytes\x00" * 50000)
    config["model"]["checkpoint_path"] = str(manifest.parent)
    spec = config["model"]["training_assistant"]
    spec["path"] = str(adapter)
    spec["base_manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    # Exercise real streaming hashes without downloading the pinned production weights.
    # Config pin enforcement is tested separately against the literal release SHA above.
    spec["sha256"] = hashlib.sha256(adapter.read_bytes()).hexdigest()
    return config, manifest, adapter


def test_training_verifies_actual_file_bytes_and_detects_same_size_tamper(assets):
    config, _, adapter = assets
    assistant.verify_assistant_assets(config=config)
    content = adapter.read_bytes()
    adapter.write_bytes(bytes([content[0] ^ 1]) + content[1:])
    with pytest.raises(BackendContractError, match="SHA256"):
        assistant.verify_assistant_assets(config=config)


@pytest.mark.parametrize("kind", ("missing", "directory", "empty"))
def test_training_rejects_missing_or_invalid_assistant(assets, kind):
    config, _, adapter = assets
    adapter.unlink()
    if kind == "directory":
        adapter.mkdir()
    elif kind == "empty":
        adapter.touch()
    with pytest.raises(BackendContractError, match="SHA256"):
        assistant.verify_assistant_assets(config=config)


@pytest.mark.parametrize("action", ("train", "infer"))
@pytest.mark.parametrize("kind", ("missing", "tampered"))
def test_base_manifest_is_always_verified_before_assistant(assets, monkeypatch, action, kind):
    config, manifest, adapter = assets
    config["action"] = action
    if kind == "missing":
        manifest.unlink()
    else:
        manifest.write_bytes(b'{"release":"unit-test-evil"}\n')
    original_open = Path.open

    def open_asset(path, *args, **kwargs):
        assert path != adapter, "assistant opened before base manifest verification"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_asset)
    with pytest.raises(BackendContractError, match="base assets manifest"):
        assistant.verify_assistant_assets(config=config)


def test_inference_checks_base_but_never_touches_missing_assistant(assets, monkeypatch):
    config, manifest, adapter = assets
    config["action"] = "infer"
    adapter.unlink()
    original_open, original_stat = Path.open, Path.stat
    opened = []

    def open_asset(path, *args, **kwargs):
        assert path != adapter
        opened.append(path)
        return original_open(path, *args, **kwargs)

    def stat_asset(path, *args, **kwargs):
        assert path != adapter
        return original_stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_asset)
        patch.setattr(Path, "stat", stat_asset)
        assistant.verify_assistant_assets(config=config)
        assert assistant.attach_training_assistant(model=object(), config=config) is None
    assert opened == [manifest]


class _ReachedFSDP(RuntimeError):
    """Stop actual startup at the boundary before model allocation/wrapping."""


def _fake_startup(monkeypatch, module, config, events):
    """Keep production startup/collectives; replace only heavy dependency boundaries."""
    torch = ModuleType("torch")
    dist = ModuleType("torch.distributed")
    dist.is_initialized = lambda: False
    torch.distributed = dist
    torch.device = lambda *args: "fake-device"
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    monkeypatch.setattr(module, "require_h3_runtime", lambda: (torch, None, None))
    monkeypatch.setattr(module, "seed_process", lambda seed: None)
    monkeypatch.setattr(module, "verify_audio_assets", lambda *args, **kwargs: True)
    config["distributed"].update(world_size=1, sequence_parallel_size=1)
    for key in ("WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        monkeypatch.setenv(key, "1")
    for key in ("RANK", "LOCAL_RANK"):
        monkeypatch.setenv(key, "0")

    class Transformer:
        def enable_anyflow(self, gate):
            assert gate == 0.25
            events.append("anyflow")
            self.delta_embedding = SimpleNamespace(linear_1=object(), linear_2=object())

        def train(self):
            return self

        def eval(self):
            return self

        def requires_grad_(self, enabled):
            assert enabled is False
            return self

        def named_parameters(self):
            return [("base.weight", SimpleNamespace(dtype="bfloat16", numel=lambda: 4))]

    transformer, wrapped, handle = Transformer(), object(), object()

    def load(model_config, *, device):
        events.append("load")
        return SimpleNamespace(
            transformer=transformer, transformer_block_cls=Transformer, fp32_fsdp_units=()
        )

    def inject(model, adapter_config, *, base_identity):
        assert model is transformer
        assert base_identity["profile"] == base_model_profile(config["model"])
        events.append("inject")
        return wrapped, SimpleNamespace(parameters=())

    def attach(*, model, config):
        assert model is wrapped
        assert config["model"].get("training_assistant") is not None
        events.append("attach")
        return handle

    def wrap(model, **kwargs):
        assert model is wrapped
        events.append("wrap")
        raise _ReachedFSDP("reached fake FSDP boundary")

    fsdp = ModuleType("solar.backends.minimax_h3.fsdp")
    fsdp.initialize_distributed = lambda **kwargs: None
    fsdp.finite_clip_norm = _unexpected
    fsdp.wrap_h3_fsdp = wrap
    optimizer = ModuleType("solar.backends.minimax_h3.optimizer")
    optimizer.FP32MasterAdamW = _unexpected
    monkeypatch.setitem(sys.modules, fsdp.__name__, fsdp)
    monkeypatch.setitem(sys.modules, optimizer.__name__, optimizer)
    monkeypatch.setattr(module, "load_transformer", load)
    monkeypatch.setattr("solar.backends.minimax_h3.lora.inject_h3_lora", inject)
    monkeypatch.setattr(module, "attach_training_assistant", attach)
    verify = assistant.verify_assistant_assets

    def verify_assets(*, config):
        events.append("verify")
        return verify(config=config)

    monkeypatch.setattr(module, "verify_assistant_assets", verify_assets)
    return handle


@pytest.mark.parametrize("action", ("train", "infer"))
@pytest.mark.parametrize("present", (False, True))
@pytest.mark.parametrize(
    "stage,objective,event",
    [
        ("stage0p5", "flow_matching", False),
        ("stage1", "flow_matching", False),
        ("stage1", "anyflow_forward_map", False),
        ("stage1", "flow_matching", True),
        ("stage1", "anyflow_forward_map", True),
    ],
)
def test_startup_preflight_and_attachment_through_real_collective(
    assets, monkeypatch, action, present, stage, objective, event
):
    from solar.backends.minimax_h3 import runtime
    from solar.backends.minimax_h3 import runtime as inference

    config, _, adapter = assets
    config["train"].update(stage=stage, objective=objective, anyflow_gate=0.25)
    config["action"] = action
    if event:
        from tests.backends.minimax_h3.test_event_stage1 import event_config

        config["data"]["event"] = {"enabled": True}
        config["model"]["frozen_adapter"] = event_config()["model"]["frozen_adapter"]
    if not present:
        del config["model"]["training_assistant"]
    if action == "infer":
        adapter.unlink()
    events = []
    module = runtime if action == "train" else inference
    handle = _fake_startup(monkeypatch, module, config, events)
    monkeypatch.setattr(
        module, "merge_frozen_adapter", lambda **kwargs: events.append("merge_audio")
    )
    instance = object.__new__(H3TrainingRuntime)
    with pytest.raises(_ReachedFSDP):
        if action == "train":
            instance.__init__(config)
        else:
            inference.run_inference(config)
    expected = (["verify"] if present else []) + ["load"]
    if objective == "anyflow_forward_map":
        expected.append("anyflow")
    if event:
        expected.append("merge_audio")
    expected.append("inject")
    if action == "train" and present:
        expected.append("attach")
    assert events == [*expected, "wrap"]
    if action == "train":
        assert instance.training_assistant is (handle if present else None)


@pytest.mark.parametrize("action", ("train", "infer"))
def test_startup_rejects_bad_base_before_loading_transformer(assets, monkeypatch, action):
    from solar.backends.minimax_h3 import runtime
    from solar.backends.minimax_h3 import runtime as inference

    config, manifest, _ = assets
    config["action"] = action
    manifest.write_bytes(b"tampered base")
    events = []
    _fake_startup(monkeypatch, runtime if action == "train" else inference, config, events)
    with pytest.raises(BackendContractError, match="base assets manifest"):
        if action == "train":
            H3TrainingRuntime(config)
        else:
            inference.run_inference(config)
    assert events == ["verify"]


@pytest.mark.parametrize("failure", (False, True), ids=("success", "exception"))
@pytest.mark.parametrize(
    "initial_enabled", (True, False, None), ids=("enabled", "disabled", "absent")
)
def test_validation_restores_assistant_and_all_rng_states(failure, initial_enabled):
    events = []
    cpu_rng, cuda_rng = random.Random(101), random.Random(202)
    device = object()

    class FakeAssistant:
        enabled = initial_enabled

        @contextmanager
        def disabled(self):
            previous = self.enabled
            self.enabled = False
            events.append("disable")
            try:
                yield
            finally:
                self.enabled = previous
                events.append("restore")

    def get_cuda_rng(observed_device):
        assert observed_device is device
        return cuda_rng.getstate()

    def set_cuda_rng(state, observed_device):
        assert observed_device is device
        cuda_rng.setstate(state)

    instance = object.__new__(H3TrainingRuntime)
    instance.device = device
    instance.torch = SimpleNamespace(
        get_rng_state=cpu_rng.getstate,
        set_rng_state=cpu_rng.setstate,
        cuda=SimpleNamespace(get_rng_state=get_cuda_rng, set_rng_state=set_cuda_rng),
    )
    instance.training_assistant = FakeAssistant() if initial_enabled is not None else None
    instance._reshard_fsdp2_models = lambda: events.append("reshard")
    result = {"validation": "complete"}
    error = RuntimeError("validation generation failed")

    def validate(step):
        assert step == 17
        if instance.training_assistant is not None:
            assert instance.training_assistant.enabled is False
        events.append("validate")
        random.random()
        np.random.random()
        cpu_rng.random()
        cuda_rng.random()
        if failure:
            raise error
        return result

    instance._validate = validate
    python_before, numpy_before = random.getstate(), np.random.get_state()
    cpu_before, cuda_before = cpu_rng.getstate(), cuda_rng.getstate()
    try:
        if failure:
            with pytest.raises(RuntimeError) as caught:
                instance.validate(17)
            assert caught.value is error
        else:
            assert instance.validate(17) is result
        assert random.getstate() == python_before
        numpy_after = np.random.get_state()
        assert numpy_after[0] == numpy_before[0]
        np.testing.assert_array_equal(numpy_after[1], numpy_before[1])
        assert numpy_after[2:] == numpy_before[2:]
        assert cpu_rng.getstate() == cpu_before
        assert cuda_rng.getstate() == cuda_before
        if instance.training_assistant is not None:
            assert instance.training_assistant.enabled is initial_enabled
            assert events == ["disable", "validate", "restore"]
        else:
            assert events == ["validate"]
    finally:
        random.setstate(python_before)
        np.random.set_state(numpy_before)


@pytest.mark.parametrize("corrupt", (None, "base", "assistant"))
def test_attachment_reverifies_assets_before_loading_and_converting(assets, monkeypatch, corrupt):
    config, manifest, adapter = assets
    base, state, pairs, handle = object(), object(), object(), object()
    model = SimpleNamespace(get_base_model=lambda: base)
    events = []

    def load_file(path, *, device):
        assert path == str(adapter)
        assert device == "cpu"
        events.append("load")
        return state

    def convert(*, state: object, model):
        assert state is expected_state
        assert model is base
        events.append("convert")
        return pairs

    def attach(*, model, pairs: object, scale):
        assert model is base
        assert pairs is expected_pairs
        assert scale == 1.0
        events.append("attach")
        return handle

    expected_state, expected_pairs = state, pairs
    for name, attribute, implementation in (
        ("safetensors.torch", "load_file", load_file),
        ("solar.backends.minimax_h3.assistant_weights", "convert_ostris_v3", convert),
        ("solar.runtime.auxiliary_lora", "attach_auxiliary_lora", attach),
    ):
        module = ModuleType(name)
        setattr(module, attribute, implementation)
        monkeypatch.setitem(sys.modules, name, module)
    if corrupt is not None:
        (manifest if corrupt == "base" else adapter).write_bytes(b"corrupt")
        with pytest.raises(BackendContractError, match=r"manifest|SHA256"):
            assistant.attach_training_assistant(model=model, config=config)
        assert events == []
    else:
        assert assistant.attach_training_assistant(model=model, config=config) is handle
        assert events == ["load", "convert", "attach"]


@pytest.mark.parametrize("failure", (False, True), ids=("success", "exception"))
def test_validation_with_real_auxiliary_branch_restores_training_output_and_rng(failure):
    torch = pytest.importorskip("torch")
    from solar.runtime.auxiliary_lora import attach_auxiliary_lora

    class TaskLinear(torch.nn.Linear):
        def __init__(self):
            super().__init__(2, 2, bias=False)
            self.weight.requires_grad_(False)
            self.task_delta = torch.nn.Parameter(torch.ones(2, 2))

        def forward(self, x):
            return super().forward(x) + torch.nn.functional.linear(x, self.task_delta)

    with torch.random.fork_rng(devices=[]):
        model = TaskLinear()
        x = torch.ones(1, 2)
        task_output = model(x).detach().clone()
        controller = attach_auxiliary_lora(
            model=model,
            pairs={"": {"A": torch.ones(1, 2), "B": torch.ones(2, 1)}},
            scale=1.0,
        )
        training_output = model(x).detach().clone()
        assert not torch.equal(training_output, task_output)
        state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        instance = object.__new__(H3TrainingRuntime)
        instance.training_assistant = controller
        instance.device = "cpu"
        cuda_rng = random.Random(9)
        instance.torch = SimpleNamespace(
            get_rng_state=torch.get_rng_state,
            set_rng_state=torch.set_rng_state,
            cuda=SimpleNamespace(
                get_rng_state=lambda device: cuda_rng.getstate(),
                set_rng_state=lambda state, device: cuda_rng.setstate(state),
            ),
        )
        instance._reshard_fsdp2_models = lambda: None
        result = {"loss": 0.0}

        def validate(step):
            assert step == 19
            assert controller.enabled is False
            torch.testing.assert_close(model(x), task_output)
            assert model.task_delta.requires_grad
            torch.rand(7)
            cuda_rng.random()
            if failure:
                raise RuntimeError("sampling failed")
            return result

        instance._validate = validate
        cpu_before, cuda_before = torch.get_rng_state().clone(), cuda_rng.getstate()
        if failure:
            with pytest.raises(RuntimeError, match="sampling failed"):
                instance.validate(19)
        else:
            assert instance.validate(19) is result
        assert controller.enabled
        assert torch.equal(torch.get_rng_state(), cpu_before)
        assert cuda_rng.getstate() == cuda_before
        torch.testing.assert_close(model(x), training_output)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, state[key])
        model(x).sum().backward()
        assert model.task_delta.grad is not None
        assert torch.count_nonzero(model.task_delta.grad) == 4
        assert all(parameter.grad is None for parameter in model._auxiliary_lora.parameters())
