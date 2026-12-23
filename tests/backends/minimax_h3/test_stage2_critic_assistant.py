"""Critic-only frozen CFG branches and portable resume identity."""

import copy
import hashlib
from types import SimpleNamespace

import pytest

from solar.backends.minimax_h3 import assistant
from solar.backends.minimax_h3.config import validate_h3_config
from solar.backends.minimax_h3.runtime import _base_model_profile, _checkpoint_contract
from solar.checkpoint import assert_resume_compatible
from solar.config import load_config
from solar.errors import BackendContractError, CheckpointError, ConfigurationError
from tests.backends.minimax_h3.audio_recipes import STAGE0P5, STAGE1, cfg_adapter
from tests.backends.minimax_h3.test_stage2_audio import configuration


def assistant_configuration():
    cfg = configuration()
    cfg["model"]["critic_training_assistant"] = cfg_adapter()
    return cfg


def test_stage2_example_defaults_to_cfg_free_critic():
    cfg = configuration()
    assert cfg["model"]["training_assistant"] is None
    assert cfg["model"]["critic_training_assistant"] is None
    assert validate_h3_config(cfg).stage == "stage2"


@pytest.mark.parametrize("warmup", [-1, True, 1.5, "100", None])
def test_invalid_critic_warmup_rejected(warmup):
    config = configuration()
    config["train"]["critic_warmup_steps"] = warmup
    with pytest.raises(ConfigurationError, match="critic_warmup_steps"):
        validate_h3_config(config)


@pytest.mark.parametrize("path", [STAGE0P5, STAGE1])
def test_critic_options_cannot_change_other_stages(path):
    config = load_config(path).mutable_copy()
    config["train"]["critic_warmup_steps"] = 100
    with pytest.raises(ConfigurationError, match="critic_warmup_steps"):
        validate_h3_config(config)
    config["train"].pop("critic_warmup_steps")
    config["model"]["critic_training_assistant"] = assistant_configuration()["model"][
        "critic_training_assistant"
    ]
    with pytest.raises(ConfigurationError, match="critic_training_assistant"):
        validate_h3_config(config)


def test_critic_identity_is_portable_and_does_not_change_student_base():
    config = assistant_configuration()

    def contract(cfg):
        return _checkpoint_contract(
            config=cfg,
            encoder_profile={},
            silence_profile={},
            base_model={"profile": _base_model_profile(cfg["model"])},
        )

    original = contract(config)
    profile = original.extras["critic_training_assistant"]
    assert "path" not in profile and profile["score_query_enabled"] is True
    assert "training_assistant" not in original.extras["base_model"]["profile"]
    moved = copy.deepcopy(config)
    moved["model"]["critic_training_assistant"]["path"] = "/different/mount/assistant"
    assert_resume_compatible(original, contract(moved))
    moved["model"]["critic_training_assistant"] = None
    with pytest.raises(CheckpointError):
        assert_resume_compatible(original, contract(moved))


def test_critic_asset_checks_use_its_own_pin_and_inference_never_attaches(tmp_path):
    config = assistant_configuration()
    manifest = tmp_path / "assets-manifest.json"
    manifest.write_bytes(b"base")
    weights = tmp_path / "assistant.safetensors"
    weights.write_bytes(b"frozen critic weights")
    config["model"]["checkpoint_path"] = str(tmp_path)
    spec = config["model"]["critic_training_assistant"]
    spec.update(
        path=str(weights),
        sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        base_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
    )
    assistant.verify_assistant_assets(config=config, key="critic_training_assistant")
    weights.write_bytes(b"tampered")
    with pytest.raises(BackendContractError, match="SHA256"):
        assistant.verify_assistant_assets(config=config, key="critic_training_assistant")
    config["action"] = "infer"
    weights.unlink()
    assert (
        assistant.attach_training_assistant(
            model=object(), config=config, key="critic_training_assistant"
        )
        is None
    )


def test_only_critic_receives_frozen_assistant_before_fsdp(monkeypatch):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3 import fsdp, lora, optional, stage2_audio_weights
    from solar.backends.minimax_h3.stage2_runtime import H3SGFTrainingRuntime
    from solar.runtime.auxiliary_lora import attach_auxiliary_lora

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(2, 2, bias=False)
            self.task = torch.nn.Parameter(torch.zeros(2, 2))

        def forward(self, x):
            return self.projection(x) + torch.nn.functional.linear(x, self.task)

    def load(*args, **kwargs):
        return SimpleNamespace(transformer=Model(), transformer_block_cls=Model, fp32_fsdp_units=())

    def inject(model, *args, **kwargs):
        model.task.requires_grad_(True)
        return model, SimpleNamespace(parameters=(model.task,))

    def attach(*, model, config, key):
        assert key == "critic_training_assistant"
        assert config["model"]["training_assistant"] is None
        return attach_auxiliary_lora(
            model=model, pairs={"projection": {"A": torch.eye(2), "B": torch.eye(2)}}, scale=1.0
        )

    wrapped = []

    def wrap(model, **kwargs):
        wrapped.append(hasattr(model.projection, "_auxiliary_lora"))
        assert kwargs["ignored_parameters"] == (model.task,)
        return model

    monkeypatch.setattr(optional, "load_transformer", load)
    monkeypatch.setattr(lora, "inject_h3_lora", inject)
    monkeypatch.setattr(fsdp, "wrap_h3_fsdp", wrap)
    monkeypatch.setattr(assistant, "attach_training_assistant", attach)
    monkeypatch.setattr(stage2_audio_weights, "load_joint_sgf_weights", lambda **kw: kw["role"])
    runtime = H3SGFTrainingRuntime.__new__(H3SGFTrainingRuntime)
    runtime.config = assistant_configuration()
    runtime.model_cfg = runtime.config["model"]
    runtime.checkpoint_cfg = runtime.config["checkpoint"]
    runtime.torch, runtime.dist, runtime.device = torch, torch.distributed, "cpu"
    runtime.topology = SimpleNamespace(local_rank=0, raw_rank=0)
    runtime.initialization, runtime.is_main = {}, False
    teacher, _ = runtime._build_score_role(trainable=False)
    critic, task = runtime._build_score_role(trainable=True)
    assert wrapped == [False, True]
    assert runtime.critic_training_assistant.enabled
    assert not any(p.requires_grad for p in teacher.parameters())
    assert [p for p in critic.parameters() if p.requires_grad] == [critic.task]
    before = copy.deepcopy(critic.state_dict())
    x = torch.ones(1, 2)
    with torch.no_grad():
        torch.testing.assert_close(critic(x) - teacher(x), x)
    optimizer = torch.optim.SGD(task.parameters, lr=0.1)
    critic(x).square().mean().backward()
    optimizer.step()
    for name, value in critic.state_dict().items():
        if name != "task":
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert runtime.critic_training_assistant.enabled
