"""Real CPU updates and transactional resume for the joint three-role route."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from solar.backends.minimax_h3.runtime import H3TrainingRuntime, _checkpoint_contract
from solar.backends.minimax_h3.stage2_runtime import H3SGFTrainingRuntime
from solar.checkpoint import CheckpointTransaction, assert_resume_compatible, verify_checkpoint
from solar.errors import BackendContractError, CheckpointError
from tests.backends.minimax_h3.audio_recipes import stage0p5_with_adapter
from tests.backends.minimax_h3.test_frozen_audio_adapter import contract as source_contract
from tests.backends.minimax_h3.test_stage1_audio import configuration as stage1_configuration
from tests.backends.minimax_h3.test_stage2_audio import EXAMPLE, configuration, fixture


def make_runtime(tmp_path, monkeypatch, *, warmup=5):
    torch, model, core, batch = fixture()
    _, critic, _, _ = fixture()
    _, teacher, _, _ = fixture()
    teacher.requires_grad_(False)
    with torch.no_grad():
        teacher.video_scale.fill_(0.04)
        teacher.audio_scale.fill_(0.05)

    class LoRA:
        def __init__(self, module):
            self.parameter_by_key = dict(module.named_parameters())
            self.parameters = tuple(module.parameters())

        def metadata(self):
            return {"state_keys": list(self.parameter_by_key)}

        def state_dict(self):
            return {k: v.detach().clone() for k, v in self.parameter_by_key.items()}

        def load_state_dict(self, state, broadcast=False):
            with torch.no_grad():
                for k, p in self.parameter_by_key.items():
                    p.copy_(state[k])

    runtime = H3SGFTrainingRuntime.__new__(H3SGFTrainingRuntime)
    runtime.config = configuration()
    runtime.config["runtime"]["output_dir"] = str(tmp_path)
    runtime.config["distributed"]["world_size"] = 4
    runtime.config["train"]["global_batch_size"] = 1
    runtime.config["train"]["critic_warmup_steps"] = warmup
    runtime.train_cfg = runtime.config["train"]
    runtime.checkpoint_cfg = runtime.config["checkpoint"]
    runtime.runtime_cfg = runtime.config["runtime"]
    runtime.stage, runtime._global_step, runtime.student_step = "stage2", 0, 0
    runtime.torch, runtime.dist = torch, torch.distributed
    runtime.device, runtime.rank, runtime.is_main = "cpu", 0, True
    runtime.topology = SimpleNamespace(raw_world_size=1, raw_rank=0)
    runtime.model, runtime.teacher, runtime.core, runtime.lora = model, teacher, core, LoRA(model)
    runtime.optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    runtime.scheduler = torch.optim.lr_scheduler.LambdaLR(runtime.optimizer, lambda _: 1.0)
    optimizer = torch.optim.AdamW(critic.parameters(), lr=1e-4)
    runtime.extra_roles = {
        "critic": dict(
            model=critic,
            lora=LoRA(critic),
            optimizer=optimizer,
            scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0),
        )
    }
    runtime.ema = None
    runtime._finite_clip_norm = lambda params, limit: (
        True,
        float(torch.nn.utils.clip_grad_norm_(tuple(params), limit)),
    )
    runtime._next_batch_collective = lambda: batch
    runtime.reader = SimpleNamespace(state_dict=lambda: {}, load_state_dict=lambda state: None)
    runtime._weights_id = "source"
    runtime.contract = _checkpoint_contract(
        config=runtime.config, encoder_profile={}, silence_profile={}, base_model={}
    )
    runtime.contract = replace(
        runtime.contract,
        extras={
            **runtime.contract.extras,
            "initialization": {role: role for role in ("student", "teacher", "critic")},
        },
    )
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *a: torch.get_rng_state())
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, *a: None)
    return runtime


def test_outer_step_ratio_checkpoint_resume_and_inference(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.runtime import _load_adapter_checkpoint

    runtime = make_runtime(tmp_path, monkeypatch)
    student = copy.deepcopy(runtime.model.state_dict())
    critic = copy.deepcopy(runtime.extra_roles["critic"]["model"].state_dict())
    teacher = copy.deepcopy(runtime.teacher.state_dict())
    for step in range(6):
        stats = runtime.train_outer_step()
        assert stats["student_updated"] == (step == 5)
        assert stats["critic_audio_supervised_fraction"] == 1
        if step < 5:
            for key, value in runtime.model.state_dict().items():
                torch.testing.assert_close(value, student[key], rtol=0, atol=0)
    assert runtime.student_step == 1 and runtime.global_step == 6
    assert all(not torch.equal(v, student[k]) for k, v in runtime.model.state_dict().items())
    assert all(
        not torch.equal(v, critic[k])
        for k, v in runtime.extra_roles["critic"]["model"].state_dict().items()
    )
    for k, v in runtime.teacher.state_dict().items():
        torch.testing.assert_close(v, teacher[k], rtol=0, atol=0)
    H3TrainingRuntime.save_checkpoint(runtime, 6)
    saved = next(tmp_path.rglob("checkpoint-manifest.json")).parent
    verified = verify_checkpoint(saved)
    assert "critic.pt" in {f.path for f in verified.files}
    next_stats = runtime.train_outer_step()
    expected = copy.deepcopy(runtime.extra_roles["critic"]["model"].state_dict())
    restored = make_runtime(tmp_path, monkeypatch)
    restored.load_checkpoint(str(saved))
    restored._check_ema_boundary()
    assert restored.student_step == 1 and restored.global_step == 6
    # Restore the same conditioning batch for the next optimizer update.
    restored._next_batch_collective = runtime._next_batch_collective
    got = restored.train_outer_step()
    assert got["loss_critic"] == next_stats["loss_critic"]
    for k, v in restored.extra_roles["critic"]["model"].state_dict().items():
        torch.testing.assert_close(v, expected[k], rtol=0, atol=0)
    inference_contract = replace(
        runtime.contract,
        extras={k: v for k, v in runtime.contract.extras.items() if k != "initialization"},
    )
    assert (
        _load_adapter_checkpoint(
            str(saved),
            restored.lora,
            torch=torch,
            expected_contract=inference_contract,
            weight_source="live",
            broadcast=False,
        )
        == verified.manifest_digest
    )
    with pytest.raises(BackendContractError, match="EMA"):
        _load_adapter_checkpoint(
            str(saved),
            restored.lora,
            torch=torch,
            expected_contract=inference_contract,
            weight_source="ema",
            broadcast=False,
        )
    # Long training has a separate EMA parent in its provenance.
    runtime.contract = replace(
        runtime.contract,
        extras={
            **runtime.contract.extras,
            "initialization": {**runtime.contract.extras["initialization"], "ema": "short:ema"},
        },
    )
    runtime.runtime_cfg["output_dir"] = str(tmp_path / "four_parents")
    H3TrainingRuntime.save_checkpoint(runtime, runtime.global_step)
    other = next((tmp_path / "four_parents").rglob("checkpoint-manifest.json")).parent
    assert (
        _load_adapter_checkpoint(
            str(other),
            restored.lora,
            torch=torch,
            expected_contract=inference_contract,
            weight_source="live",
            broadcast=False,
        )
        == verify_checkpoint(other).manifest_digest
    )
    changed = replace(runtime.contract, extras={**runtime.contract.extras, "initialization": {}})
    with pytest.raises(CheckpointError):
        assert_resume_compatible(runtime.contract, changed)


def test_100_critic_updates_freeze_student_and_resume_across_boundary(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    runtime = make_runtime(tmp_path, monkeypatch, warmup=100)
    student = copy.deepcopy(runtime.model.state_dict())
    teacher = copy.deepcopy(runtime.teacher.state_dict())
    for _ in range(99):
        assert runtime.train_outer_step()["critic_warmup"] == 1
    assert runtime.student_step == 0 and runtime.ema is None
    assert runtime.optimizer.state_dict()["state"] == {}
    assert runtime.scheduler.last_epoch == 0
    for key, value in runtime.model.state_dict().items():
        torch.testing.assert_close(value, student[key], rtol=0, atol=0)
    H3TrainingRuntime.save_checkpoint(runtime, 99)
    saved = next(tmp_path.rglob("checkpoint-manifest.json")).parent
    expected = [runtime.train_outer_step() for _ in range(7)]
    student_after = copy.deepcopy(runtime.model.state_dict())
    critic_after = copy.deepcopy(runtime.extra_roles["critic"]["model"].state_dict())
    restored = make_runtime(tmp_path, monkeypatch, warmup=100)
    restored.load_checkpoint(str(saved))
    restored._next_batch_collective = runtime._next_batch_collective
    got = [restored.train_outer_step() for _ in range(7)]
    assert [x["student_updated"] for x in got] == [0, 1, 0, 0, 0, 0, 1]
    assert [x["critic_warmup"] for x in got] == [1, 0, 0, 0, 0, 0, 0]
    assert restored.student_step == 2 and restored.global_step == 106
    assert restored.scheduler.last_epoch == 2
    assert restored.extra_roles["critic"]["scheduler"].last_epoch == 106
    for actual, wanted in zip(got, expected, strict=True):
        assert actual["loss_student"] == wanted["loss_student"]
        assert actual["loss_critic"] == wanted["loss_critic"]
    for module, state in (
        (restored.model, student_after),
        (restored.teacher, teacher),
        (restored.extra_roles["critic"]["model"], critic_after),
    ):
        for key, value in module.state_dict().items():
            torch.testing.assert_close(value, state[key], rtol=0, atol=0)
    changed = make_runtime(tmp_path, monkeypatch, warmup=5)
    with pytest.raises(BackendContractError, match="exact-resume contract mismatch"):
        changed.load_checkpoint(str(saved))


@pytest.mark.parametrize("role", ["student", "teacher", "critic"])
@pytest.mark.parametrize("source", ["live", "ema"])
def test_initialization_reads_only_verified_task_lora(tmp_path, role, source):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.stage2_audio_weights import load_joint_sgf_weights

    if role == "student":
        cfg = stage1_configuration("anyflow_forward_map")
    else:
        cfg = stage0p5_with_adapter()
        cfg["model"]["camera_translation_transform"] = "logd4"
    c = source_contract(cfg)
    key = "base_model.model.projection.lora_A.weight"
    parameter = torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.bfloat16))
    with CheckpointTransaction(tmp_path / role) as tx:
        torch.save({"state": {key: torch.ones_like(parameter)}}, tx.path / "adapter.pt")
        torch.save(
            {"schema": "solarwm.minimax-h3-ema.v1", "shadow": {key: torch.full((2, 3), 2.0)}},
            tx.path / "ema.pt",
        )
        saved = tx.commit(
            step=10, contract=c, required_components=("adapter.pt", "ema.pt"), metadata={}
        )
    config = configuration()
    # Exercise legacy CFG sources with their original stage and camera convention.
    config["model"]["camera_translation_transform"] = c.camera_translation_transform
    config["checkpoint"]["initialization"][role]["stage"] = c.stage
    path = tmp_path / "encoder.json"
    path.write_text(json.dumps(c.extras["encoder_profile"]))
    config["data"]["encoder_contract_path"] = str(path)
    config["checkpoint"]["initialization"][role].update(path=str(saved.path), weight_source=source)
    lora = SimpleNamespace(parameter_by_key={key: parameter})
    receipt = load_joint_sgf_weights(config=config, role=role, lora=lora)
    assert saved.manifest_digest in receipt
    assert bool((parameter == (1 if source == "live" else 2)).all())
    assert "training_assistant" in c.extras["base_model"]["profile"]
    assert config["model"]["training_assistant"] is None
    # Byte verification must reject a replaced weight file before parameters change.
    before = parameter.detach().clone()
    with (saved.path / "adapter.pt").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(CheckpointError):
        load_joint_sgf_weights(config=config, role=role, lora=lora)
    torch.testing.assert_close(parameter, before)


@pytest.mark.parametrize("change", ["video-only", "event", "encoder", "base", "audio", "stage"])
def test_initialization_rejects_incompatible_contract_before_copy(tmp_path, monkeypatch, change):
    from solar.backends.minimax_h3 import artifacts, stage2_audio_weights

    config = configuration()
    c = source_contract(stage1_configuration("anyflow_forward_map"))
    config["model"]["camera_translation_transform"] = c.camera_translation_transform
    config["checkpoint"]["initialization"]["student"]["stage"] = c.stage
    original = copy.deepcopy(c.extras["encoder_profile"])
    if change == "video-only":
        c = replace(c, data_generation="h3.158f.v1")
    elif change == "stage":
        c = replace(c, stage="stage0p5")
    else:
        extras = copy.deepcopy(c.extras)
        if change == "event":
            extras["event"] = {"enabled": True}
        elif change == "encoder":
            extras["encoder_profile"]["extras"]["audio_vae"]["files"]["config.json"] = "c" * 64
        elif change == "base":
            extras["base_model"]["profile"]["frozen_adapter"] = {}
        else:
            extras["audio"]["loss_weight"] = 0.0
        c = replace(c, extras=extras)
    monkeypatch.setattr(
        stage2_audio_weights, "verify_checkpoint", lambda _: SimpleNamespace(contract=c)
    )
    monkeypatch.setattr(artifacts, "read_encoder_contract", lambda _: ({}, original))
    with pytest.raises(BackendContractError):
        stage2_audio_weights.load_joint_sgf_weights(config=config, role="student", lora=object())


def test_supervised_scale_counts_logical_samples_once(monkeypatch):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3 import stage2_audio_runtime as joint

    runtime = SimpleNamespace(
        torch=torch,
        device="cpu",
        dist=SimpleNamespace(is_initialized=lambda: True),
        _next_batch_collective=lambda: None,
        core=SimpleNamespace(
            audio_validity=lambda _: torch.ones(263), prepare_inputs=lambda _: "inputs"
        ),
    )

    def all_reduce(tensor):
        torch.testing.assert_close(tensor, torch.zeros(2, dtype=torch.float64))
        tensor.copy_(torch.tensor([64.0, 16.0]))

    monkeypatch.setattr(joint, "get_sp_rank", lambda: 3)
    runtime.dist.all_reduce = all_reduce
    inputs, _, scale = joint._inputs(runtime)
    assert inputs == "inputs" and scale == 4.0


def test_native_short_to_long_split_uses_distinct_live_ema_and_critic(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3 import audio
    from solar.backends.minimax_h3.stage2_audio_weights import load_joint_sgf_weights
    from solar.config import load_config

    short = configuration()
    long = load_config(EXAMPLE.with_name("stage2-long-158f-audio-lora384-sp4.yaml")).mutable_copy()
    long["model"]["camera_translation_transform"] = "linear_d32"
    long["train"]["student_sink_video_latents"] = 3
    long["data"]["long"]["allow_condition_only"] = True
    contract = source_contract(short)
    profile = contract.extras["encoder_profile"]
    monkeypatch.setattr(audio, "audio_vae_identity", lambda model: profile["extras"]["audio_vae"])
    key = "base_model.model.projection.lora_A.weight"
    param = torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.bfloat16))
    lora = SimpleNamespace(parameter_by_key={key: param})
    with CheckpointTransaction(tmp_path / "short") as tx:
        torch.save({"state": {key: torch.ones_like(param)}}, tx.path / "adapter.pt")
        torch.save(
            {"schema": "solarwm.minimax-h3-ema.v1", "shadow": {key: torch.full((2, 3), 2.0)}},
            tx.path / "ema.pt",
        )
        torch.save({"adapter": {key: torch.full_like(param, 3.0)}}, tx.path / "critic.pt")
        saved = tx.commit(
            step=10,
            contract=contract,
            required_components=("adapter.pt", "ema.pt", "critic.pt"),
            metadata={},
        )
    for role, src, value in (("student", "live", 1), ("ema", "ema", 2), ("critic", "live", 3)):
        long["checkpoint"]["initialization"][role] = dict(
            path=str(saved.path), stage="stage2", weight_source=src
        )
        receipt = load_joint_sgf_weights(config=long, role=role, lora=lora)
        assert saved.manifest_digest in receipt
        assert (param == value).all()
    long["train"]["student_sink_video_latents"] = 0
    with pytest.raises(BackendContractError, match="sink"):
        load_joint_sgf_weights(config=long, role="student", lora=lora)
