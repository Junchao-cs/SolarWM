"""Audio opt-in, independent loss/gradient oracles and camera-only compatibility."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from solar.backends.minimax_h3.artifacts import h3_encoder_contract
from solar.backends.minimax_h3.audio import (
    audio_checkpoint_config,
    audio_enabled,
    read_audio_tensors,
    require_audio_profile,
)
from solar.backends.minimax_h3.config import validate_h3_config
from solar.backends.minimax_h3.runtime import H3TrainingRuntime, _checkpoint_contract
from solar.backends.minimax_h3.stage0p5 import H3Stage0p5Core
from solar.checkpoint import assert_resume_compatible
from solar.config import load_config
from solar.errors import ConfigurationError, DataContractError
from tests.backends.minimax_h3.audio_recipes import (
    AUDIO,
    EVENT,
    MEMORY,
    STAGE0P5,
    STAGE1,
    cfg_adapter,
    stage0p5_with_adapter,
)

ROOT = Path(__file__).resolve().parents[3]
LEGACY = ROOT / "configs/solar_wm/minimax_h3/stage0p5-158f-lora384-sp2.yaml"
INVCFG_S1P5 = AUDIO / "stage1p5-rf-inversecfg-158f-audio-lora384-sp2.yaml"


def test_audio_examples_resolve():
    stage2 = AUDIO / "stage2-158f-audio-lora384-sp4.yaml"
    long_stage2 = AUDIO / "stage2-long-158f-audio-lora384-sp4.yaml"
    infer_stage2 = AUDIO / "infer-stage2-source-length-audio-sp4.yaml"
    bid_infer = AUDIO / "infer-stage0p5-158f-audio.yaml"
    examples = {
        bid_infer,
        EVENT,
        MEMORY,
        STAGE0P5,
        STAGE1,
        INVCFG_S1P5,
        stage2,
        long_stage2,
        infer_stage2,
        AUDIO / "infer-stage2-source-length-audio-memory-sp4.yaml",
    }
    assert set(AUDIO.glob("*.yaml")) == examples
    for path in AUDIO.glob("*.yaml"):
        config = load_config(path).mutable_copy()
        assert validate_h3_config(config).stage == config["train"]["stage"]
        assert config["data"]["av"]["enabled"] is True
        if path != bid_infer:
            assert config["train"]["speedup"] is True
            assert config["train"]["audio_loss_weight"] == 1.0
        assert not any(
            value in path.read_text()
            for value in (
                "/scratch-data",
                "gs://",
                "9.134.",
                "/data/workspace",
                "checkpoint_model_",
            )
        )
    bid = load_config(bid_infer).values
    assert bid["checkpoint"] == {
        "format": "solarwm_lora",
        "weight_source": "ema",
        "resume_from": "checkpoints/SolarWM-Lite-h3-33B-bid-stage0p5-158f-cfg",
    }
    assert bid["train"]["causal_mode"] == "bidirectional"
    assert bid["train"]["audio_loss_weight"] == 0.3
    assert bid["inference"]["audio"] is True
    assert bid["model"]["camera_translation_transform"] == "logd4"
    assert bid["validation"]["num_inference_steps"] == 30
    default = load_config(STAGE0P5).values
    assert default["model"]["training_assistant"] is None
    assert default["train"]["inverse_cfg"]["enabled"] is True
    assert "initialization" not in default["checkpoint"]
    assert default["checkpoint"]["ema"]["decay"] == 0.995


def test_cfg_assistant_is_optional_for_camera_stage0p5_independently_of_audio():
    legacy = load_config(LEGACY).mutable_copy()
    profile = cfg_adapter()
    legacy["model"]["training_assistant"] = profile
    validate_h3_config(legacy)
    assert not audio_enabled(legacy)
    del legacy["model"]["training_assistant"]
    validate_h3_config(legacy)


def test_stage0p5_audio_config_cannot_be_relabelled_as_stage2():
    config = stage0p5_with_adapter()
    config["train"]["stage"] = "stage2"
    with pytest.raises(ConfigurationError, match=r"Stage0\.5"):
        validate_h3_config(config)


@pytest.mark.parametrize("weight", [0, -1, float("inf"), float("nan"), True])
def test_audio_loss_weight_is_explicit_and_finite(weight):
    config = load_config(STAGE0P5).mutable_copy()
    config["train"]["audio_loss_weight"] = weight
    with pytest.raises(ConfigurationError, match="audio_loss_weight"):
        validate_h3_config(config)


def test_disabled_audio_retains_the_legacy_corpus_and_objective():
    legacy = load_config(LEGACY).mutable_copy()
    legacy["data"]["av"] = {"profile": "native24_158f_v1", "enabled": False}
    validate_h3_config(legacy)
    assert audio_checkpoint_config(legacy) is None
    legacy["train"]["audio_loss_weight"] = 0.3
    with pytest.raises(ConfigurationError, match="audio_loss_weight"):
        validate_h3_config(legacy)


def test_camera_warm_start_loads_only_the_declared_student(monkeypatch):
    from solar.backends.minimax_h3 import weights

    config = load_config(STAGE0P5).mutable_copy()
    config["model"]["training_assistant"] = None
    config["checkpoint"]["initialization"] = {
        "student": {
            "path": "/path/to/checkpoints/camera",
            "stage": "stage0p5",
            "weight_source": "ema",
        }
    }
    instance = H3TrainingRuntime.__new__(H3TrainingRuntime)
    instance.stage = "stage0p5"
    instance.config = config
    instance.checkpoint_cfg = config["checkpoint"]
    instance.lora = object()
    calls = []

    def load_student(spec, lora, *, expected_camera_translation_transform):
        calls.append((spec, lora, expected_camera_translation_transform))
        return "camera-ema"

    monkeypatch.setattr(weights, "load_initial_weights", load_student)
    instance._initialize_adapter()
    assert calls == [
        (config["checkpoint"]["initialization"]["student"], instance.lora, "linear_d32")
    ]
    assert instance._weights_id == "camera-ema"


def test_audio_checkpoint_changes_are_checked_without_changing_legacy_identity():
    legacy = load_config(LEGACY).mutable_copy()
    kwargs = dict(encoder_profile={}, silence_profile={}, base_model={})
    original = _checkpoint_contract(**kwargs)
    assert _checkpoint_contract(**kwargs, config=legacy) == original
    audio = load_config(STAGE0P5).mutable_copy()
    joint = _checkpoint_contract(**kwargs, config=audio)
    assert joint.data_generation == "h3.158f.audio.v1"
    assert joint.extras["audio"]["loss_weight"] == 1.0
    with pytest.raises(Exception, match=r"data_generation|extras"):
        assert_resume_compatible(original, joint)
    changed = copy.deepcopy(audio)
    changed["train"]["audio_loss_weight"] = 0.4
    with pytest.raises(Exception, match="extras"):
        assert_resume_compatible(joint, _checkpoint_contract(**kwargs, config=changed))


def test_audio_encoder_contract_and_tensor_integrity():
    torch = pytest.importorskip("torch")
    identity = {
        "schema": "solar.h3-audio-vae.v1",
        "files": {"config.json": "a" * 64, "model.safetensors": "b" * 64},
    }
    profile = json.loads(
        json.dumps(h3_encoder_contract(audio_enabled=True, audio_vae=identity).as_dict())
    )
    require_audio_profile(profile)
    altered = copy.deepcopy(profile)
    altered["extras"]["audio"]["sample_rate"] = 48000
    with pytest.raises(DataContractError, match="profile"):
        require_audio_profile(altered)
    values = dict(
        has_audio=torch.tensor([False]),
        audio_latents=torch.zeros(2, 32, 263, dtype=torch.bfloat16),
        audio_valid_fraction=torch.zeros(263),
    )
    assert read_audio_tensors(values) == (False, None, None)
    values["audio_valid_fraction"][0] = 1
    with pytest.raises(DataContractError, match="missing audio"):
        read_audio_tensors(values)
    values["has_audio"][0] = True
    assert read_audio_tensors(values)[0] is True
    values["audio_valid_fraction"][0] = float("nan")
    with pytest.raises(DataContractError, match="finite"):
        read_audio_tensors(values)


def _core(*, audio=True, constant=False):
    torch = pytest.importorskip("torch")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.25))

        def forward(self, **kwargs):
            v, a = kwargs["hidden_states"], kwargs["audio_hidden_states"]
            return (
                (torch.ones_like(v), torch.ones_like(a))
                if constant
                else (self.scale * v, self.scale * a)
            )

    model = Model()
    silence = torch.full((2, 32, 263), -0.05)
    core = H3Stage0p5Core(
        model,
        silence,
        torch.device("cpu"),
        audio_enabled=audio,
        audio_loss_weight=0.3 if audio else 0.0,
    )
    batch = SimpleNamespace(
        target_latents=torch.full((24, 47, 48, 84), 0.2),
        anchor_latents=torch.full((24, 1, 48, 84), 0.1),
        prompt_embeds=torch.zeros(1, 5120),
        text_token_tags=torch.tensor([1]),
        camera_viewmats=torch.eye(4).repeat(47, 1, 1),
        camera_K=torch.eye(3).repeat(47, 1, 1),
        has_audio=True,
        audio_latents=torch.linspace(-0.1, 0.2, 2 * 32 * 263)
        .reshape(2, 32, 263)
        .to(torch.bfloat16),
        audio_valid_fraction=torch.ones(263),
    )
    batch.audio_valid_fraction[-1] = 0.25
    return torch, model, core, batch


@pytest.mark.parametrize("enabled", [False, True])
def test_video_and_joint_loss_match_an_independent_rng_and_gradient_oracle(enabled):
    torch, model, core, batch = _core(audio=enabled)
    core.update_audio_scale = 1.5
    rng = torch.Generator().manual_seed(21)
    torch.randn((1, 24, 1, 48, 84), generator=rng)
    an = torch.randn((1, 526, 32), generator=rng)
    u = torch.rand((), generator=rng)
    at = 1 - 3 * u / (1 + 2 * u)
    vn = torch.randn((1, 24, 47, 48, 84), generator=rng)
    u = torch.rand((), generator=rng)
    vt = 1 - 12 * u / (1 + 11 * u)
    parameter = torch.tensor(0.25, requires_grad=True)
    clean = batch.target_latents[None]
    vl = (parameter * (vt * clean + (1 - vt) * vn) - (clean - vn)).square().mean()
    oracle = vl
    if enabled:
        a = batch.audio_latents.float().permute(0, 2, 1).reshape(1, 526, 32)
        valid = batch.audio_valid_fraction.repeat(2).reshape(1, -1, 1).expand_as(a)
        al = (
            (parameter * (at * a + (1 - at) * an) - (a - an)).square() * valid
        ).sum() / valid.sum()
        oracle = vl + 0.3 * 1.5 * al
    oracle.backward()
    actual = core.forward_loss(batch, noise_seed=21)
    actual.backward()
    torch.testing.assert_close(actual, oracle)
    torch.testing.assert_close(model.scale.grad, parameter.grad)


def test_missing_audio_excludes_audio_gradient_while_recorded_silence_is_supervised():
    torch, model, core, batch = _core()
    batch.has_audio = False
    batch.audio_latents = None
    batch.audio_valid_fraction = None
    loss = core.forward_loss(batch, noise_seed=9)
    loss.backward()
    assert core.last_losses["audio_loss"] == 0 and torch.isfinite(model.scale.grad)
    batch.has_audio = True
    batch.audio_latents = torch.zeros(2, 32, 263, dtype=torch.bfloat16)
    batch.audio_valid_fraction = torch.ones(263)
    core.forward_loss(batch, noise_seed=9)
    assert core.last_losses["audio_loss"] > 0


def test_joint_generation_integrates_audio_and_never_reads_target_audio():
    torch, _, core, batch = _core(constant=True)
    rng = torch.Generator().manual_seed(9)
    torch.randn((1, 24, 1, 48, 84), generator=rng)
    an = torch.randn((1, 526, 32), generator=rng)
    vn = torch.randn((1, 24, 47, 48, 84), generator=rng)
    actual = core.generate(batch, noise_seed=9, num_inference_steps=3)
    torch.testing.assert_close(actual.video, vn + 1, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(actual.audio_rows, an + 1, rtol=2e-6, atol=2e-6)
    batch.audio_latents.fill_(42)
    repeated = core.generate(batch, noise_seed=9, num_inference_steps=3)
    assert torch.equal(actual.video, repeated.video)
    assert torch.equal(actual.audio_rows, repeated.audio_rows)


def test_runtime_missing_audio_scale_counts_logical_samples_once(monkeypatch):
    torch = pytest.importorskip("torch")
    import solar.backends.minimax_h3.runtime as module

    instance = H3TrainingRuntime.__new__(H3TrainingRuntime)
    instance.torch = torch
    instance.device = "cpu"
    instance.core = SimpleNamespace()
    instance.config = {"train": {"stage": "stage0p5"}}
    instance.dist = SimpleNamespace(is_initialized=lambda: False)
    values = iter([SimpleNamespace(has_audio=x) for x in [True, False, True]])
    instance._next_batch_collective = lambda: next(values)
    monkeypatch.setattr(module, "get_sp_rank", lambda: 0)
    instance._prepare_audio_update(3)
    assert instance.core.update_audio_scale == 1.5
    assert len(instance._audio_batches) == 3


@pytest.mark.parametrize("corrupt", [None, "encoder", "payload", "fps", "audio"])
def test_audio_reader_materializes_real_members_and_rejects_mismatches(tmp_path, corrupt):
    import hashlib
    import io
    import tarfile

    torch = pytest.importorskip("torch")
    from safetensors.torch import save

    from solar.backends.minimax_h3.artifacts import H3PreencodedStream
    from solar.runtime import Topology

    identity = {
        "schema": "solar.h3-audio-vae.v1",
        "files": {"config.json": "a" * 64, "model.safetensors": "b" * 64},
    }
    contract = h3_encoder_contract(audio_enabled=True, audio_vae=identity)
    (tmp_path / "encoder.json").write_text(json.dumps(contract.as_dict()))
    tensors = {
        "target_latents": torch.zeros(24, 47, 48, 84, dtype=torch.bfloat16),
        "anchor_latents": torch.zeros(24, 1, 48, 84, dtype=torch.bfloat16),
        "prompt_embeds": torch.zeros(2, 5120, dtype=torch.bfloat16),
        "text_token_tags": torch.zeros(2, dtype=torch.int64),
        "source_frame_indices": torch.arange(158),
        "camera_c2w": torch.eye(4).repeat(158, 1, 1),
        "camera_K": torch.eye(3).repeat(158, 1, 1),
        "has_audio": torch.tensor([True]),
        "audio_latents": torch.zeros(2, 32, 263, dtype=torch.bfloat16),
        "audio_valid_fraction": torch.ones(263),
    }
    if corrupt == "audio":
        tensors["audio_valid_fraction"][0] = -1
    payload = save(tensors)
    with tarfile.open(tmp_path / "data.tar", "w") as archive:
        info = tarfile.TarInfo("sample.h3.safetensors")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    row = dict(
        sample_id="sample",
        key="sample",
        shard="data.tar",
        start_frame=0,
        h3_preencoded_member="sample.h3.safetensors",
        fps=25.0 if corrupt == "fps" else 24.0,
        encoder_contract_digest="0" * 64 if corrupt == "encoder" else contract.digest,
        tensor_digest="0" * 64 if corrupt == "payload" else hashlib.blake2s(payload).hexdigest(),
    )
    (tmp_path / "index.jsonl").write_text(json.dumps(row) + "\n")
    stream = H3PreencodedStream(
        root=str(tmp_path),
        index=str(tmp_path / "index.jsonl"),
        topology=Topology(2, 0, 2, 0, sp_size=2),
        seed=42,
        shuffle_buffer=1,
        encoder_contract_path=str(tmp_path / "encoder.json"),
        audio_enabled=True,
    )
    try:
        if corrupt is not None:
            with pytest.raises(DataContractError):
                stream.next()
        else:
            batch = stream.next()
            assert batch.has_audio and batch.audio_latents.shape == (2, 32, 263)
            assert batch.audio_valid_fraction.sum() == 263
    finally:
        stream.close()


def _distributed_audio_count(rank, rendezvous, stage):
    import torch
    import torch.distributed as dist

    import solar.backends.minimax_h3.runtime as module

    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=4)
    try:
        module.get_sp_rank = lambda: rank % 2
        present = rank // 2 == 0
        runtime = module.H3TrainingRuntime.__new__(module.H3TrainingRuntime)
        runtime.torch = torch
        runtime.device = "cpu"
        runtime.dist = dist
        runtime.core = SimpleNamespace(audio_loss_weight=0.3)
        runtime.config = {"train": {"stage": stage}}
        runtime._next_batch_collective = lambda: SimpleNamespace(
            has_audio=present, audio_valid_fraction=torch.ones(263) if present else None
        )
        runtime._prepare_audio_update(1)
        assert runtime.core.update_audio_scale == 2.0
        runtime.core.last_losses = dict(
            video_loss=2.0 if present else 4.0,
            audio_loss=5.0 if present else 0.0,
            has_audio=float(present),
        )
        assert runtime._audio_metrics() == dict(
            video_loss=3.0, audio_loss=5.0, audio_supervised_fraction=0.5, flow_matching=4.5
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("stage", ["stage0p5", "stage1"])
def test_sp_replicas_count_once_in_distributed_audio_mean(tmp_path, stage):
    torch = pytest.importorskip("torch")
    torch.multiprocessing.start_processes(
        _distributed_audio_count,
        args=(str(tmp_path / "gloo"), stage),
        nprocs=4,
        join=True,
        start_method="fork",
    )


@pytest.mark.parametrize("decay", [0.0, 0.999, 0.9999])
def test_audio_ema_accepts_finite_configurable_decay(decay):
    config = load_config(STAGE0P5).mutable_copy()
    config["checkpoint"]["ema"]["decay"] = decay
    validate_h3_config(config)


@pytest.mark.parametrize("decay", [-0.1, 1.0, float("inf"), float("nan"), True, "0.999"])
def test_audio_ema_rejects_invalid_decay(decay):
    config = load_config(STAGE0P5).mutable_copy()
    config["checkpoint"]["ema"]["decay"] = decay
    with pytest.raises(ConfigurationError, match=r"checkpoint\.ema\.decay"):
        validate_h3_config(config)


def test_audio_ema_override_does_not_change_video_only_contract():
    config = load_config(LEGACY).mutable_copy()
    assert config["checkpoint"]["ema"]["decay"] == 0.9999
    config["checkpoint"]["ema"]["decay"] = 0.999
    with pytest.raises(ConfigurationError, match=r"checkpoint\.ema\.decay"):
        validate_h3_config(config)


@pytest.mark.parametrize("corrupt", [None, "sha256", "unexpected_audio"])
def test_mixed_audio_and_video_only_stream_reads_and_validates(tmp_path, corrupt):
    import hashlib
    import io
    import json
    import tarfile

    torch = pytest.importorskip("torch")
    from safetensors.torch import save

    from solar.backends.minimax_h3.artifacts import H3PreencodedStream, h3_encoder_contract
    from solar.runtime import Topology

    identity = {
        "schema": "solar.h3-audio-vae.v1",
        "files": {"config.json": "a" * 64, "model.safetensors": "b" * 64},
    }
    contract = h3_encoder_contract(audio_enabled=True, audio_vae=identity)
    (tmp_path / "encoder.json").write_text(json.dumps(contract.as_dict()))

    audio_tensors = {
        "target_latents": torch.zeros(24, 47, 48, 84, dtype=torch.bfloat16),
        "anchor_latents": torch.zeros(24, 1, 48, 84, dtype=torch.bfloat16),
        "prompt_embeds": torch.zeros(2, 5120, dtype=torch.bfloat16),
        "text_token_tags": torch.zeros(2, dtype=torch.int64),
        "source_frame_indices": torch.arange(158),
        "camera_c2w": torch.eye(4).repeat(158, 1, 1),
        "camera_K": torch.eye(3).repeat(158, 1, 1),
        "has_audio": torch.tensor([True]),
        "audio_latents": torch.zeros(2, 32, 263, dtype=torch.bfloat16),
        "audio_valid_fraction": torch.ones(263),
    }
    video_tensors = {
        "target_latents": torch.zeros(24, 47, 48, 84, dtype=torch.bfloat16),
        "anchor_latents": torch.zeros(24, 1, 48, 84, dtype=torch.bfloat16),
        "prompt_embeds": torch.zeros(2, 5120, dtype=torch.bfloat16),
        "text_token_tags": torch.zeros(2, dtype=torch.int64),
        "source_frame_indices": torch.arange(1, 159),
        "camera_c2w": torch.eye(4).repeat(158, 1, 1),
        "camera_K": torch.eye(3).repeat(158, 1, 1),
    }
    if corrupt == "unexpected_audio":
        video_tensors["has_audio"] = torch.tensor([False])
    audio_payload = save(audio_tensors)
    video_payload = save(video_tensors)

    with tarfile.open(tmp_path / "audio.tar", "w") as archive:
        info = tarfile.TarInfo("a.safetensors")
        info.size = len(audio_payload)
        archive.addfile(info, io.BytesIO(audio_payload))
    with tarfile.open(tmp_path / "video.tar", "w") as archive:
        info = tarfile.TarInfo("v.h3.safetensors")
        info.size = len(video_payload)
        archive.addfile(info, io.BytesIO(video_payload))

    rows = [
        dict(
            sample_id="audio_domain/a1",
            key="a1",
            shard="audio.tar",
            start_frame=0,
            h3_preencoded_member="a.safetensors",
            fps=24.0,
            encoder_contract_digest=contract.digest,
            tensor_digest=hashlib.blake2s(audio_payload).hexdigest(),
        ),
        dict(
            sample_id="video_domain/v1",
            key="v1",
            dataset="video_domain",
            shard="video.tar",
            start_frame=1,
            h3_preencoded_member="v.h3.safetensors",
            has_audio=False,
            tensor_sha256="0" * 64
            if corrupt == "sha256"
            else hashlib.sha256(video_payload).hexdigest(),
        ),
    ]
    (tmp_path / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    stream = H3PreencodedStream(
        root=str(tmp_path),
        index=str(tmp_path / "index.jsonl"),
        topology=Topology(2, 0, 2, 0, sp_size=2),
        seed=42,
        shuffle_buffer=1,
        encoder_contract_path=str(tmp_path / "encoder.json"),
        audio_enabled=True,
    )
    try:
        if corrupt is not None:
            with pytest.raises(DataContractError):
                stream.next()
                stream.next()
        else:
            batches = [stream.next(), stream.next()]
            by_id = {b.sample_id: b for b in batches}
            a = by_id["audio_domain/a1"]
            v = by_id["video_domain/v1"]
            assert a.has_audio is True
            assert a.audio_latents.shape == (2, 32, 263)
            assert v.has_audio is False
            assert v.audio_latents is None
            assert v.audio_valid_fraction is None
            assert v.dataset_source == "video_domain"
    finally:
        stream.close()
