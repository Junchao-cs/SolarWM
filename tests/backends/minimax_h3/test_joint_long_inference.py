from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from solar.backends import load_backend
from solar.backends.minimax_h3 import source_length_cache as cache
from solar.backends.minimax_h3.audio import (
    AUDIO_LATENTS,
    AUDIO_SAMPLES,
    audio_window_for_frames,
    decode_audio,
    inference_audio_enabled,
)
from solar.backends.minimax_h3.config import validate_h3_config
from solar.backends.minimax_h3.joint_layout import CONDITION, NOISY, audio_edge, build_joint_layout
from solar.cli import _run_backend, build_parser, main
from solar.config import load_config
from solar.errors import BackendContractError, ConfigurationError, SolarWMError
from solar.inference.audio import encode_wav, mux_audio_file

ROOT = Path(__file__).resolve().parents[3]
AUDIO_CFG_DIR = ROOT / "configs/solar_wm_audio/minimax_h3"
AUDIO_LONG_CFG = AUDIO_CFG_DIR / "infer-stage2-source-length-audio-sp4.yaml"
VIDEO_LONG_CFG = ROOT / "configs/solar_wm/minimax_h3/infer-stage2-source-length-sp8.yaml"
VIDEO_FIXED_CFG = ROOT / "configs/solar_wm/minimax_h3/infer-stage2-158f-sp4.yaml"
WAN_INFER_CFG = ROOT / "configs/solar_wm/wan22_ti2v_5b/infer_stage2_sgf_81f.yaml"


def test_all_audio_configs_resolve_and_have_clean_placeholder_paths(tmp_path: Path) -> None:
    configs = sorted(AUDIO_CFG_DIR.glob("*.yaml"))
    assert len(configs) >= 7
    for path in configs:
        text = path.read_text(encoding="utf-8")
        for forbidden in ("/scratch", "/private", "gs://", "s3://"):
            assert forbidden not in text, path
        output = tmp_path / path.with_suffix(".json").name
        assert main(["config", "resolve", "--config", str(path), "--output", str(output)]) == 0
        payload = json.loads(output.read_text(encoding="utf-8"))
        assert Path(payload["source"]) == path
        assert payload["config"]["name"] == yaml.safe_load(text)["name"]


def test_long_joint_sgf_layout_matches_10chunk_oracle_and_scales_to_60s(monkeypatch):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3 import stage2_audio_attention as attn_mod
    from solar.backends.minimax_h3.sgf_attention import H3RawKVCache

    tags = np.array([1, 1, 0, 1, 1], dtype=np.int64)
    full10 = build_joint_layout(tags, chunks=10, current_only=False, height=2, width=2)
    ref_positions = tuple(
        torch.as_tensor(full10.positions[(full10.roles == NOISY) & (full10.chunks == k)])
        for k in range(10)
    )
    lc10 = attn_mod.JointSGFLayoutCache(tags, total_chunks=10, height=2, width=2, device="cpu")
    for k in range(10):
        got = lc10.layout_for_chunk(k)
        keep = (full10.roles == CONDITION) | ((full10.roles == NOISY) & (full10.chunks == k))
        inv = np.cumsum(keep) - 1
        assert got.segments == (
            (CONDITION, -1, 0, int((full10.roles == CONDITION).sum())),
            (NOISY, k, int((full10.roles == CONDITION).sum()), int(keep.sum())),
        )
        for j in range(10):
            assert torch.equal(got.chunk_positions[j], ref_positions[j])
        for name in ("positions", "tags", "roles", "chunks"):
            assert torch.equal(
                getattr(got.packed, name), torch.as_tensor(getattr(full10, name)[keep])
            )
        for name in ("video_indices", "audio_indices", "text_indices", "camera_indices"):
            rows = getattr(full10, name)
            expected = torch.as_tensor(inv[rows[keep[rows]]])
            assert torch.equal(getattr(got.packed, name), expected)
        assert got.packed.noisy_audio_steps == audio_edge(k + 1) - audio_edge(k)

    lc57 = attn_mod.JointSGFLayoutCache(tags, total_chunks=57, height=2, width=2, device="cpu")
    spec56 = lc57.layout_for_chunk(56)
    assert spec56.packed.noisy_audio_steps == audio_edge(57) - audio_edge(56)
    assert spec56.packed.camera_frames.tolist() == [0, *range(56 * 5 + 1, 56 * 5 + 6)]

    ctrl56 = attn_mod.JointSGFAttention(spec56, None, None).prepare_rotaries(lambda p: (p, p))
    first = 51
    pos56 = ctrl56.window_rotaries[56][0]
    lengths = [5 + 2 * (audio_edge(i + 1) - audio_edge(i)) for i in range(first, 57)]
    for i, seg in zip(range(first, 57), pos56.split(lengths), strict=True):
        torch.testing.assert_close(
            seg[0, 0], torch.tensor(5 + (i - first) * 85 / 3, dtype=torch.float64)
        )
        steps = audio_edge(i + 1) - audio_edge(i)
        expected_a = (
            5 + torch.arange(audio_edge(i), audio_edge(i + 1), dtype=torch.float64) - first * 85 / 3
        )
        torch.testing.assert_close(seg[5 : 5 + steps, 0], expected_a)

    monkeypatch.setattr(attn_mod, "_PLAN_ENABLED", True)
    monkeypatch.setattr(attn_mod, "_KV_WINDOW", True)
    kv_cache = H3RawKVCache()
    lc12 = attn_mod.JointSGFLayoutCache(tags, total_chunks=12, height=2, width=2, device="cpu")
    views = torch.eye(4).repeat(1, 61, 1, 1)
    intrinsics = torch.eye(3).repeat(1, 61, 1, 1)

    def attend_fn(q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)

    with torch.no_grad():
        for chunk in range(12):
            spec = lc12.layout_for_chunk(chunk)
            seq = len(spec.packed.tags)
            q = torch.randn(1, seq, 1, 128)
            k = torch.randn(1, seq, 1, 128)
            v = torch.randn(1, seq, 1, 128)
            for commit in (False, True):
                ctrl = attn_mod.JointSGFAttention(
                    spec, views, intrinsics, cache=kv_cache, commit_cache=commit
                ).prepare_rotaries(lambda p: (torch.ones(len(p), 64), torch.zeros(len(p), 64)))
                out = ctrl.attend(
                    q,
                    k,
                    v,
                    layer=0,
                    apply_rotary=lambda x, c, s: x,
                    attend=attend_fn,
                )
                assert out.shape == q.shape and bool(torch.isfinite(out).all())
        assert [entry[0] for entry in kv_cache.layers[0]] == [7, 8, 9, 10, 11]


def test_long_joint_sgf_rollout_offloads_to_cpu_and_guards_training():
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.stage1_audio import JointInputs
    from solar.backends.minimax_h3.stage2_audio import H3JointSGFCore

    seen: list[tuple[int, bool]] = []

    class StubModel(torch.nn.Module):
        def forward(self, **kw):
            ctrl = kw["sgf_attention"]
            assert ctrl.camera_translation_transform == "linear_d32"
            assert ctrl.local_window_camera is False
            assert ctrl.sink_video_latents == ctrl.cache.sink_rows == 3
            seen.append((ctrl.layout.segments[-1][1], ctrl.commit_cache))
            return (
                0.01 * kw["hidden_states"],
                0.02 * kw["audio_hidden_states"],
            )

    cfg = load_config(AUDIO_LONG_CFG).mutable_copy()
    core = H3JointSGFCore(
        StubModel(),
        None,
        "cpu",
        cfg["train"],
        latent_height=2,
        latent_width=2,
        camera_translation_transform=cfg["model"]["camera_translation_transform"],
    )
    inputs = JointInputs(
        prompt=torch.zeros(1, 3, 5120, dtype=torch.bfloat16),
        tags=torch.tensor([1, 0, 1]),
        anchor=torch.zeros(1, 1, 96),
        views=torch.eye(4).repeat(1, 61, 1, 1),
        intrinsics=torch.eye(3).repeat(1, 61, 1, 1),
    )
    rollout = core.rollout(
        inputs,
        generator=torch.Generator().manual_seed(7),
        exit_index=3,
        total_chunks=12,
        inference_full_length=True,
        output_device="cpu",
    )
    assert rollout.clean[0].shape == (1, 24, 60, 2, 2)
    assert rollout.clean[1].shape == (1, 2, audio_edge(12), 32)
    assert [c for c, commit in seen if commit] == list(range(12))
    assert len(seen) == 12 * 5

    with pytest.raises(ValueError, match="exactly 10"):
        core.rollout(inputs, exit_index=3, total_chunks=12, inference_full_length=False)
    with pytest.raises(ValueError, match="inference-only"):
        core.rollout(inputs, exit_index=3, output_device="cpu")
    with pytest.raises(ValueError, match="exit_index=3"):
        core.rollout(inputs, exit_index=2, total_chunks=12, inference_full_length=True)


def test_audio_window_decode_and_file_mux_for_60s_clip(tmp_path):
    torch = pytest.importorskip("torch")
    assert audio_window_for_frames(158) == (AUDIO_LATENTS, AUDIO_SAMPLES)
    steps_60s, samples_60s = audio_window_for_frames(957)
    assert (steps_60s, samples_60s) == (1595, 1276000)
    assert samples_60s / 32000 == pytest.approx(957 / 24)

    class AudioVAE:
        config = SimpleNamespace(latents_mean=[0.0] * 32, latents_std=[1.0] * 32)

        def to(self, **kw):
            return self

        def set_attention_backend(self, name):
            pass

        def decode(self, latent, return_dict=False):
            return (torch.full((2, 1, latent.shape[-1] * 800 + 800), 0.2),)

    rows = torch.zeros(1, 2 * steps_60s, 32)
    waveform = decode_audio(
        audio_vae=AudioVAE(), rows=rows, device=torch.device("cpu"), pixel_frames=957
    )
    assert tuple(waveform.shape) == (2, samples_60s)
    assert waveform.mean().item() == pytest.approx(0.2)

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg unavailable")
    video = tmp_path / "silent.mp4"
    wav = tmp_path / "stereo.wav"
    short_wave = np.full((2, 32000), 0.1, dtype=np.float32)
    wav.write_bytes(encode_wav(waveform=short_wave, sample_rate=32000))
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=64x64:rate=24",
            "-frames:v",
            "24",
            "-c:v",
            "mpeg4",
            "-threads",
            "1",
            str(video),
        ],
        check=True,
    )
    mux_audio_file(video_path=video, wav_path=wav)
    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video)], text=True
        )
    )
    streams = {s["codec_type"]: s for s in probe["streams"]}
    assert int(streams["video"]["nb_frames"]) == 24
    assert int(streams["audio"]["channels"]) == 2 and int(streams["audio"]["sample_rate"]) == 32000


def test_audio_switch_config_and_cli_validation(tmp_path, monkeypatch):
    cfg = load_config(AUDIO_LONG_CFG).mutable_copy()
    assert inference_audio_enabled(cfg) is True
    assert validate_h3_config(cfg).sequence_parallel_size == 4
    assert cfg["inference"]["expected_step"] is None
    for invalid in (0, -1, True, "10"):
        with pytest.raises(ConfigurationError, match=r"inference\.expected_step"):
            validate_h3_config({**cfg, "inference": {**cfg["inference"], "expected_step": invalid}})

    cfg_no_audio = copy.deepcopy(cfg)
    cfg_no_audio["inference"]["audio"] = False
    assert inference_audio_enabled(cfg_no_audio) is False
    validate_h3_config(cfg_no_audio)

    cfg_av_false = copy.deepcopy(cfg)
    cfg_av_false["data"]["av"]["enabled"] = False
    cfg_av_false["inference"].pop("audio")
    assert inference_audio_enabled(cfg_av_false) is False
    validate_h3_config(cfg_av_false)

    video_long = load_config(VIDEO_LONG_CFG).mutable_copy()
    assert inference_audio_enabled(video_long) is False
    video_long["inference"]["audio"] = True
    video_long["inference"]["fps_policy"] = "h3"
    assert inference_audio_enabled(video_long) is True
    validate_h3_config(video_long)

    video_fixed = load_config(VIDEO_FIXED_CFG).mutable_copy()
    video_fixed["inference"] = {"audio": True}
    with pytest.raises(ConfigurationError, match="Fixed-length joint audio"):
        validate_h3_config(video_fixed)

    bad_type = copy.deepcopy(cfg)
    bad_type["inference"]["audio"] = "yes"
    with pytest.raises(ConfigurationError, match=r"inference\.audio"):
        validate_h3_config(bad_type)

    mem_conflict = copy.deepcopy(cfg)
    mem_conflict["train"]["student_sink_video_latents"] = 0
    mem_conflict["inference"]["memory"] = {"enabled": True, "path": "checkpoints/memory"}
    with pytest.raises(ConfigurationError, match="Joint Memory requires"):
        load_backend("minimax_h3").validate_config(mem_conflict)

    parsed_on = build_parser().parse_args(["infer", "--config", str(AUDIO_LONG_CFG), "--audio"])
    parsed_off = build_parser().parse_args(["infer", "--config", str(AUDIO_LONG_CFG), "--no-audio"])
    assert parsed_on.audio_enabled is True and parsed_off.audio_enabled is False

    with pytest.raises(SolarWMError, match="--audio/--no-audio"):
        _run_backend(
            Namespace(
                command="infer",
                config=WAN_INFER_CFG,
                set=[],
                memory_enabled=None,
                memory_lora=None,
                audio_enabled=True,
            )
        )


def test_weights_require_audio_rejects_video_only_stage2_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.weights import load_initial_weights

    key = "base_model.model.proj.lora_A.weight"
    param = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16))
    lora = SimpleNamespace(parameter_by_key={key: param})
    (tmp_path / "COMPLETE.json").write_text("{}")
    torch.save(
        {"schema": "solarwm.minimax-h3-ema.v1", "shadow": {key: torch.ones(2, 2)}},
        tmp_path / "ema.pt",
    )
    base_manifest = {
        "step": 2000,
        "contract": {
            "family": "minimax_h3",
            "stage": "stage2",
            "camera_translation_transform": "logd4",
            "parameterization": "peft-lora-r384-alpha384",
            "extras": {
                "encoder_profile": {"pixel_frames": 158, "height": 768, "width": 1344},
                "chunk_latents": 5,
                "window_chunks": 6,
                "target_latents": 47,
                "rollout_latents": 50,
                "student_rope_mode": "sliding_local",
            },
        },
    }
    (tmp_path / "checkpoint-manifest.json").write_text(json.dumps(base_manifest))
    assert (
        load_initial_weights(
            {"path": str(tmp_path), "stage": "stage2", "weight_source": "ema"}, lora
        )
        == "stage2:ema:step=2000"
    )
    with pytest.raises(BackendContractError, match="audio Stage2 checkpoint"):
        load_initial_weights(
            {
                "path": str(tmp_path),
                "stage": "stage2",
                "weight_source": "ema",
                "require_audio": True,
            },
            lora,
        )
    base_manifest["contract"]["extras"]["audio"] = {"sampler": "joint-sgf-raw-kv-sliding-local.v1"}
    (tmp_path / "checkpoint-manifest.json").write_text(json.dumps(base_manifest))
    assert (
        load_initial_weights(
            {
                "path": str(tmp_path),
                "stage": "stage2",
                "weight_source": "ema",
                "require_audio": True,
            },
            lora,
        )
        == "stage2:ema:step=2000"
    )


@pytest.mark.parametrize("stage", ["stage2", "stage2-long"])
def test_joint_inference_matches_stage2_training_checkpoint(tmp_path, stage):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.runtime import _checkpoint_contract
    from solar.backends.minimax_h3.weights import load_initial_weights

    cfg = load_config(AUDIO_LONG_CFG).mutable_copy()
    train_path = AUDIO_CFG_DIR / f"{stage}-158f-audio-lora384-sp4.yaml"
    contract = _checkpoint_contract(
        config=load_config(train_path).mutable_copy(),
        encoder_profile={"pixel_frames": 158, "height": 768, "width": 1344},
        silence_profile={},
        base_model={},
    )
    (tmp_path / "COMPLETE.json").write_text("{}")
    (tmp_path / "checkpoint-manifest.json").write_text(
        json.dumps({"step": 10, "contract": contract.as_dict()})
    )
    key = "proj.lora_A.weight"
    param = torch.nn.Parameter(torch.zeros(2, 2))
    lora = SimpleNamespace(parameter_by_key={key: param})
    torch.save({"state": {key: torch.ones_like(param)}}, tmp_path / "adapter.pt")
    spec = dict(
        path=str(tmp_path),
        stage="stage2",
        weight_source="live",
        require_audio=True,
        student_sink_video_latents=cfg["train"]["student_sink_video_latents"],
        local_window_camera=cfg["train"]["local_window_camera"],
    )
    transform = cfg["model"]["camera_translation_transform"]
    assert cfg["model"]["max_prior_clean_chunks"] + 1 == contract.extras["window_chunks"] == 6
    assert cfg["validation"]["num_inference_steps"] == cfg["train"]["num_denoising_steps"] == 4
    for key, value, error in (
        ("student_sink_video_latents", 0, "sink"),
        ("local_window_camera", True, "local_window_camera"),
    ):
        with pytest.raises(BackendContractError, match=error):
            load_initial_weights(
                {**spec, key: value}, lora, expected_camera_translation_transform=transform
            )
    with pytest.raises(BackendContractError, match="camera"):
        load_initial_weights(spec, lora, expected_camera_translation_transform="logd4")
    assert not param.any()
    assert (
        load_initial_weights(spec, lora, expected_camera_translation_transform=transform)
        == "stage2:live:step=10"
    )
    assert (param == 1).all()


def test_source_length_generate_switches_cleanly_between_audio_and_video(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg unavailable")
    import torch.distributed as dist
    from safetensors.torch import load_file, save_file

    from solar.backends.minimax_h3 import (
        artifacts,
        fsdp,
        full_inference,
        lora,
        optional,
        runtime,
        sgf_rollout,
        stage2_audio,
        weights,
    )
    from solar.backends.minimax_h3 import (
        audio as audio_mod,
    )

    work_dir = tmp_path / "work"
    case_dir = work_dir / "cases/case60"
    case_dir.mkdir(parents=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=64x64:rate=16",
            "-frames:v",
            "957",
            "-c:v",
            "mpeg4",
            "-threads",
            "1",
            str(case_dir / "source.mp4"),
        ],
        check=True,
    )
    row = {
        "key": "case60",
        "dataset": "bench",
        "input_kind": "wds",
        "num_frames": 957,
        "fps": 16.0,
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps([row]))

    cfg = load_config(AUDIO_LONG_CFG).mutable_copy()
    cfg["distributed"].update(world_size=1, sequence_parallel_size=1)
    cfg["inference"].update(
        plan=str(plan_path),
        work_dir=str(work_dir),
        dataset_root=str(tmp_path / "dataset"),
        save_latents=True,
        stream_decode=True,
    )

    bad_fps_args = SimpleNamespace(
        config=cfg, plan=str(plan_path), fps_policy="source", audio_enabled=True
    )
    with pytest.raises(ValueError, match="fps_policy=h3"):
        full_inference.selected_rows(bad_fps_args)

    save_file(
        {
            "prompt_embeds": torch.zeros(1, 4, 5120, dtype=torch.bfloat16),
            "text_token_tags": torch.tensor([1, 0, 1, 1], dtype=torch.long),
            "anchor_latents": torch.zeros(1, 24, 1, 48, 84),
            "viewmats": torch.eye(4).repeat(285, 1, 1),
            "K": torch.eye(3).repeat(285, 1, 1),
        },
        str(case_dir / "condition.safetensors"),
    )
    prep_args = SimpleNamespace(dataset_root=str(tmp_path / "dataset"), config=cfg)
    cache.atomic_json(
        case_dir / "READY.json",
        {
            "row": row,
            "preparation_identity": cache.preparation_identity(row, prep_args),
            "condition_sha256": cache.file_sha256(case_dir / "condition.safetensors"),
            "source_sha256": cache.file_sha256(case_dir / "source.mp4"),
            "preparation_seconds": 0.5,
        },
    )
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "COMPLETE.json").write_text("{}")
    silence_file = tmp_path / "silence.safetensors"
    silence_file.write_bytes(b"silence")

    decord_stub = ModuleType("decord")
    decord_stub.cpu = lambda: "cpu"

    class FakeReader:
        def __init__(self, path, ctx=None, num_threads=2):
            assert Path(path).is_file()

        def __len__(self):
            return 957

        def get_avg_fps(self):
            return 24.0

        def __getitem__(self, idx):
            return None

    decord_stub.VideoReader = FakeReader
    monkeypatch.setitem(sys.modules, "decord", decord_stub)

    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(fsdp, "initialize_distributed", lambda **kw: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a, **k: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(dist, "barrier", lambda: None)
    monkeypatch.setattr(dist, "broadcast", lambda *a, **k: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)

    orig_device = torch.device
    monkeypatch.setattr(
        torch,
        "device",
        lambda kind, *rest: orig_device("cpu") if kind == "cuda" else orig_device(kind, *rest),
    )

    model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(
        optional, "load_transformer", lambda *_a, **_k: SimpleNamespace(transformer=model)
    )
    monkeypatch.setattr(runtime, "_base_model_load_receipt", lambda *_a: {})
    monkeypatch.setattr(lora, "inject_h3_lora", lambda *_a, **_k: (model, None))
    load_weights = Mock(return_value="stage2:ema:step=2000")
    monkeypatch.setattr(weights, "load_initial_weights", load_weights)
    monkeypatch.setattr(
        audio_mod,
        "audio_vae_identity",
        lambda _m: {
            "schema": "solar.h3-audio-vae.v1",
            "files": {"config.json": "a" * 64, "m.safetensors": "b" * 64},
        },
    )

    class FakeAudioVAE:
        config = SimpleNamespace(latents_mean=[0.0] * 32, latents_std=[1.0] * 32)

        def to(self, **kw):
            return self

        def set_attention_backend(self, name):
            pass

        def decode(self, latent, return_dict=False):
            return (torch.full((2, 1, latent.shape[-1] * 800), 0.15),)

    class FakeVideoVAE:
        def set_attention_backend(self, name):
            pass

    cond_calls: list[bool] = []
    monkeypatch.setattr(
        optional,
        "load_conditioners",
        lambda _m, **kw: (
            cond_calls.append(bool(kw.get("audio_vae"))),
            SimpleNamespace(
                video_vae=FakeVideoVAE(),
                audio_vae=FakeAudioVAE() if kw.get("audio_vae") else None,
            ),
        )[1],
    )

    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    if "libx264" not in encoders:
        real_run = subprocess.run

        def compat_run(cmd, *a, **kw):
            if isinstance(cmd, list) and "libx264" in cmd:
                patched = []
                skip = False
                for token in cmd:
                    if skip:
                        skip = False
                        continue
                    if token in {"-crf", "-preset"}:
                        skip = True
                        continue
                    patched.append("mpeg4" if token == "libx264" else token)
                cmd = patched
            return real_run(cmd, *a, **kw)

        monkeypatch.setattr(subprocess, "run", compat_run)

    def fake_decode_write(_vae, _lat, _geom, output, _fps, _dev, **kw):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=size=1344x768:rate=24",
                "-frames:v",
                "957",
                "-c:v",
                "mpeg4",
                "-threads",
                "1",
                str(output),
            ],
            check=True,
        )
        output.with_suffix(".storyboard.jpg").write_bytes(b"jpg")
        return {"sampled_frames": [0, 956], "mean_pixel_value": [0.0, 0.0]}

    monkeypatch.setattr(full_inference, "decode_write", fake_decode_write)
    monkeypatch.setattr(
        stage2_audio.H3JointSGFCore,
        "rollout",
        lambda self, inputs, **kw: stage2_audio.JointSGFRollout(
            clean=(
                torch.zeros(1, 24, 5 * kw["total_chunks"], 48, 84),
                torch.zeros(1, 2, audio_edge(kw["total_chunks"]), 32),
            ),
            noisy=(torch.zeros(1), torch.zeros(1)),
            times=(torch.tensor(0.2), torch.tensor(0.5)),
            exit_index=3,
        ),
    )
    silence_loader = Mock(return_value=(torch.zeros(2, 32, 263), {}))
    monkeypatch.setattr(artifacts, "load_silence_latents", silence_loader)
    video_rollout_mock = Mock(
        return_value=SimpleNamespace(cache_target=torch.zeros(1, 24, 285, 48, 84))
    )
    monkeypatch.setattr(sgf_rollout, "h3_sgf_rollout", video_rollout_mock)

    out_av = tmp_path / "out_av"
    args_av = SimpleNamespace(
        config=cfg,
        plan=str(plan_path),
        work_dir=str(work_dir),
        dataset_root=str(tmp_path / "dataset"),
        checkpoint=str(ckpt_dir),
        weight_source="ema",
        expected_step=cfg["inference"]["expected_step"],
        silence=str(silence_file),
        output_dir=str(out_av),
        fps_policy="h3",
        noise_seed=42,
        audio_enabled=True,
    )
    with pytest.raises(ValueError, match="Expected checkpoint step"):
        full_inference.generate(SimpleNamespace(**{**vars(args_av), "expected_step": 10}))
    cfg["inference"]["phase"] = "generate"
    cfg["checkpoint"]["resume_from"] = str(ckpt_dir)
    cfg["runtime"]["output_dir"] = str(out_av)
    assert full_inference.run_source_length_inference(cfg) == 0
    assert json.loads((out_av / "WORKER_COMPLETE.json").read_text())["step"] == 2000
    silence_loader.assert_not_called()
    video_rollout_mock.assert_not_called()
    spec = load_weights.call_args.args[0]
    assert spec["require_audio"] is True
    assert spec["student_sink_video_latents"] == 3
    assert spec["local_window_camera"] is False
    assert load_weights.call_args.kwargs["expected_camera_translation_transform"] == "linear_d32"
    assert cond_calls[-1] is True

    manifest_av = json.loads((out_av / "bench/case60.json").read_text())
    assert manifest_av["step"] == 2000
    assert manifest_av["camera_translation_transform"] == "linear_d32"
    assert manifest_av["student_sink_video_latents"] == 3
    assert manifest_av["local_window_camera"] is False
    assert manifest_av["audio_condition_policy"] == "joint_generated"
    assert manifest_av["audio"]["enabled"] is True
    assert manifest_av["audio"]["latent_steps"] == 1595
    assert manifest_av["audio"]["samples"] == 1276000
    assert (out_av / "bench/case60.wav").is_file()
    saved_av = load_file(str(out_av / "bench/case60.latents.safetensors"))
    assert tuple(saved_av["generated_latents"].shape) == (1, 24, 282, 48, 84)
    assert tuple(saved_av["audio_rows"].shape) == (1, 3190, 32)
    cache.verify_completed_result(
        out_av / "bench/case60.json",
        expected_identity=manifest_av["result_identity"],
        save_latents=True,
    )

    # The joint route must actually pass the per-case bank into the conditioned
    # sampler and persist the trace alongside the existing AV artifacts.
    from solar.backends.minimax_h3 import memory_audio_weights
    from solar.backends.minimax_h3.stage2_conditions import H3ConditionedSGFCore, OnlineMemoryInputs

    out_mem = tmp_path / "out_mem"
    cfg_mem = copy.deepcopy(cfg)
    cfg_mem["runtime"]["output_dir"] = str(out_mem)
    cfg_mem["inference"]["memory"] = {"enabled": True, "path": "mem", "save_bank": False}
    identity = {"enabled": True, "step": 9, "save_bank": False, "sink_video_latents": 3}

    def check_joint_memory(self, inputs, **kw):
        assert isinstance(inputs, OnlineMemoryInputs)
        assert inputs.memory.sink_latents == 3
        assert inputs.memory.c2w.shape == (285, 4, 4)
        return stage2_audio.H3JointSGFCore.rollout(self, inputs, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(dist, "all_gather_object", lambda buf, obj: buf.__setitem__(0, obj))
        patch.setattr(H3ConditionedSGFCore, "rollout", check_joint_memory)
        patch.setattr(
            memory_audio_weights, "load_audio_memory", lambda *_: ("stage2:ema:step=17", identity)
        )
        assert full_inference.run_source_length_inference(cfg_mem) == 0
    manifest_mem = json.loads((out_mem / "bench/case60.json").read_text())
    assert manifest_mem["memory"] == identity and manifest_mem["step"] == 17
    assert manifest_mem["audio"]["enabled"] and (out_mem / "bench/case60.memory.json").is_file()
    assert manifest_mem["result_identity"] != manifest_av["result_identity"]
    cache.verify_completed_result(
        out_mem / "bench/case60.json",
        expected_identity=manifest_mem["result_identity"],
        save_latents=True,
    )

    out_v = tmp_path / "out_v"
    cfg_v = copy.deepcopy(cfg)
    cfg_v["inference"]["audio"] = False
    args_v = SimpleNamespace(
        **{**vars(args_av), "config": cfg_v, "output_dir": str(out_v), "audio_enabled": False}
    )
    assert full_inference.generate(args_v) == 2000
    silence_loader.assert_called_once()
    video_rollout_mock.assert_called_once()
    assert "require_audio" not in load_weights.call_args.args[0]
    assert cond_calls[-1] is False
    manifest_v = json.loads((out_v / "bench/case60.json").read_text())
    assert manifest_v["student_sink_video_latents"] == 0
    assert manifest_v["audio_condition_policy"] == "fixed_noised_encoded_158f_silence_per_rollout"
    assert "audio" not in manifest_v
    assert not (out_v / "bench/case60.wav").exists()
    assert manifest_v["result_identity"] != manifest_av["result_identity"]

    (out_av / "bench/case60.wav").unlink()
    with pytest.raises(ValueError, match=r"case60\.wav"):
        cache.verify_completed_result(
            out_av / "bench/case60.json",
            expected_identity=manifest_av["result_identity"],
            save_latents=True,
        )
