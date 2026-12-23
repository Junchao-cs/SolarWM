"""Actual PCM encoding and muxing preserve audio shape and video duration."""

import io
import json
import shutil
import subprocess
import wave

import numpy as np
import pytest

from solar.inference.audio import encode_wav, mux_audio


def test_wav_and_mux_preserve_stereo_and_the_full_video(tmp_path):
    waveform = np.full((2, 210400), 0.25, dtype=np.float32)
    wav = encode_wav(waveform=waveform, sample_rate=32000)
    with wave.open(io.BytesIO(wav), "rb") as handle:
        assert (handle.getnchannels(), handle.getframerate(), handle.getnframes()) == (
            2,
            32000,
            210400,
        )
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg unavailable")
    video = tmp_path / "video.mp4"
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
            "158",
            "-c:v",
            "mpeg4",
            "-threads",
            "1",
            str(video),
        ],
        check=True,
    )
    result = tmp_path / "mux.mp4"
    result.write_bytes(mux_audio(video=video.read_bytes(), wav=wav))
    data = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(result)], text=True
        )
    )
    streams = {x["codec_type"]: x for x in data["streams"]}
    assert int(streams["video"]["nb_frames"]) == 158
    assert int(streams["audio"]["channels"]) == 2 and int(streams["audio"]["sample_rate"]) == 32000


def test_h3_packaging_keeps_generated_audio_in_both_video_outputs(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg unavailable")
    from types import SimpleNamespace

    from solar.backends.minimax_h3 import inference as pipeline
    from solar.backends.minimax_h3.audio import CAMERA_AUDIO_VERSION, H3JointLatents

    video = tmp_path / "video.mp4"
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
            "158",
            "-c:v",
            "mpeg4",
            "-threads",
            "1",
            str(video),
        ],
        check=True,
    )
    base = video.read_bytes()
    monkeypatch.setattr(
        pipeline, "decode_h3_latents", lambda *a, **k: torch.zeros((1, 3, 158, 64, 64))
    )
    monkeypatch.setattr(pipeline, "_mp4_bytes", lambda *a, **k: base)
    monkeypatch.setattr(pipeline, "encode_compare_mp4", lambda *a, **k: base)

    class AudioVAE:
        config = SimpleNamespace(latents_mean=[0.0] * 32, latents_std=[1.0] * 32)

        def to(self, **kwargs):
            return self

        def set_attention_backend(self, name):
            pass

        def decode(self, value, return_dict=False):
            return (torch.full((2, 1, 210400), 0.125),)

    latents = H3JointLatents(torch.zeros((1, 24, 47, 4, 4)), torch.zeros((1, 526, 32)))
    packaged = pipeline.package_generated(
        latents,
        video_vae=object(),
        audio_vae=AudioVAE(),
        device=torch.device("cpu"),
        weights_id="test",
        num_inference_steps=30,
        reference_latents=latents.video,
        preencode_version=CAMERA_AUDIO_VERSION,
    )
    assert {
        "generated.wav",
        "generated-audio.safetensors",
        "generated.mp4",
        "compare.mp4",
    } <= packaged.artifacts.keys()
    assert (
        packaged.provenance["audio_mode"] == "joint"
        and packaged.provenance["audio_samples"] == 210400
    )
    assert packaged.metrics["audio_rms"] == pytest.approx(0.125)
    assert packaged.artifacts["generated.mp4"] != base and packaged.artifacts["compare.mp4"] != base


def test_joint_wav_and_latents_survive_validation_staging_cleanup(tmp_path):
    import shutil

    from solar.inference import GeneratedSample, InferenceCase

    case = InferenceCase(
        slot=0,
        sample_id="sample",
        prompt="scene",
        start_frame=0,
        noise_seed=7,
        camera_fingerprint="ref",
    )
    package = GeneratedSample(
        artifacts={
            "generated.wav": b"wav",
            "generated-audio.safetensors": b"latent",
            "compare.mp4": b"video",
        },
        shape=(1, 3, 158, 64, 64),
        dtype="float32",
        metrics={"finite_fraction": 1.0},
        provenance={"audio_mode": "joint"},
    )
    staging = tmp_path / "staging"
    destination = tmp_path / "validation"
    from dataclasses import replace

    from solar.inference import publish_comparison_partition, run_validation
    from solar.inference.audio import publish_audio_artifacts

    paths = publish_audio_artifacts(
        artifacts=package.artifacts, destination=destination, slot=case.slot, run_root=tmp_path
    )
    case = replace(case, metadata={"audio_artifacts": paths})

    class Cached:
        family = "minimax_h3"

        def generate(self, case, *, weights_id):
            return package

    summary = run_validation(Cached(), [case], weights_id="test", output_dir=staging)
    publish_comparison_partition(
        summary.output_dir,
        destination,
        step=1,
        pass_name="live",
        cases=1,
        dp_world_size=1,
        sp_size=1,
        run_root=tmp_path,
    )
    shutil.rmtree(staging)
    assert (destination / "audio/slot-000000/generated.wav").read_bytes() == b"wav"
    assert (destination / "audio/slot-000000/generated-audio.safetensors").read_bytes() == b"latent"
    manifest = json.loads((destination / "manifests/rank_000.json").read_text())
    assert (
        manifest["solarwm_manifest"]["case"]["metadata"]["audio_artifacts"]["generated.wav"]
        == "validation/audio/slot-000000/generated.wav"
    )
