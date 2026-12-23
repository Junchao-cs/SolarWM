"""MiniMax-H3 generation packaging and shared-engine inference adapter."""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from solar.inference import GeneratedSample, InferenceCase, encode_compare_mp4

from .artifacts import H3ArtifactBatch
from .stage0p5 import H3Stage0p5Core


def camera_fingerprint(batch: H3ArtifactBatch) -> str:
    digest = hashlib.blake2s()
    digest.update(batch.camera_viewmats.detach().cpu().numpy().tobytes())
    digest.update(batch.camera_K.detach().cpu().numpy().tobytes())
    if batch.rollout_camera_viewmats is not None:
        digest.update(batch.rollout_camera_viewmats.detach().cpu().numpy().tobytes())
        digest.update(batch.rollout_camera_K.detach().cpu().numpy().tobytes())
    memory = getattr(batch, "memory", None)
    if memory is not None:
        digest.update(memory.views.detach().cpu().numpy().tobytes())
        digest.update(memory.intrinsics.detach().cpu().numpy().tobytes())
        digest.update(memory.identity.encode())
    return digest.hexdigest()


def decoded_pixel_frames(latent_frames: int) -> int:
    """The VisualVAE writes ``17n+5`` pixel frames for the ``5n+2`` latent frames it was given."""
    if latent_frames < 2 or (latent_frames - 2) % 5:
        raise RuntimeError(f"H3 latents hold {latent_frames} frames, which is not 5n+2")
    return 17 * ((latent_frames - 2) // 5) + 5


def decode_h3_latents(video_vae: Any, latents: Any, *, device: Any) -> Any:
    """Run official latent de-normalization and the 5n+2 -> 17n+5 VisualVAE decode."""

    import torch

    if int(latents.shape[-3]) > 47 and hasattr(video_vae, "_decode_clip"):
        from .stream_decode import decoded_chunks

        if hasattr(video_vae, "set_attention_backend"):
            video_vae.set_attention_backend("native")
        pixel_mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(1, -1, 1, 1, 1)
        parts = [
            (chunk.float() * pixel_std + pixel_mean).clamp(0, 1)
            for chunk in decoded_chunks(video_vae, latents, device=device)
        ]
        decoded = torch.cat(parts, dim=2)
    else:
        dev_type = device.type if hasattr(device, "type") else str(device).split(":")[0]
        mean = torch.tensor(video_vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
        std = torch.tensor(video_vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
        decoder_input = latents.to(device=device, dtype=torch.float32) * std + mean
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=dev_type,
                dtype=torch.float16,
                enabled=dev_type == "cuda",
            ),
        ):
            decoded = video_vae.decode(decoder_input, return_dict=False)[0]
        pixel_mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, -1, 1, 1, 1)
        decoded = (decoded.float() * pixel_std + pixel_mean).clamp(0, 1)
    expected = (
        1,
        3,
        decoded_pixel_frames(int(latents.shape[-3])),
        int(latents.shape[-2]) * 16,
        int(latents.shape[-1]) * 16,
    )
    if tuple(decoded.shape) != expected:
        raise RuntimeError(
            f"H3 VisualVAE decoded {tuple(decoded.shape)}, expected {list(expected)}"
        )
    return decoded


def _mp4_bytes(decoded: Any, *, fps: int = 24) -> bytes:
    import imageio.v2 as imageio
    import numpy as np
    import torch

    frames = (
        decoded[0].permute(1, 2, 3, 0).mul(255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    )
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temporary:
        path = Path(temporary.name)
    try:
        imageio.mimwrite(
            str(path),
            [np.asarray(frame) for frame in frames],
            fps=int(fps),
            quality=8,
            macro_block_size=1,
            ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
        return path.read_bytes()
    finally:
        path.unlink(missing_ok=True)


class H3InferenceAdapter:
    family = "minimax_h3"

    def __init__(
        self,
        *,
        core: H3Stage0p5Core,
        video_vae: Any,
        batches: Mapping[str, H3ArtifactBatch],
        device: Any,
        num_inference_steps: int,
    ) -> None:
        self.core = core
        self.video_vae = video_vae
        self.batches = dict(batches)
        self.device = device
        self.num_inference_steps = int(num_inference_steps)

    def generate(self, case: InferenceCase, *, weights_id: str) -> GeneratedSample:
        try:
            batch = self.batches[case.sample_id]
        except KeyError as exc:
            raise ValueError(f"no H3 artifact batch for case {case.sample_id!r}") from exc
        if camera_fingerprint(batch) != case.camera_fingerprint:
            raise ValueError("H3 inference case camera identity differs")
        latents = self.core.generate(
            batch,
            noise_seed=case.noise_seed,
            num_inference_steps=self.num_inference_steps,
        )
        return package_generated(
            latents,
            video_vae=self.video_vae,
            device=self.device,
            weights_id=weights_id,
            num_inference_steps=self.num_inference_steps,
            reference_latents=batch.target_latents,
        )


def package_generated(
    latents: Any,
    *,
    video_vae: Any,
    device: Any,
    weights_id: str,
    num_inference_steps: int,
    reference_latents: Any | None = None,
    sample_solver: str = "shifted-euler-data-ward",
    preencode_version: str = "h3.158f.v1",
    audio_vae: Any = None,
) -> GeneratedSample:
    """Decode/package already-generated latents on the single artifact writer."""

    import torch
    from safetensors.torch import save

    from solar.backends.minimax_h3.audio import H3JointLatents
    from solar.errors import BackendContractError

    audio_rows = None
    if isinstance(latents, H3JointLatents):
        audio_rows, latents = latents.audio_rows, latents.video
        if audio_vae is None:
            raise BackendContractError("joint audio output requires AudioVAE")
    decoded = decode_h3_latents(video_vae, latents, device=device)
    ground_truth = None
    if reference_latents is not None:
        reference = reference_latents
        if reference.ndim == 4:
            reference = reference.unsqueeze(0)
        if int(reference.shape[-3]) == int(latents.shape[-3]):
            ground_truth = decode_h3_latents(video_vae, reference, device=device)
    metrics = _finite_generation_metrics(
        latents=latents,
        decoded=decoded,
        reference_decoded=ground_truth,
    )
    artifacts = {
        "generated.safetensors": save(
            {"latents": latents.detach().to("cpu", dtype=torch.bfloat16)}
        ),
        "generated.mp4": _mp4_bytes(decoded),
    }
    if ground_truth is not None:
        artifacts["compare.mp4"] = encode_compare_mp4(
            ground_truth,
            decoded,
            fps=24,
            layout="bcthw",
            value_range="zero_one",
        )
    audio_provenance = {}
    if audio_rows is not None:
        from solar.backends.minimax_h3.audio import AUDIO_RATE, decode_audio
        from solar.inference.audio import encode_wav, mux_audio

        waveform = decode_audio(
            audio_vae=audio_vae,
            rows=audio_rows,
            device=device,
            pixel_frames=decoded_pixel_frames(int(latents.shape[-3])),
        )
        wav = encode_wav(waveform=waveform, sample_rate=AUDIO_RATE)
        artifacts["generated.wav"] = wav
        artifacts["generated-audio.safetensors"] = save(
            {"audio_rows": audio_rows.detach().float().cpu()}
        )
        for name in ("generated.mp4", "compare.mp4"):
            if name in artifacts:
                artifacts[name] = mux_audio(video=artifacts[name], wav=wav)
        metrics.update(
            audio_rms=float(waveform.square().mean().sqrt()),
            audio_peak=float(waveform.abs().max()),
            audio_seconds=waveform.shape[-1] / AUDIO_RATE,
        )
        audio_provenance = {
            "audio_mode": "joint",
            "audio_sample_rate": AUDIO_RATE,
            "audio_samples": waveform.shape[-1],
        }
    return GeneratedSample(
        artifacts=artifacts,
        shape=tuple(int(value) for value in decoded.shape),
        dtype="float32",
        metrics=metrics,
        provenance={
            **audio_provenance,
            "weights_id": weights_id,
            "preencode_version": preencode_version,
            "sampler": sample_solver,
            "solver": sample_solver,
            "num_inference_steps": int(num_inference_steps),
            "num_sigma_points": int(num_inference_steps),
            "video_shift": 12.0,
            "audio_shift": 3.0,
        },
    )


def _finite_generation_metrics(
    *,
    latents: Any,
    decoded: Any,
    reference_decoded: Any | None,
) -> dict[str, float]:
    """Fail before publication unless generated latent/decoded tensors are finite."""

    import torch

    values = {
        "latent": latents.detach(),
        "decoded": decoded.detach(),
    }
    if reference_decoded is not None:
        values["reference_decoded"] = reference_decoded.detach()
    for name, value in values.items():
        if not bool(torch.isfinite(value).all().item()):
            raise RuntimeError(f"H3 inference {name} contains NaN or Inf")
    metrics = {
        "finite_fraction": 1.0,
        "latent_finite_fraction": 1.0,
        "decoded_finite_fraction": 1.0,
        "latent_min": float(values["latent"].min().item()),
        "latent_max": float(values["latent"].max().item()),
        "latent_mean": float(values["latent"].mean(dtype=torch.float32).item()),
        "decoded_min": float(values["decoded"].min().item()),
        "decoded_max": float(values["decoded"].max().item()),
        "decoded_mean": float(values["decoded"].mean(dtype=torch.float32).item()),
    }
    if reference_decoded is not None:
        metrics["reference_decoded_finite_fraction"] = 1.0
    return metrics


__all__ = [
    "H3InferenceAdapter",
    "camera_fingerprint",
    "decode_h3_latents",
    "package_generated",
]
