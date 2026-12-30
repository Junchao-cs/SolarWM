"""Stream generated H3 video and stereo audio to MP4 and check both decoded tracks."""

from __future__ import annotations

import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch

from solar.backends.minimax_h3.stream_decode import decoded_chunks
from solar.backends.solar_video.modeling.geometry import latent_frames_to_pixel_frames

FPS = 24
RATE = 32000


def _frames(vae, video, device, expected):
    mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    count = 0
    for chunk in decoded_chunks(vae, video, device=device):
        for frame in chunk[0].unbind(1):
            if not torch.isfinite(frame).all():
                raise ValueError("VisualVAE decoded non-finite pixels")
            count += 1
            rgb = (frame.float() * std + mean).clamp_(0, 1).mul_(255).round_()
            yield rgb.byte().permute(1, 2, 0).contiguous().numpy()
    if count != expected:
        raise ValueError(f"VisualVAE produced {count} frames, expected {expected}")


def _audio(vae, audio, device, frames):
    if audio is None or audio.shape[:2] != (2, 32):
        raise ValueError("Expected generated H3 stereo latents [2,32,time]")
    if int(getattr(vae.config, "sampling_rate", RATE)) != RATE:
        raise ValueError("Expected 32 kHz H3 audio")
    vae.set_attention_backend("native")
    mean = torch.as_tensor(vae.config.latents_mean, device=device).view(1, -1, 1)
    std = torch.as_tensor(vae.config.latents_std, device=device).view(1, -1, 1)
    x = audio.to(device, torch.float32) * std + mean
    pcm = vae.decode(x, return_dict=False)[0].float().cpu()
    length = round(frames * RATE / FPS)
    if pcm.ndim != 3 or pcm.shape[:2] != (2, 1) or not torch.isfinite(pcm).all():
        raise ValueError("Invalid AudioVAE waveform")
    if abs(pcm.shape[-1] - length) > 800:
        raise ValueError("AudioVAE duration differs from video by more than one latent")
    # The 40 Hz audio grid rounds to the nearest latent, not an exact 24 fps boundary.
    return torch.nn.functional.pad(pcm[:, 0].clamp(-1, 1), (0, length - pcm.shape[-1])).numpy()


def _mux(path, frames, count, pcm):
    import av

    with av.open(str(path), "w") as movie:
        video = movie.add_stream("libx264", rate=FPS)
        video.codec_context.pix_fmt = "yuv420p"
        video.codec_context.options = {"crf": "17", "preset": "fast"}
        sound = movie.add_stream("aac", rate=RATE)
        sound.codec_context.layout = "stereo"
        sound.codec_context.bit_rate = 192000
        offset = 0
        for i, rgb in enumerate(frames):
            if i >= count:
                continue
            if i == 0:
                video.codec_context.height, video.codec_context.width = rgb.shape[:2]
            if rgb.shape != (video.codec_context.height, video.codec_context.width, 3):
                raise ValueError("Video dimensions changed during validation")
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = i
            frame.time_base = Fraction(1, FPS)
            movie.mux(video.encode(frame))
            while offset < min(pcm.shape[1], round((i + 1) * RATE / FPS)):
                block = np.ascontiguousarray(pcm[:, offset : offset + 1024])
                audio = av.AudioFrame.from_ndarray(block, format="fltp", layout="stereo")
                audio.sample_rate = RATE
                audio.pts = offset
                audio.time_base = Fraction(1, RATE)
                movie.mux(sound.encode(audio))
                offset += block.shape[1]
        movie.mux(video.encode())
        movie.mux(sound.encode())
        return video.codec_context.width, video.codec_context.height


def check_movie(path: Path, count: int, size: tuple[int, int]) -> dict[str, Any]:
    """Read back H.264 and AAC, including timestamps. Allow only final AAC padding."""
    import av

    n = samples = 0
    energy = 0.0
    with av.open(str(path)) as movie:
        if len(movie.streams.video) != 1 or len(movie.streams.audio) != 1:
            raise ValueError("Expected one video and one stereo audio track")
        for frame in movie.decode():
            if frame.pts is None:
                raise ValueError("Validation frame is missing a timestamp")
            if isinstance(frame, av.VideoFrame):
                if (frame.width, frame.height) != size or frame.pts * frame.time_base != Fraction(
                    n, FPS
                ):
                    raise ValueError("Video dimensions or timestamps changed")
                n += 1
            else:
                if (
                    frame.sample_rate != RATE
                    or frame.layout.name != "stereo"
                    or abs(frame.pts * frame.time_base * RATE - samples) > 1
                ):
                    raise ValueError("Audio format or timestamp discontinuity")
                samples += frame.samples
                wave = frame.to_ndarray()
                if not np.isfinite(wave).all():
                    raise ValueError("Non-finite decoded AAC audio")
                energy += float(np.square(wave, dtype=np.float64).sum())
    if n != count or not samples or abs(samples - round(n * RATE / FPS)) >= 1024:
        raise ValueError("MP4 readback failed video length or A/V sync check")
    return dict(
        frames=n,
        width=size[0],
        height=size[1],
        fps=FPS,
        audio_rate=RATE,
        audio_samples=samples,
        audio_rms=(energy / (2 * samples)) ** 0.5,
        av_skew_ms=1000 * (samples / RATE - n / FPS),
    )


@torch.no_grad()
def export_media(modules, gen, path: Path, *, device, clip_frames: int | None = None):
    decoded = latent_frames_to_pixel_frames(gen.video.shape[2])
    count = decoded if clip_frames is None else min(decoded, int(clip_frames))
    if count < 1:
        raise ValueError("Empty validation clip")
    pcm = _audio(modules.audio_vae, gen.audio, device, decoded)
    frames = _frames(modules.video_vae, gen.video, device, decoded)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        scratch = Path(tmp) / path.name
        size = _mux(scratch, frames, count, pcm[:, : round(count * RATE / FPS)])
        result = check_movie(scratch, count, size)
        scratch.replace(path)
    return result
