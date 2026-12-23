"""SP8 video pieces and the source-length stereo track."""

import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch.distributed as dist

from ..media import pixels
from ..media.archive import Archive
from ..vae.backends import Backends


class Cache:
    @contextmanager
    def installed(self, name):
        before = os.environ["TORCHINDUCTOR_CACHE_DIR"]
        folder = Path(before) / name
        folder.mkdir(parents=True, exist_ok=True)
        try:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(folder)
            yield
        finally:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = before


class Decoder:
    def __init__(self, cfg, args, device):
        self.rank = dist.get_rank()
        self.device = device
        self.backend = "streamrender" if args.streamrender else "current"
        self.video = Backends(
            dict(
                vae_ranks=getattr(args, "native_vae_ranks", 8),
                streamrender_weights=args.streamrender,
            ),
            cfg,
            device=device,
            rank=self.rank,
            cache=Cache(),
        )
        self.video.load(self.backend)
        self.stream_audio = args.stream_audio
        if self.rank == 0:
            from solar.backends.minimax_h3.optional import load_conditioners

            pixels.prepare(args.out)
            self.audio = load_conditioners(
                cfg["model"],
                device=device,
                qwen=False,
                audio_vae=True,
                video_vae=False,
                audio_vae_dtype="float32",
                schedulers=False,
            ).audio_vae

    def start(self, stem):
        self.stem = stem
        self.video.start(self.backend)
        self.count = 0
        self.pieces = []
        self.decode_ms = []
        self.stereo = None
        self.stereo_ms = []
        if self.stream_audio and self.rank == 0:
            from ..vae.stereo import Stereo

            self.stereo = Stereo(self.audio, self.device)

    def receive(self, chunk, offset, cpu, timestamp):
        self.count += cpu.shape[2]
        self.pieces.append(cpu)

    def push(self, chunk, z, audio):
        ms = self.video.push(chunk, z.contiguous(), self.receive)
        self.decode_ms.append(ms)
        if self.stereo:
            started = time.perf_counter()
            self.stereo.push(audio)
            self.stereo_ms.append(1000 * (time.perf_counter() - started))
        if self.stream_audio:
            dist.barrier()

    def finish(self, audio):
        from solar.backends.minimax_h3.audio import decode_audio
        from solar.inference.audio import _ffmpeg_executable, encode_wav, mux_audio_file

        self.video.finish()
        result = {}
        if self.rank == 0:
            n = len(self.decode_ms)
            if self.count != 17 * n or audio.shape != (1, 2, n * 85 // 3, 32):
                raise RuntimeError("Incomplete AV tracks")
            started = time.perf_counter()
            if self.stereo:
                streamed = self.stereo.finish()
                result.update(
                    stereo_ms=self.stereo_ms,
                    lookahead=self.stereo.context,
                    drain_ms=1000 * (time.perf_counter() - started),
                )
            check = time.perf_counter()
            waveform = decode_audio(
                audio_vae=self.audio,
                rows=audio.flatten(1, 2),
                device=self.device,
                pixel_frames=self.count,
            )
            result["audio_ms"] = 1000 * (time.perf_counter() - check)
            if self.stereo:
                delta = streamed - waveform
                result.update(
                    audio_max_abs=delta.abs().max().item(),
                    audio_rmse=delta.square().mean().sqrt().item(),
                )
                waveform = streamed
            result.update(
                frames=self.count,
                samples=waveform.size(-1),
                waveform_rms=waveform.square().mean().sqrt().item(),
            )
            wav = self.stem.with_suffix(".wav")
            wav.write_bytes(encode_wav(waveform=waveform, sample_rate=32000))
            target = self.stem.with_suffix(".mp4")
            encoder = Archive(target, _ffmpeg_executable())
            try:
                for part in self.pieces:
                    for frame in part[0].unbind(1):
                        encoder.append(pixels.rgb(frame))
                encoder.finish()
            except BaseException:
                encoder.abort()
                raise
            self.pieces.clear()
            mux_audio_file(video_path=target, wav_path=wav)
            result["audio_and_export_ms"] = 1000 * (time.perf_counter() - started)
        dist.barrier()
        return result
