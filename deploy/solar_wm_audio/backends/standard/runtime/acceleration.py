"""Stateless timestep kernels on top of the native joint sampler and W6 layout."""

from functools import partial

import torch

from solar.backends.minimax_h3 import distributed as sp
from solar.backends.minimax_h3.layout import patchify_video, unpatchify_video
from solar.backends.minimax_h3.model import get_parameter_dtype
from solar.backends.minimax_h3.stage2_audio import H3JointSGFCore
from solar.backends.minimax_h3.stage2_audio_attention import JointSGFAttention, JointSGFLayoutCache
from solar.backends.minimax_h3.torch_flow import predict_clean_sample

from ..acceleration.attention.backend import blocks
from ..acceleration.attention.sequence import shard
from ..acceleration.compile.projections import Projections
from ..acceleration.graph.bank import Bank
from ..acceleration.graph.window import Window
from ..acceleration.operators.adaln import TimeTable
from ..acceleration.operators.merge import merge


def project(module, x):
    return module(x.to(get_parameter_dtype(module)))


class LiteCore(H3JointSGFCore):
    def __init__(self, parent, args):
        super().__init__(
            parent.model,
            None,
            parent.device,
            parent.train,
            camera_translation_transform=parent.camera_translation_transform,
        )
        self.base = self.model.get_base_model()
        if self.base.rope.rope_freq_dim != 16:
            raise ValueError("Requires H3 rotate-half layout with 16 temporal pairs")
        self.stats = dict(
            merged=merge(self.base),
            captures=0,
            hits=0,
            inductor_graphs=0,
            prefixes=0,
            denoise=0,
            refresh=0,
        )
        self.window = Window(self.device)
        self.staging = torch.empty_like(self.window.raw[0])
        self.tables = TimeTable(self.base)
        self.kernels = Projections(not args.no_compile, self.stats)
        self.bank = Bank(not args.no_graph, self.stats)
        self.call = partial(blocks, self.base, self.kernels, self.window)
        self.step = 0

    def _begin(self, inputs, total):
        tags = tuple(inputs.tags.cpu().tolist())
        if not 1 <= len(tags) <= self.window.capacity:
            raise ValueError("Unsupported number of unpadded prompt rows")
        self.layout = JointSGFLayoutCache(
            tags, total_chunks=total, height=48, width=84, device=self.device
        )
        self.window.reset()
        self.window.prefix = len(tags) + 1008

    def _prefix(self, inputs, times, plan):
        length = self.window.prefix
        local = shard(length)
        base = self.base
        text = base.token_refiner(project(base.context_embedder, inputs.prompt))
        anchor = project(base.proj_in, inputs.anchor).to(text.dtype)
        x = torch.cat((text, anchor), 1)[:, local].contiguous()
        _, mod, _, ids = self.tables.for_rows(0, self.spec.packed, times, True, local)
        rot, matrices = plan
        self.call(
            length,
            prefix=True,
            refresh=False,
            staging=None,
            x=x,
            indices=ids,
            modulation=mod,
            cos=rot[0],
            sin=rot[1],
            qm=matrices[0],
            km=matrices[1],
            om=matrices[2],
        )
        self.stats["prefixes"] += 1

    def _prepare(self, inputs, chunk, times):
        self.spec = self.layout.layout_for_chunk(chunk)
        control = JointSGFAttention(
            self.spec,
            inputs.views,
            inputs.intrinsics,
            camera_translation_transform="linear_d32",
            local_window_camera=False,
            sink_video_latents=3,
        ).prepare_rotaries(self.base.rope)
        prefix, (segment,) = control._build_plan(torch.bfloat16, self.device, 1)
        if chunk == 0:
            self._prefix(inputs, times, prefix)
        self.transforms, self.total = self.window.prepare(segment)

    def student_forward(
        self,
        inputs,
        noisy,
        times,
        *,
        chunk_index,
        cache,
        total_chunks,
        commit_cache=False,
        start_chunk=0,
    ):
        chunk, step = chunk_index, self.step
        if start_chunk != 0 or commit_cache != (step == 4) or torch.is_grad_enabled():
            raise RuntimeError("Lite requires clean-start inference with 4 denoise + 1 refresh")
        if step == 0:
            if chunk == 0:
                self._begin(inputs, total_chunks)
            self._prepare(inputs, chunk, times)
        layout = self.spec.packed
        rows = 5040 + 2 * layout.noisy_audio_steps
        local = shard(rows)
        temb, mod, index, ids = self.tables.for_rows(step, layout, times, False, local)
        base = self.base
        video = project(base.proj_in, patchify_video(noisy[0]))
        audio = project(base.audio_proj_in, noisy[1].flatten(1, 2))
        x = torch.cat((video, audio), 1)[:, local].to(torch.bfloat16).contiguous()
        staging = self.staging[:, :, :, :rows]
        key = (rows, self.total, commit_cache) if chunk >= 6 else None

        def forward(x, ids, mod, cos, sin, qm, km, om, tape=None):
            return self.call(
                self.total,
                prefix=False,
                refresh=commit_cache,
                staging=staging,
                x=x,
                indices=ids,
                modulation=mod,
                cos=cos,
                sin=sin,
                qm=qm,
                km=km,
                om=om,
                tape=tape,
            )

        y = self.bank.call(key, forward, (x, ids, mod, *self.transforms))
        self.step = (step + 1) % 5
        if commit_cache:
            self.window.commit(chunk, rows, staging)
            self.stats["refresh"] += 1
            return None
        self.stats["denoise"] += 1
        hidden = base.norm_out(y, temb, index).to(get_parameter_dtype(base.proj_out))
        heads = torch.cat((base.proj_out(hidden), base.audio_proj_out(hidden)), -1)
        packed = sp.sequence_all_gather(heads, dim=1)
        vp = unpatchify_video(packed[:, :5040, :96], 5, 48, 84)
        ap = packed[:, 5040:, 96:].reshape_as(noisy[1])
        return tuple(
            predict_clean_sample(x, v.float(), t)
            for x, v, t in zip(noisy, (vp, ap), times, strict=True)
        )


def accelerate(core, args):
    return LiteCore(core, args)
