"""Factor the conditioned SGF pass into session, chunk and solver-step work."""

import torch

from solar.backends.minimax_h3.model import MINIMAX_H3_MODALITY_NUM
from solar.backends.minimax_h3.stage2_audio import H3JointSGFCore

from ...standard.acceleration.attention.backend import blocks as joint_blocks
from ...standard.acceleration.attention.sequence import shard
from ...standard.acceleration.operators.adaln import TimeTable
from ...standard.runtime.acceleration import LiteCore, project
from ..acceleration.attention.backend import blocks
from ..acceleration.attention.plan import prepare
from ..acceleration.compile.projections import MemoryProjections, check_adapters
from ..acceleration.graph.bank import MemoryGraphBank
from ..acceleration.graph.window import MemoryWindow


class MemoryCore(LiteCore):
    def __init__(self, parent, args):
        H3JointSGFCore.__init__(
            self,
            parent.model,
            None,
            parent.device,
            parent.train,
            camera_translation_transform=parent.camera_translation_transform,
        )
        self.parent = parent
        self.base = parent.model.get_base_model()
        if self.base.rope.rope_freq_dim != 16:
            raise ValueError("Requires H3 temporal layout")
        if args.fusion == "live":
            check_adapters(self.base)
            projections = MemoryProjections
            merged = 0
        else:
            from solar.backends.minimax_h3.lora import H3_LORA_SUFFIXES

            from ...standard.acceleration.compile.projections import Projections

            projections = Projections
            merged = sum(
                type(b.get_submodule(path)) is torch.nn.Linear
                for b in self.base.transformer_blocks
                for path in H3_LORA_SUFFIXES
            )
            if merged != 300:
                raise RuntimeError("Incomplete main block fusion")
        self.stats = dict(
            merged=merged,
            live_memory_projections=300 - merged,
            captures=0,
            hits=0,
            inductor_graphs=0,
            prefixes=0,
            denoise=0,
            refresh=0,
            bank_passes=0,
        )
        self.window = MemoryWindow(self.device)
        self.staging = self.window.staging
        self.tables = TimeTable(self.base)
        self.kernels = projections(not args.no_compile, self.stats)
        # Two AV widths x denoise/refresh, two transition graphs and one
        # full retrieval graph per prompt length. Keep an A→B→A pair hot.
        self.bank = MemoryGraphBank(not args.no_graph, self.stats, capacity=14)
        self.share_memory = True
        self.step = 0
        self.memory_rows = 0

    def call(self, total, *, prefix, **kw):
        if prefix or (not self.memory_rows and self.window.warm_history is None):
            return joint_blocks(self.base, self.kernels, self.window, total, prefix=prefix, **kw)
        return blocks(self.base, self.kernels, self.window, total, self.memory_rows, **kw)

    def _prepare(self, inputs, chunk, times):
        selected = inputs.memory.select(chunk)
        self.memory_rows = len(selected) * 1008
        if not self.memory_rows:
            return super()._prepare(inputs, chunk, times)
        self.spec = self.layout.layout_for_chunk(chunk)
        self.transforms, self.total, bank, raw, tags = prepare(
            self.parent, self.base, inputs, self.spec, self.window
        )
        # In the upstream layout clean bank rows and text have the same t=1,
        # but different modality tags. Reuse the existing modulation table.
        _, mod, channels, _ = self.tables.lookup(0, self.spec.packed, times)
        ids = channels[0] * MINIMAX_H3_MODALITY_NUM + tags
        hidden = project(self.base.proj_in, raw).to(torch.bfloat16)
        self.fill_inputs = (hidden, ids, mod, *bank)
        self._fill()

    def _fill(self):
        total, n = self.total, self.memory_rows
        local = shard(n)
        x, ids, *rest = self.fill_inputs

        def forward(x, indices, mod, cos, sin, qm, km, om, visible, tape=None):
            return blocks(
                self.base,
                self.kernels,
                self.window,
                total,
                n,
                refresh=False,
                staging=None,
                x=x,
                indices=indices,
                modulation=mod,
                cos=cos,
                sin=sin,
                qm=qm,
                km=km,
                om=om,
                visible=visible,
                tape=tape,
            )

        key = ("bank", n, total) if n == 5040 else None
        self.bank.call(key, forward, (x[:, local].contiguous(), ids[local], *rest))
        self.stats["bank_passes"] += 1

    def student_forward(self, inputs, noisy, times, **kwargs):
        if self.step and self.memory_rows and not self.share_memory:
            self._fill()
        result = super().student_forward(inputs, noisy, times, **kwargs)
        if kwargs.get("commit_cache"):
            inputs.memory.commit(noisy[0], kwargs["chunk_index"], self.window)
            self.fill_inputs = None
        return result


def accelerate(core, args):
    return MemoryCore(core, args)
