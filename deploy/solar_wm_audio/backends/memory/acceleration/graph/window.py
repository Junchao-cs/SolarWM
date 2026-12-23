"""One chronological K/V cache and a sidecar for the sliding time lanes."""

import torch

from solar.backends.minimax_h3.fused_prope import _launch, rope_prope

from ....standard.acceleration.graph.history import restore
from ....standard.acceleration.graph.window import Window


class MemoryWindow(Window):
    """Always address the same big buffer; a replay never advances history."""

    def __init__(self, device):
        kw = dict(device=device, dtype=torch.bfloat16)
        self.capacity = 1300
        rows = self.capacity + 1008 + 3024 + 30600 + 5040
        self.positioned = torch.empty(2, 50, 1, rows, 7, 128, **kw)
        self.staging = torch.empty(2, 50, 1, 5098, 7, 128, **kw)
        self.temporal = torch.empty(5, 50, 1, 5098, 7, 32, **kw)
        self.scratch = torch.empty(2, 1, rows, 7, 128, **kw)
        self.reset()

    @property
    def layers(self):
        return {i: self.order for i in range(self.positioned.shape[1])}

    def reset(self):
        super().reset()
        self.warm_history = None

    def warm_layer(self, i, total):
        # Before the first slide, the PRoPE projection algorithm may change
        # with batch length. Keep raw history and project one layer at a time.
        start, end, rotary, mat = self.warm_history
        src = self.positioned[:, i]
        dst = self.scratch[:, :, :total]
        dst[:, :, :start].copy_(src[:, :, :start])
        self._prime(
            src[:, :, start:end].unsqueeze(1),
            dst[:, :, start:end].unsqueeze(1),
            *rotary,
            mat,
            promote=False,
        )
        return dst.unbind()

    def _time(self, chunk, block, *, save):
        side = self.temporal[chunk % 5, :, :, : block.size(3)]
        for i, offset in enumerate((0, 48)):
            raw = block[0, ..., offset : offset + 16]
            slot = side[..., i * 16 : (i + 1) * 16]
            if save:
                slot.copy_(raw)
            else:
                raw.copy_(slot)

    def prepare(self, segment):
        j, start, stop, first, history, qr, kr, (qm, km, om) = segment
        kept, total = start + history, stop + history
        if (
            j != self.next_chunk
            or start != self.prefix
            or total != km.size(1)
            or [i for i, _ in self.order] != list(range(first, j))
            or sum(n for _, n in self.order) + (3024 if first else 0) != history
        ):
            raise RuntimeError("History differs from the AV rotary plan")
        self.warm_history = None
        if not first and history:
            self.warm_history = (start, kept, tuple(x[start:kept] for x in kr), km[:, start:kept])
        if first:
            if self.previous is None:
                # First eviction: the first three video latents are now
                # a fixed sink. Chunk 0 occupies 5040 + 2*28 rows.
                src = start + 5096
                raw = self.staging[:, :, :, :3024]
                sink = self.positioned[:, :, :, start : start + 3024]
                raw.copy_(sink)
                self._prime(
                    raw,
                    sink,
                    kr[0][start : start + 3024],
                    kr[1][start : start + 3024],
                    km[:, start : start + 3024],
                    promote=False,
                )
                self.sink_installs += 1
            else:
                self._check_projection(km, start, kept)
                src = start + 3024 + self.previous[1]
            dst = start + 3024
            for old, count in self.order:
                # The 28/28/29 audio cycle makes consecutive spans overlap.
                # Stage one old chunk before moving the next one left.
                raw = self.staging[:, :, :, :count]
                raw.copy_(self.positioned[:, :, :, src : src + count])
                target = self.positioned[:, :, :, dst : dst + count]
                cos, sin = kr[0][dst : dst + count], kr[1][dst : dst + count]
                if self.previous is None:
                    self._time(old, raw, save=True)
                    self._prime(raw, target, cos, sin, km[:, dst : dst + count], promote=False)
                else:
                    self._time(old, raw, save=False)
                    restore(raw, target, cos, sin)
                    self.restored += 1
                src += count
                dst += count
            self.previous = (km[:, start:], self.order[0][1])
        self.tail = (kept, total, qr[0], qr[1], km[:, kept:])
        return (qr[0], qr[1], qm, km[:, kept:], om), total

    def commit(self, chunk, rows, staging):
        start, stop, cos, sin, mat = self.tail
        if self.next_chunk != chunk or rows not in (5096, 5098) or stop - start != rows:
            raise RuntimeError("Invalid clean AV commit")
        dst = self.positioned[:, :, :, start:stop]
        if self.previous is None:
            dst.copy_(staging)
        else:
            # All but the last layer already wrote positioned AV during refresh.
            rope_prope(staging[0, -1], cos, sin, mat, out=dst[0, -1])
            _launch(staging[1, -1].transpose(1, 2), mat, False, out=dst[1, -1].transpose(1, 2))
            self._time(chunk, staging, save=True)
        self.tail = None
        self.order = [*self.order, (chunk, rows)][-5:]
        self.next_chunk += 1
