"""Session-local W6 ring. Graph addresses never change across sessions."""

import torch

from solar.backends.minimax_h3.fused_prope import _launch, rope_prope

from .history import restore


class Window:
    def __init__(self, device, capacity=1300):
        # [KV, layer, batch, sequence, local heads, channels]
        kw = dict(device=device, dtype=torch.bfloat16)
        self.capacity = capacity
        self.positioned = torch.empty(2, 50, 1, capacity + 1008 + 3024 + 30240 + 340, 7, 128, **kw)
        # The same five slots store raw K/V during warmup and time-raw,
        # spatially positioned K/V after the first full window with sink.
        self.raw = torch.empty(5, 2, 50, 1, 5098, 7, 128, **kw)
        self.sink = torch.empty(2, 50, 1, 3024, 7, 128, **kw)
        self.reuse = True
        self.events = None
        self.reset()

    def reset(self):
        self.next_chunk = 0
        self.prefix = 0
        self.order = []
        self.sink_installs = 0
        self.tail = None
        self.previous = None
        self.restored = 0

    def _check_projection(self, matrices, start, kept):
        # The batch algorithm may round an identical camera differently at
        # different lengths. Require equal BF16 projections, not just poses.
        last, outgoing = self.previous
        current = matrices[:, start:kept]
        if not (
            torch.equal(last[:, :3024], current[:, :3024])
            and torch.equal(last[:, 3024 + outgoing :], current[:, 3024:])
        ):
            raise RuntimeError("History camera projections changed after cache priming")

    @staticmethod
    def _prime(src, dst, cos, sin, mat, promote):
        # Run all 50 layers as a batch with a shared matrix per token. The
        # ring is not promoted until the sink and both AV phases are present.
        k, v = src[:, :, 0].unbind()
        pk, pv = dst[:, :, 0].unbind()
        rope_prope(k, cos, sin, mat, out=pk)
        _launch(v.transpose(1, 2), mat, False, out=pv.transpose(1, 2))
        if promote:
            k[..., 16:48].copy_(pk[..., 16:48])
            k[..., 64:].copy_(pk[..., 64:])
            v.copy_(pv)

    def prepare(self, segment):
        chunk, start, stop, first, history_rows, qr, kr, mats = segment
        if self.events:
            self.events[chunk][0].record()
        if (
            chunk != self.next_chunk
            or start != self.prefix
            or [i for i, _ in self.order] != list(range(first, chunk))
        ):
            raise RuntimeError("Invalid W6 cursor")
        q_m, kv_m, out_m = mats
        pieces = ([self.sink] if first > 0 else []) + [
            self.raw[i % 5, :, :, :, :length] for i, length in self.order
        ]
        kept = start + history_rows
        total = stop + history_rows
        if (
            total > self.positioned.shape[3]
            or total != kv_m.size(1)
            or sum(x.size(3) for x in pieces) != history_rows
        ):
            raise RuntimeError("Joint SGF history does not match rotary tables")
        # Prefix is fixed in global cameras. History changes sliding time at W6.
        # Project the ordered raw rows once for all four evaluations + refresh.
        if self.reuse:
            primed = self.previous is not None
            if primed:
                self._check_projection(kv_m, start, kept)
            pos = start
            for i, part in enumerate(pieces):
                end = pos + part.size(3)
                sink = first > 0 and i == 0
                # The sink starts at a fixed address after the prefix. The
                # original chunk's time basis is not the post-eviction basis.
                if not primed:
                    self._prime(
                        part,
                        self.positioned[:, :, :, pos:end],
                        kr[0][pos:end],
                        kr[1][pos:end],
                        kv_m[:, pos:end],
                        promote=first > 0 and not sink,
                    )
                    self.sink_installs += int(sink)
                elif not sink:
                    restore(part, self.positioned[:, :, :, pos:end], kr[0][pos:end], kr[1][pos:end])
                    self.restored += 1
                pos = end
            if first > 0:
                self.previous = (kv_m[:, start:], self.order[0][1])
                self.tail = (kept, total, qr[0], qr[1], kv_m[:, kept:])
        elif pieces:
            cos, sin = (p[start:kept] for p in kr)
            mat = kv_m[:, start:kept]
            for i in range(50):
                old = torch.cat([part[:, i] for part in pieces], 2)
                dst = self.positioned[:, i, :, start:kept]
                rope_prope(old[0], cos, sin, mat, out=dst[0])
                _launch(old[1].transpose(1, 2), mat, False, out=dst[1].transpose(1, 2))
        if self.events:
            self.events[chunk][1].record()
        return (qr[0], qr[1], q_m, kv_m[:, kept:], out_m), total

    def commit(self, chunk, rows, staging):
        if self.events:
            self.events[chunk][2].record()
        if self.next_chunk != chunk or rows not in (5096, 5098):
            raise RuntimeError("Invalid raw refresh")
        dst = self.raw[chunk % 5, :, :, :, :rows]
        if self.reuse and self.previous is not None:
            start, stop, cos, sin, mat = self.tail
            if stop - start != rows:
                raise RuntimeError("Stale refresh tail")
            # Refresh writes its projected clean K/V to the final attention
            # rows for layers 0..48. Layer 49 exits just after raw K/V.
            active = self.positioned[:, :, :, start:stop]
            rope_prope(staging[0, -1], cos, sin, mat, out=active[0, -1])
            _launch(staging[1, -1].transpose(1, 2), mat, False, out=active[1, -1].transpose(1, 2))
            dst.copy_(active)
            # Preserve raw temporal pairs only; K's XY/camera and all of V
            # are already positioned. These writes happen outside Graphs.
            for start_dim in (0, 48):
                pair = slice(start_dim, start_dim + 16)
                dst[0, ..., pair].copy_(staging[0, ..., pair])
            self.tail = None
        else:
            dst.copy_(staging)
        if chunk == 0:
            self.sink.copy_(dst[:, :, :, :3024])
        self.order = [*self.order, (chunk, rows)][-5:]
        self.next_chunk += 1
        if self.events:
            self.events[chunk][3].record()
