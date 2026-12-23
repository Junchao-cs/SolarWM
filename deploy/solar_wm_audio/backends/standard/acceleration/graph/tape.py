"""Serial graph pieces sharing one pool; no NCCL operation is recorded."""

import torch

from ..attention.sequence import exchange, restore


class Tape:
    def __init__(self, slots):
        x, _, _, cos, *_ = slots
        n, rows = x.size(1), len(cos)
        self.buffers = {
            exchange: (x.new_empty((8 * n, 3, 7, 128)), x.new_empty((3, 1, rows, 7, 128))),
            restore: (x.new_empty((1, rows, 7, 128)), x.new_empty((1, n, 7168))),
        }
        self.pool = torch.cuda.graph_pool_handle()
        self.pieces = []
        self.active = None

    def begin(self):
        self.active = torch.cuda.CUDAGraph()
        self.active.capture_begin(pool=self.pool)

    def end(self, op=None):
        self.active.capture_end()
        self.pieces.append((self.active, op))
        self.active = None

    def collective(self, op, payload):
        send, result = self.buffers[op]
        send.copy_(payload)
        self.end(op)
        self.begin()
        return result

    def record(self, forward, slots):
        self.begin()
        try:
            out = forward(*slots, tape=self)
        finally:
            if self.active is not None:
                self.end()
        return out

    def replay(self):
        # Each graph reads the preceding collective's destination. Replaying
        # out of order or on concurrent streams would alias the workspace.
        for piece, op in self.pieces:
            piece.replay()
            if op is not None:
                send, receive = self.buffers[op]
                receive.copy_(op(send))

    def reset(self):
        for piece, _ in self.pieces:
            piece.reset()
        self.pieces.clear()
