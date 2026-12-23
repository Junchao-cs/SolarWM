"""One serial consumer. Graphs hold addresses, never session-specific values."""

from collections import OrderedDict

import torch
import torch.distributed as dist

from .tape import Tape


def fence(phase, key):
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()
    if dist.get_rank() == 0:
        print("graph", phase, key, flush=True)


class Bank:
    def __init__(self, enabled, stats, capacity=12):
        self.enabled, self.stats = enabled, stats
        self.graphs = OrderedDict()
        self.capacity = capacity

    def close(self):
        torch.cuda.synchronize()
        for graph, _, _, _ in self.graphs.values():
            graph.reset()
        self.graphs.clear()

    def _replay(self, stream, graph):
        caller = torch.cuda.current_stream()
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            graph.replay()
        caller.wait_stream(stream)

    def call(self, key, forward, tensors):
        if not self.enabled or key is None:
            return forward(*tensors)
        item = self.graphs.get(key)
        if item is None:
            if len(self.graphs) == self.capacity:
                torch.cuda.synchronize()
                _, (old, _, _, _) = self.graphs.popitem(last=False)
                old.reset()
            slots = tuple(t.contiguous().clone() for t in tensors)
            # Warm up shape-dependent kernels/collectives; capture cannot advance
            # the ring. Staging is committed only after the real replay returns.
            fence("warmup", key)
            reference = forward(*slots)
            fence("primed", key)
            graph = Tape(slots)
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                forward(*slots)
                fence("capture", key)
                out = graph.record(forward, slots)
                fence("captured", key)
            self._replay(stream, graph)
            fence("checked", key)
            if reference is not None:
                torch.testing.assert_close(out, reference, rtol=0, atol=0)
            self.graphs[key] = (graph, slots, out, stream)
            self.stats["captures"] += 1
            return out
        else:
            self.graphs.move_to_end(key)
            graph, slots, out, stream = item
            for dst, src in zip(slots, tensors, strict=True):
                if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
                    raise RuntimeError("Graph inputs changed")
                dst.copy_(src)
            self.stats["hits"] += 1
        self._replay(stream, graph)
        return out
