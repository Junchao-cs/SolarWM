"""Keep graph storage; release only idle allocator segments before a miss."""

import torch

from ....standard.acceleration.graph.bank import Bank


class MemoryGraphBank(Bank):
    def call(self, key, forward, tensors):
        if self.enabled and key is not None and key not in self.graphs:
            # During capture, PyTorch cannot recover memory held by a different
            # stream's unused segments. Do this only on a new graph, never on
            # steady replays. Live graph pools, static inputs and K/V survive.
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return super().call(key, forward, tensors)
