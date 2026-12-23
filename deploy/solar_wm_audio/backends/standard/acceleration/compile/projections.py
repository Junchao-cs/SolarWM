"""Dynamic row dimension shared by prefix and both joint AV suffixes."""

import torch
from torch.nn import functional as F


def project(x, wq, wk, wv, bq, bk, bv):
    return (F.linear(x, wq, bq), F.linear(x, wk, bk), F.linear(x, wv, bv))


def pack(q, k, v):
    # [1, S, 56, 128] -> contiguous destination-major, no SP padding.
    return (
        torch.stack((q, k, v), dim=2)
        .reshape(-1, 3, 8, 7, 128)
        .permute(2, 0, 1, 3, 4)
        .contiguous()
        .flatten(0, 1)
    )


class Projections:
    def __init__(self, enabled, stats):
        self.enabled = enabled
        if enabled:

            def lower(gm, examples):
                stats["inductor_graphs"] += 1
                return torch._inductor.compile(gm, examples)

            self.project = torch.compile(project, backend=lower, fullgraph=True)
            self.pack = torch.compile(pack, backend=lower, fullgraph=True)
        else:
            self.project, self.pack = project, pack

    def __call__(self, attn, x):
        from solar.backends.minimax_h3.fused_ops import qk_norm

        if self.enabled:
            torch._dynamo.mark_dynamic(x, 1)
        q, k, v = self.project(
            x,
            attn.to_q.weight,
            attn.to_k.weight,
            attn.to_v.weight,
            attn.to_q.bias,
            attn.to_k.bias,
            attn.to_v.bias,
        )
        q = qk_norm(attn.norm_q, q.unflatten(-1, (56, 128)))
        k = qk_norm(attn.norm_k, k.unflatten(-1, (56, 128)))
        v = v.unflatten(-1, (56, 128))
        if self.enabled:
            for t in (q, k, v):
                torch._dynamo.mark_dynamic(t, 1)
        return self.pack(q, k, v)
