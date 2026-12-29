"""Check the input and probability gradients of the frozen MAGI-2 experts."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from solar.backends.solar_video.magi2_ar.parallel import _FrozenExperts, expert_forward


@pytest.mark.parametrize("hot", [False, True])
def test_frozen_experts_match_padded_replay(monkeypatch, hot):
    def grouped(x, weight, *, offs):
        ends = offs.tolist()
        rows = [end - start for start, end in zip([0, *ends[:-1]], ends, strict=True)]
        return torch.cat([a @ b for a, b in zip(x.split(rows), weight, strict=True)])

    def activation(x):
        gate, value = x.float().chunk(2, -1)
        return gate.sigmoid() * value

    monkeypatch.setattr(torch, "_grouped_mm", grouped, raising=False)
    gen = torch.Generator().manual_seed(1729)

    def bf(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.bfloat16)

    # A single strided head, including empty experts and tile boundaries.
    x = bf(129, 2, 8)[:, 0].requires_grad_()
    probs = torch.rand(129, 2, generator=gen, requires_grad=True)
    ids = torch.rand(129, 7, generator=gen).topk(2, dim=-1).indices
    if hot:
        ids = torch.tensor([[0, 1]] * len(x))
    args = (x, probs, ids, bf(8, 32, 8), bf(8, 8, 16), activation, 32, 15)
    ref = checkpoint(expert_forward, *args, use_reentrant=False, preserve_rng_state=False)
    actual = checkpoint(_FrozenExperts.apply, *args, use_reentrant=False, preserve_rng_state=False)
    assert torch.equal(actual, ref)
    dy = bf(*ref.shape)
    expected = torch.autograd.grad(ref, (x, probs), dy)
    grads = torch.autograd.grad(actual, (x, probs), dy)
    for result, target in zip(grads, expected, strict=True):
        assert target.norm() > 0
        assert torch.equal(result, target)
