"""Training invariants independent of the optional upstream and accelerator."""

from pathlib import Path

import pytest
import torch

from solar.backends.solar_video import SolarVideoBackend
from solar.backends.solar_video.magi2_ar.backbone import shard_span
from solar.backends.solar_video.magi2_ar.objective import local_losses
from solar.backends.solar_video.magi2_ar.packing import prepare, select_window
from solar.backends.solar_video.magi2_ar.parallel import expert_layout, sink_attention
from solar.config.loader import load_config
from solar.errors import ConfigurationError


def example():
    path = (
        Path(__file__).resolve().parents[2]
        / "configs/solar_video_audio/magi_2/stage1-varlen-ar-inversecfg-audio-fullparam-sp8.yaml"
    )
    cfg = load_config(path, ["distributed.world_size=24"]).values
    meta = {
        "shot_tokens": [[0.0, 4.0, 2], [4.0, 8.0, 6], [8.0, 12.0, 10]],
        "prompt_tokens": 14,
        "source_sha256": "example",
    }
    data = {
        "video": torch.ones((48, 76, 2, 2)),
        "audio": torch.ones((518, 64)),
        "text": torch.ones((14, 5120)),
    }
    return data, meta, cfg


def test_magi2_config_uses_sp_once():
    _, _, cfg = example()
    assert cfg["train"]["global_batch_size"] == 3
    assert cfg["data"]["chunking"]["duration_sec"] == 5
    assert cfg["train"]["forcing_mode"] == "upgraded_df"
    backend = SolarVideoBackend()
    backend.validate_config(cfg)
    cfg["distributed"]["expert_parallel_size"] = 16
    with pytest.raises(ConfigurationError):
        backend.validate_config(cfg)


def test_native_direction_padding_and_prompt_alignment():
    data, meta, cfg = example()
    b = prepare(data, meta, 0, cfg, 42)
    blank = prepare(data, meta, 0, cfg, 42, torch.zeros((1, 5120)))
    assert b.history == blank.history and len(b.ends) == 3

    def media(x):
        return (x.mod != 2) & (torch.arange(len(x.x)) < x.ends[-1])

    torch.testing.assert_close(b.x[media(b)], blank.x[media(blank)])
    torch.testing.assert_close(b.coords[media(b)], blank.coords[media(blank)])
    torch.testing.assert_close(b.target[media(b)], blank.target[media(blank)])
    assert len(b.x) % 8 == 0
    assert not b.sigma[b.ends[-1] :].any()
    # A unit clean latent must be recovered by the native descending-sigma Euler update.
    recovered = b.x - b.sigma[:, None] * b.target
    torch.testing.assert_close(recovered[media(b), :48], torch.ones_like(recovered[media(b), :48]))
    assert (b.mod[: b.ends[0]] == 2).sum() == 10
    assert 0 in {prepare(data, meta, 0, cfg, k).history for k in range(5)}


def test_rotating_windows_and_variable_cuts():
    data, meta, cfg = example()
    cfg["data"]["chunking"]["duration_sec"] = 4.0
    cfg["train"]["sequence_packing"]["max_tokens_per_rank"] = 40
    assert {select_window(data, meta, k, cfg)[2] for k in range(3)} == {0, 1, 2}
    cfg["train"]["sequence_packing"]["max_tokens_per_rank"] = 200
    cfg["data"]["chunking"].update(mode="variable", min_duration_sec=3.0, max_duration_sec=5.0)
    spec, _, _, _ = select_window(data, meta, 0, cfg)
    assert spec.video_ends == (26, 51, 76)
    assert spec.text_lengths == (6, 10, 14)


def test_sp_partial_losses_and_unconditional_stop_gradient():
    data, meta, cfg = example()
    batch = prepare(data, meta, 0, cfg, 12)
    x = torch.randn_like(batch.x, requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    options = cfg["train"]["inverse_cfg"]
    whole = local_losses(x, y, batch, 0, options)
    parts = sum(
        local_losses(a, b, batch, i, options)
        for i, (a, b) in enumerate(zip(x.chunk(8), y.chunk(8), strict=True))
    )
    torch.testing.assert_close(whole, parts)
    parts.sum().backward()
    assert y.grad is None and x.grad.abs().sum() > 0
    assert not x.grad[batch.sigma == 0].any()


def test_sink_and_future_isolation():
    q = torch.randn(7, 2, 16, requires_grad=True)
    k = torch.randn(7, 1, 16, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    s = torch.randn(2, requires_grad=True)
    y = sink_attention(q, k, v, s, [3, 6])
    dot = torch.einsum("thd,shd->ths", q[:3], k[:3]) / 4
    weights = torch.cat((dot, s[None, :, None].expand(3, -1, -1)), dim=-1).softmax(-1)
    ref = torch.einsum("ths,shd->thd", weights[:, :, :3], v[:3])
    torch.testing.assert_close(y[:3], ref)
    assert not y[6].any()
    y[:3].square().sum().backward()
    assert not k.grad[3:].any() and not v.grad[3:].any() and s.grad.abs().sum() > 0


def test_routing_and_uneven_shards():
    ids = torch.tensor([[3, 0], [1, 0], [3, 0], [0, 1]])
    order, slots, inverse, ends = expert_layout(ids, 4)
    assert (ends % 8 == 0).all()
    buf = torch.zeros(int(ends[-1]), dtype=torch.long)
    buf[slots] = order
    assert torch.equal(buf[inverse], torch.arange(ids.numel()))
    for rows in (2, 16, 64, 512, 4096):
        spans = [shard_span(rows, 19, i) for i in range(19)]
        assert [j for a, b in spans for j in range(a, b)] == list(range(rows))


@pytest.mark.parametrize("combine_rows", [0, 3])
def test_tiled_expert_output_and_all_gradients(monkeypatch, combine_rows):
    from solar.backends.solar_video.magi2_ar.parallel import expert_forward, expert_tiles

    assert expert_tiles([8, 16, 48, 56, 64], 16) == [2, 1, 2]

    def grouped(x, weight, *, offs):
        ends = offs.tolist()
        return torch.cat(
            [x[a:b] @ w for a, b, w in zip([0, *ends[:-1]], ends, weight, strict=True)]
        )

    monkeypatch.setattr(torch, "_grouped_mm", grouped, raising=False)
    x = torch.randn(9, 4, requires_grad=True)
    probs = torch.randn(9, 2, requires_grad=True)
    ids = torch.tensor([[0, 3]] * 8 + [[1, 3]])
    up = torch.randn(4, 16, 4, requires_grad=True)
    down = torch.randn(4, 4, 8, requires_grad=True)

    def activation(x):
        a, b = x.chunk(2, -1)
        return a.sigmoid() * b

    actual = expert_forward(
        x, probs, ids, up, down, activation, tile_rows=8, combine_rows=combine_rows
    )
    hidden = activation(torch.einsum("si,skhi->skh", x, up[ids]))
    ref = torch.einsum("sk,skh,skih->si", probs, hidden, down[ids])
    torch.testing.assert_close(actual, ref)
    params = (x, probs, up, down)
    for a, b in zip(
        torch.autograd.grad(actual.sum(), params),
        torch.autograd.grad(ref.sum(), params),
        strict=True,
    ):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-5)


def test_each_caption_row_is_visible_once_and_both_branches_fit():
    data, meta, cfg = example()
    batch = prepare(data, meta, 0, cfg, 42)
    assert batch.text_sizes == [10, 4, 0]
    torch.testing.assert_close(batch.coords[batch.mod == 2, 0], torch.arange(2, 16).float())
    assert torch.equal(batch.text, data["text"])
    with pytest.raises(ValueError, match="empty condition"):
        prepare(data, meta, 0, cfg, 42, torch.zeros(0, 5120))
    cfg["train"]["sequence_packing"]["max_tokens_per_rank"] = 110
    empty = torch.zeros(180, 5120)
    cond = prepare(data, meta, 0, cfg, 42, empty_length=len(empty))
    blank = prepare(data, meta, 0, cfg, 42, empty)
    assert len(blank.text) == 180 and max(len(cond.x), len(blank.x)) <= 880
    assert cond.start == blank.start and len(cond.ends) == len(blank.ends) < 3
    assert cond.history == blank.history


def test_condition_queries_cannot_read_media_or_future_conditions():
    q, k, v = (torch.randn(9, 1, 16, requires_grad=True) for _ in range(3))
    out = sink_attention(q, k, v, torch.zeros(1), [3, 6, 9], [1, 0, 1])
    out[2].sum().backward(retain_graph=True)
    assert not v.grad[:2].any() and not v.grad[3:].any()
    v.grad.zero_()
    out[8].sum().backward(retain_graph=True)
    assert v.grad[2].abs().sum() > 0 and v.grad[8].abs().sum() > 0
    assert not v.grad[:2].any() and not v.grad[3:8].any()
    v.grad.zero_()
    out[4].sum().backward()
    assert not v.grad[6:].any() and v.grad[2].abs().sum() > 0


def test_host_slab_round_trip_and_optimizer_equivalence():
    from solar.backends.solar_video.magi2_ar.memory import (
        move_moments,
        pack_residual,
        unpack_residual,
    )

    x = torch.randn(19, 23, dtype=torch.bfloat16).T
    packed = pack_residual(x, 64)
    assert torch.equal(unpack_residual(packed), x)
    a = torch.nn.Parameter(torch.randn(16, 32))
    b = torch.nn.Parameter(a.detach().clone())
    left, right = (torch.optim.AdamW([p], lr=1e-4, fused=True) for p in (a, b))
    for _ in range(3):
        a.grad = torch.randn_like(a)
        b.grad = a.grad.clone()
        left.step()
        move_moments(right, to_cpu=False)
        right.step()
        move_moments(right, to_cpu=True)
        assert torch.equal(a, b)


def test_memory_probe_limits_resume_without_mutating_the_recipe():
    from solar.backends.solar_video.magi2_ar.trainer import step_config

    _, _, cfg = example()
    cfg["train"]["stream_activations"] = True
    packing = cfg["train"]["sequence_packing"]
    packing["initial_token_budgets"] = [1000, 2000]
    backend = SolarVideoBackend()
    backend.validate_config(cfg)
    assert [
        step_config(cfg, i)["train"]["sequence_packing"]["max_tokens_per_rank"] for i in range(4)
    ] == [1000, 2000, packing["max_tokens_per_rank"], packing["max_tokens_per_rank"]]
    packing["initial_token_budgets"] = [0]
    with pytest.raises(ConfigurationError):
        backend.validate_config(cfg)


def test_tiled_residual_uses_original_branch_and_preserves_gradients():
    from types import SimpleNamespace

    from solar.backends.solar_video.magi2_ar.memory import _mix

    class Mixer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))

        def pre(self, x, ctx):
            weights = self.scale.repeat_interleave(torch.tensor(ctx.sizes))
            v = x.mean(1)
            return v.sin(), v.cos(), v * weights[:, None]

        @staticmethod
        def post(x, y, h, r):
            return x * r[:, None, :] + (y * h)[:, None, :]

    class FullSequence(torch.nn.Linear):
        def forward(self, x, ctx):
            assert len(x) == sum(ctx.sizes) == 13
            return super().forward(x).cumsum(dim=0)

    x = torch.randn(13, 4, 8, requires_grad=True)
    mixer = Mixer()
    fn = FullSequence(8, 8)
    ctx = SimpleNamespace(sizes=[8, 2, 3])
    h, r, v = mixer.pre(x, ctx)
    ref = mixer.post(x, fn(v, ctx), h, r)
    actual = _mix(mixer, fn, x, ctx, (ctx,), 3)
    torch.testing.assert_close(actual, ref)
    tensors = (x, *mixer.parameters(), *fn.parameters())
    first = torch.autograd.grad(ref.square().sum(), tensors)
    second = torch.autograd.grad(actual.square().sum(), tensors)
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-5)


def test_hot_expert_only_tiles_activation(monkeypatch):
    from solar.backends.solar_video.magi2_ar.parallel import expert_forward

    def grouped(x, weight, *, offs):
        ends = offs.tolist()
        return torch.cat(
            [x[a:b] @ w for a, b, w in zip([0, *ends[:-1]], ends, weight, strict=True)]
        )

    monkeypatch.setattr(torch, "_grouped_mm", grouped, raising=False)
    torch.manual_seed(123)
    ids = torch.tensor([[0, 1]] * 129)
    x = torch.randn(129, 8, dtype=torch.bfloat16, requires_grad=True)
    probs = torch.rand(129, 2, requires_grad=True)
    up = torch.randn(2, 32, 8, dtype=x.dtype, requires_grad=True)
    down = torch.randn(2, 8, 16, dtype=x.dtype, requires_grad=True)
    seen = []

    def activate(chunk):
        seen.append(len(chunk))
        a, b = chunk.float().chunk(2, dim=-1)
        return a.sigmoid() * b

    args = (x, probs, ids, up, down, activate)
    params = (x, probs, up, down)
    ref = expert_forward(*args, tile_rows=4096, combine_rows=32)
    ref_grads = torch.autograd.grad(ref.float().square().mean(), params)
    seen.clear()
    out = expert_forward(*args, tile_rows=32, combine_rows=32)
    grads = torch.autograd.grad(out.float().square().mean(), params)
    assert max(seen) <= 32
    assert torch.equal(out, ref)
    for actual, expected in zip(grads, ref_grads, strict=True):
        assert torch.equal(actual, expected)


def test_native_training_mask_keeps_gradients_through_frozen_routes():
    from solar.backends.solar_video.magi2_ar.backbone import freeze_native
    from solar.backends.solar_video.magi2_ar.trainer import _signature

    _, _, cfg = example()
    assert cfg["train"]["freeze_router"] and cfg["train"]["freeze_routed_experts"]
    assert cfg["checkpoint"]["interval"] == 500
    torch.manual_seed(556)
    core = torch.nn.Module()
    core.moe = torch.nn.Module()
    core.moe.router = torch.nn.Linear(4, 2, bias=False)
    core.moe.W_gate_up = torch.nn.Parameter(torch.randn(2, 4, 6))
    core.moe.W_down = torch.nn.Parameter(torch.randn(2, 6, 4))
    core.shared = torch.nn.Linear(4, 4)
    core.modality = torch.nn.Linear(4, 4)
    core.attention = torch.nn.Linear(4, 4)
    x = torch.randn(7, 4, requires_grad=True)

    def run():
        core.zero_grad(set_to_none=True)
        x.grad = None
        h = core.attention(x)
        probs = core.moe.router(h).sigmoid()
        probs.retain_grad()
        experts = (h @ core.moe.W_gate_up).tanh() @ core.moe.W_down
        routed = torch.einsum("te,etd->td", probs, experts)
        out = routed + (core.shared(h) + core.modality(h))
        out.square().mean().backward()
        return [out.detach(), x.grad.clone(), probs.grad.clone()] + [
            p.grad.clone() for k, p in core.named_parameters() if not k.startswith("moe.")
        ]

    baseline = run()
    freeze_native(core, freeze_router=True, freeze_routed_experts=True)
    comparison = run()
    assert all(torch.equal(x, y) for x, y in zip(baseline, comparison, strict=True))
    assert all(t.norm() > 0 for t in comparison)
    saved = {k: v.detach().clone() for k, v in core.named_parameters()}
    trainable = [p for p in core.parameters() if p.requires_grad]
    adam = torch.optim.AdamW(trainable, lr=1e-4)
    adam.step()
    for k, v in core.named_parameters():
        assert torch.equal(saved[k], v) == k.startswith("moe.")
        assert (v.grad is None) == k.startswith("moe.")
        assert (v not in adam.state) == k.startswith("moe.")

    signed = _signature(cfg, "same-data")
    cfg["train"]["freeze_routed_experts"] = False
    assert _signature(cfg, "same-data") != signed
    cfg["train"]["freeze_router"] = "yes"
    with pytest.raises(ConfigurationError):
        SolarVideoBackend().validate_config(cfg)


def test_exclude_held_out_sources_without_reshuffling():
    import json
    import random

    from solar.backends.solar_video.magi2_ar.catalog import Catalog

    ds = Catalog.__new__(Catalog)
    ds.seed, ds.epoch, ds.excluded = 42, None, set()
    ds.rows = [json.dumps({"source_sha256": k}) for k in ("a", "b", "c", "a", "d", "e")]
    ds._read = lambda i, epoch: (i, epoch)
    plan = {
        "schema": "solarwm.magi2.holdout.v1",
        "items": {"first": "a", "second": "d"},
        "validate": ["second"],
    }
    ds._reserve(plan)
    assert len(ds) == 3
    assert ds.validation_sample("second") == (4, 0)
    for epoch in (0, 1, 0):
        order = list(range(6))
        random.Random(ds.seed + epoch).shuffle(order)
        expected = [(i, epoch) for i in order if i not in {0, 3, 4}]
        assert [ds.sample(len(ds) * epoch + j) for j in range(3)] == expected
    with pytest.raises(ValueError):
        ds._reserve(dict(plan, validate=["first", "first"]))
