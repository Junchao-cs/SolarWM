"""Cached Stage 1.5 resampling on mixed prompt and media timelines."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from solar.backends.solar_video.modeling.layout import SegmentSpec
from solar.backends.solar_video.training import Stage1Core
from solar.backends.solar_video.training.resampling_forcing import (
    draw_resampling_noise,
    resample_packed_joint_histories,
)
from solar.backends.solar_video.training.stage1 import CausalJointInputs
from tests.solar_video.test_stage1p5_forcing_modes_and_packing import _make_fp32_stage1p5_model


def _core(*, routing: bool) -> Stage1Core:
    model, _ = _make_fp32_stage1p5_model()
    model.eval()
    return Stage1Core(
        model,
        torch.zeros(2, 32, 263),
        torch.device("cpu"),
        {
            "stage": "stage1p5",
            "resampling_forcing": {
                "enabled": True,
                "num_steps": 2,
                "timestep_mode": "per_chunk",
                "history_routing": {"enabled": routing, "top_k": 1},
            },
        },
        latent_height=4,
        latent_width=4,
        max_prior_clean_chunks=1,
    )


def _draw(core: Stage1Core, spec: SegmentSpec, history: int):
    count = sum(spec.text_lengths) or 4
    tags = torch.ones(count, dtype=torch.long)
    if spec.has_anchor:
        tags[1:3] = 0
    inputs = CausalJointInputs(
        prompt=torch.randn(1, count, 32),
        tags=tags,
        anchor=torch.randn(1, 4 if spec.has_anchor else 0, 96),
        segments=spec,
    )
    clean = (
        torch.randn(1, 24, spec.video_ends[-1], 4, 4),
        torch.randn(1, 2, spec.audio_ends[-1], 32),
    )
    draw = draw_resampling_noise(
        core,
        cfg=core.resampling_forcing,
        num_history_chunks=history,
        video_channels=24,
        segments=spec,
    )
    if history:
        assert draw.v_eps.shape[2] == spec.video_ends[history - 1]
        assert draw.a_eps.shape[2] == spec.audio_ends[history - 1]
    else:
        assert not draw.active and draw.v_eps is None and draw.a_eps is None
    return inputs, clean, draw


@pytest.mark.parametrize("routing", [True, False])
def test_segmented_rf_cache_matches_replay_without_future_prompts(routing: bool) -> None:
    core = _core(routing=routing)
    items = [
        _draw(core, SegmentSpec((3, 8, 10, 17), (16, 45, 57, 93), (4, 2, 1, 3)), 3),
        _draw(core, SegmentSpec((4, 6, 12), (21, 32, 65), (2, 1, 3), False), 2),
        _draw(core, SegmentSpec((3, 7, 11), (12, 37, 61), has_anchor=False), 2),
    ]

    def _run(batch, *, kv_cache):
        return resample_packed_joint_histories(
            core,
            batch,
            cfg=replace(core.resampling_forcing, kv_cache=kv_cache),
            doc_bank_cache=core._rf_doc_banks,
        )[0]

    cached = _run(items, kv_cache=True)
    reference = _run(items, kv_cache=False)
    for (inp, clean, draw), got, expected in zip(items, cached, reference, strict=True):
        k = draw.num_history_chunks - 1
        for axis, end in enumerate((inp.segments.video_ends[k], inp.segments.audio_ends[k])):
            assert not got[axis].requires_grad
            torch.testing.assert_close(got[axis], expected[axis], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(got[axis][:, :, end:], clean[axis][:, :, end:])

    inp, clean, draw = items[0]
    prompt = inp.prompt.clone()
    prompt[:, sum(inp.segments.text_lengths[:2]) :] *= -10
    changed = _run([(replace(inp, prompt=prompt), clean, draw)], kv_cache=True)[0]
    for axis, end in enumerate((inp.segments.video_ends[1], inp.segments.audio_ends[1])):
        torch.testing.assert_close(changed[axis][:, :, :end], cached[0][axis][:, :, :end])
        assert not torch.allclose(changed[axis][:, :, end:], cached[0][axis][:, :, end:])


def _uneven_history_worker(rank: int, rendezvous: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        core = _core(routing=False)
        a = _draw(core, SegmentSpec((3, 7, 12), (17, 37, 65), (2, 1, 2), False), 2)
        b = _draw(core, SegmentSpec((4, 9), (21, 51), (4, 2)), 1)
        idle, _, draw = _draw(core, SegmentSpec((6,), (31,), (2,), False), 0)
        items = [a, b] if rank else [(idle, None, draw)]
        calls = 0

        def _before_forward(_module, _args):
            nonlocal calls
            calls += 1
            # Emulate a forward collective to catch mismatched ranks even on CPU.
            dist.barrier()

        core.model.register_forward_pre_hook(_before_forward)
        for kv, expected in ((True, 4), (False, 6)):
            calls = 0
            cleaned, stats = resample_packed_joint_histories(
                core,
                items,
                cfg=replace(core.resampling_forcing, kv_cache=kv),
                doc_bank_cache=core._rf_doc_banks,
            )
            assert calls == expected
            if not rank:
                assert cleaned == [None] and stats["resampled_chunks"] == 0.0
    finally:
        dist.destroy_process_group()


def test_no_history_rank_matches_rollout_calls(tmp_path: Path) -> None:
    mp.spawn(_uneven_history_worker, args=((tmp_path / "init").as_uri(),), nprocs=2, join=True)
