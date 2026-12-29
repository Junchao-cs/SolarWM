"""Source, resolution and candidate selection must be reproducible before DP sharding."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import replace

import pytest

from solar.backends.solar_video.data import CanonicalSampler, IndexRow, ReaderIdentity


def _rows(shards: int) -> list[IndexRow]:
    # The first source lacks the highest resolution. The last one has only a
    # single resolution. Each resolution offers a different number of windows.
    return [
        IndexRow(
            sample_id=f"{source}-{window}",
            shard=f"{source % shards}.tar",
            key=f"{source}-{window}",
            resolution=res,
            source_group=f"clip-{source}",
        )
        for source in range(13)
        for res in range(3)
        if not (source == 0 and res == 2) and not (source == 12 and res != 1)
        for window in range(res + 1)
    ]


@pytest.mark.parametrize("mode, shards", [("global", 1), ("shard_window", 1), ("shard_window", 5)])
def test_weighted_resolution_and_window_rotation_across_replicas(mode, shards):
    rows = _rows(shards)
    weights = (2, 3, 1)

    def make(rank=0, world=1):
        return CanonicalSampler(
            rows,
            identity=ReaderIdentity(rank, world, seed=91),
            unique_sources=True,
            resolution_weights=weights,
            shuffle_mode=mode,
            active_shard_window=2,
        )

    # Gather complete epochs. Each rank can have a different number of local rows.
    epochs = 30
    observed = [[] for _ in range(epochs)]
    for rank in range(3):
        sampler = make(rank, 3)
        while sampler.epoch < epochs:
            row = sampler.next_row()
            if sampler.epoch < epochs:
                observed[sampler.epoch].append(row)

    reference = make()
    seen = Counter()
    for epoch, batch in enumerate(observed):
        assert len(batch) == len({row.source_group for row in batch}) == 13
        assert set(batch) == {reference.next_row() for _ in range(len(batch))}
        for row in rows:
            assert reference.visit_index(row, epoch) == seen[row]
        seen.update(batch)

    # Candidate counts within a resolution differ by at most one. Unavailable
    # resolutions consume no weight, including for sources with only one choice.
    for source in {row.source_group for row in rows}:
        available = {row.resolution for row in rows if row.source_group == source}
        total = sum(weights[r] for r in available)
        for r in available:
            counts = [
                seen[row] for row in rows if row.source_group == source and row.resolution == r
            ]
            assert sum(counts) == epochs * weights[r] // total
            assert max(counts) - min(counts) <= 1


@pytest.mark.parametrize("mode", ["global", "shard_window"])
def test_resolution_rotation_lookahead_and_exact_resume(mode):
    rows = _rows(7)

    def make(index=rows, seed=91, weights=(2, 1, 3)):
        return CanonicalSampler(
            index,
            identity=ReaderIdentity(1, 3, seed),
            unique_sources=True,
            resolution_weights=weights,
            shuffle_mode=mode,
            active_shard_window=2,
        )

    sampler = make()
    for _ in range(37):
        sampler.next_row()
    state = json.loads(json.dumps(sampler.state_dict()))
    replay = make()
    replay.load_state_dict(state)
    upcoming = sampler.peek_upcoming_rows(80)
    assert (
        [sampler.next_row() for _ in upcoming] == [replay.next_row() for _ in upcoming] == upcoming
    )
    for altered in (make(weights=(3, 1, 2)), make(seed=90), make(index=rows[::-1])):
        with pytest.raises(ValueError, match="changed on resume"):
            altered.load_state_dict(state)


def test_source_rotation_uses_local_visit_count_and_preserves_legacy_sampling():
    rows = [IndexRow(str(i), "s", str(i), source_group="one") for i in range(4)]
    rotating = CanonicalSampler(rows, unique_sources=True, rotate_sources=True)
    legacy = CanonicalSampler(rows, unique_sources=True)
    assert "source_rotation" not in legacy.state_dict()
    order = [rotating.next_row() for _ in rows]
    assert set(order) == set(rows)
    for epoch in range(12):
        assert legacy.next_row() == random.Random(42 + 1000003 * epoch + 317).choice(rows)
        assert rotating.next_row() == order[epoch % len(order)]
    assert rotating.visit_index(order[0], 10**12) == 10**12 // 4
    with pytest.raises(ValueError, match="changed on resume"):
        rotating.load_state_dict(legacy.state_dict())


def test_one_row_per_source_uses_epoch_as_visit_and_checks_resume_identity():
    rows = [IndexRow(str(i), "s", str(i)) for i in range(4)]
    sampler = CanonicalSampler(rows, unique_sources=True, rotate_sources=True)
    assert sampler.visit_index(rows[1], 123) == 123
    state = sampler.state_dict()
    swapped = CanonicalSampler(rows[::-1], unique_sources=True, rotate_sources=True)
    with pytest.raises(ValueError, match="changed on resume"):
        swapped.load_state_dict(state)
    state["source_rotation"]["weights"][0] = 7
    with pytest.raises(ValueError, match="changed on resume"):
        sampler.load_state_dict(state)


def test_implicit_source_and_weight_validation():
    rows = [IndexRow(str(i), "s", str(i), resolution=r) for i in range(32) for r in range(2)]
    stream = CanonicalSampler(rows, unique_sources=True, resolution_weights=(1, 1))
    batch = [stream.next_row() for _ in range(32)]
    assert len({row.sample_id for row in batch}) == 32
    assert {row.resolution for row in batch} == {0, 1}
    assert set(batch + [stream.next_row() for _ in range(32)]) == set(rows)
    with pytest.raises(ValueError, match="unique sample_id"):
        CanonicalSampler([*rows, rows[0]], unique_sources=True, resolution_weights=(1, 1))
    with pytest.raises(ValueError, match="outside resolution_weights"):
        CanonicalSampler([replace(rows[0], resolution=-1)], unique_sources=True)
    for invalid in (0, -1, True, 0.5):
        with pytest.raises(ValueError, match="positive integers"):
            CanonicalSampler(rows, unique_sources=True, resolution_weights=(1, invalid))
