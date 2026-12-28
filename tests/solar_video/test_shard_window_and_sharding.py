"""Contract tests for two-level shard_window streaming shuffle and cross-source WDS sharding."""

from __future__ import annotations

import json
import time
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch

from solar.backends.solar_video.config import validate_config
from solar.backends.solar_video.data import (
    CanonicalSampler,
    IndexRow,
    ReaderIdentity,
    ShardCandidate,
    ShardWindowSampler,
    audit_shard_source_diversity,
    build_encoder_contract,
    build_training_stream,
    plan_cross_source_shards,
    repack_tar_shards_cross_source,
    write_index,
    write_tar_shard,
)
from solar.backends.solar_video.modeling.geometry import (
    audio_latents_for_video,
    latent_frames_to_pixel_frames,
)
from solar.errors import ConfigurationError


def _make_synthetic_sample(
    sample_id: str,
    *,
    encoded_latents: int = 12,
    audio_steps: int = 63,
    prompt_tokens: int = 16,
    latent_height: int = 8,
    latent_width: int = 8,
    source_group: str = "src0",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    tensors = {
        "target_latents": torch.randn(24, encoded_latents, latent_height, latent_width),
        "anchor_latents": torch.randn(24, 1, latent_height, latent_width),
        "audio_latents": torch.randn(2, 32, audio_steps),
        "prompt_embeds": torch.randn(prompt_tokens, 64),
        "text_token_tags": torch.ones(prompt_tokens, dtype=torch.long),
        "has_audio": torch.tensor([True]),
    }
    meta = {
        "sample_id": sample_id,
        "source_group": source_group,
        "has_audio": True,
        "domain": "default",
        "encoded_latents": encoded_latents,
        "audio_steps": audio_steps,
        "prompt_tokens": prompt_tokens,
    }
    return tensors, meta


def _write_synthetic_wds_dataset(
    root: Path,
    *,
    num_shards: int = 16,
    samples_per_shard: int = 6,
    variable_latents: tuple[int, ...] = (7, 12, 17),
) -> tuple[list[IndexRow], dict[str, int]]:
    rows: list[IndexRow] = []
    shard_sizes: dict[str, int] = {}
    for s_idx in range(num_shards):
        rel_shard = f"shards/train/{s_idx:05d}.tar"
        src_group = f"batch-{s_idx:04d}"
        entries: dict[str, tuple[dict[str, torch.Tensor], dict[str, Any]]] = {}
        for c_idx in range(samples_per_shard):
            sid = f"{src_group}__clip_{c_idx:03d}"
            t_lat = variable_latents[(s_idx + c_idx) % len(variable_latents)]
            a_steps = audio_latents_for_video(latent_frames_to_pixel_frames(t_lat))
            entries[sid] = _make_synthetic_sample(
                sid,
                encoded_latents=t_lat,
                audio_steps=a_steps,
                prompt_tokens=16,
                source_group=src_group,
            )
            rows.append(
                IndexRow(
                    sample_id=sid,
                    shard=rel_shard,
                    key=sid,
                    has_audio=True,
                    domain="default",
                    encoded_latents=t_lat,
                    audio_steps=a_steps,
                    prompt_tokens=16,
                )
            )
        tar_path = root / rel_shard
        write_tar_shard(tar_path, entries)
        shard_sizes[rel_shard] = int(tar_path.stat().st_size)

    write_index(root / "index.train.jsonl.gz", rows)
    write_index(root / "index.test.jsonl.gz", rows[:samples_per_shard])
    contract = build_encoder_contract(
        pixel_frames=158,
        encoded_latents=47,
        height=128,
        width=128,
        audio_enabled=True,
        audio_steps=audio_latents_for_video(158),
        variable_length=True,
    )
    (root / "encoder-contract.json").write_text(json.dumps(contract), encoding="utf-8")
    return rows, shard_sizes


def test_shard_window_100pct_consumption_and_dp_partitioning() -> None:
    rows: list[IndexRow] = []
    for s_idx in range(24):
        count = 5 + (s_idx % 4)
        for c_idx in range(count):
            sid = f"batch-{s_idx:03d}/clip-{c_idx:02d}"
            rows.append(IndexRow(sample_id=sid, shard=f"shards/{s_idx:05d}.tar", key=sid))

    sampler = ShardWindowSampler(
        rows,
        identity=ReaderIdentity(dp_rank=0, dp_world_size=1, seed=123),
        active_shard_window=8,
    )
    assert len(sampler.active_shards()) == 8

    # Consume exactly 2 full epochs and verify 100% lossless per-epoch multiset + shard release
    expected_ids = Counter(r.sample_id for r in rows)
    for expected_ep in (0, 1):
        drawn: list[str] = []
        completed: list[str] = []
        for _ in range(len(rows)):
            drawn.append(sampler.next_row().sample_id)
            assert sampler.epoch == expected_ep
            completed.extend(sampler.pop_completed_shards())
        assert Counter(drawn) == expected_ids
        assert sorted(completed) == sorted({r.shard for r in rows})

    # Verify DP=4 disjoint shard partitioning covers 100% of all 24 shards & samples
    dp_union: list[str] = []
    dp_shards_per_rank: list[set[str]] = []
    for dp_r in range(4):
        dp_s = CanonicalSampler(
            rows,
            identity=ReaderIdentity(dp_rank=dp_r, dp_world_size=4, seed=77),
            shuffle_mode="shard_window",
            active_shard_window=4,
        )
        rank_total = sum(1 for r in rows if r.shard in set(dp_s.peek_upcoming_shards(6)))
        rank_rows = [dp_s.next_row() for _ in range(rank_total)]
        dp_union.extend(r.sample_id for r in rank_rows)
        dp_shards_per_rank.append({r.shard for r in rank_rows})

    assert Counter(dp_union) == expected_ids
    for i in range(4):
        for j in range(i + 1, 4):
            assert dp_shards_per_rank[i].isdisjoint(dp_shards_per_rank[j])


def test_shard_window_interleaving_breaks_same_source_batch_correlation() -> None:
    rows = [
        IndexRow(
            sample_id=f"batch-{s_idx:04d}__clip_{c_idx:03d}",
            shard=f"shards/{s_idx:05d}.tar",
            key=f"c{c_idx}",
        )
        for s_idx in range(32)
        for c_idx in range(12)
    ]
    sampler = CanonicalSampler(
        rows,
        identity=ReaderIdentity(seed=2026),
        shuffle_mode="shard_window",
        active_shard_window=32,
    )
    stream_draws = [sampler.next_row() for _ in range(len(rows))]
    same_adj = sum(1 for a, b in pairwise(stream_draws) if a.shard == b.shard)
    same_adj_ratio = same_adj / float(len(stream_draws) - 1)
    # Sequential tar reading would have 11/12 = 91.7% adjacent same-shard collisions;
    # 32-way active shard window brings it close to ~1/32 (~3.1%), strictly < 10%.
    assert same_adj_ratio < 0.10

    # Every sliding 16-sample pack window mixes >= 10 distinct shards on average:
    distinct_per_16 = [
        len({r.shard for r in stream_draws[offset : offset + 16]}) for offset in range(0, 256, 16)
    ]
    assert sum(distinct_per_16) / len(distinct_per_16) >= 10.0


def test_shard_window_state_dict_and_packed_stream_exact_resume(tmp_path: Path) -> None:
    rows, _sizes = _write_synthetic_wds_dataset(tmp_path, num_shards=12, samples_per_shard=5)

    # 1. Direct sampler peek + checkpoint mid-window and across epoch boundary
    ref = CanonicalSampler(
        rows,
        identity=ReaderIdentity(seed=99),
        shuffle_mode="shard_window",
        active_shard_window=5,
    )
    peek15 = [r.sample_id for r in ref.peek_upcoming_rows(15)]
    full_seq: list[str] = []
    saved_states: dict[int, dict[str, Any]] = {}
    for step in range(len(rows) * 2 + 7):
        if step in (0, 11, 58, 60, 73):
            saved_states[step] = json.loads(json.dumps(ref.state_dict()))
        full_seq.append(ref.next_row().sample_id)
    assert full_seq[:15] == peek15

    for ckpt_step, state_json in saved_states.items():
        resumed = CanonicalSampler(
            rows,
            identity=ReaderIdentity(seed=99),
            shuffle_mode="shard_window",
            active_shard_window=5,
        )
        resumed.load_state_dict(state_json)
        tail = [resumed.next_row().sample_id for _ in range(len(full_seq) - ckpt_step)]
        assert tail == full_seq[ckpt_step:], f"mismatch resuming from step {ckpt_step}"

    # 2. Full PackedPreencodedStream + PreencodedStream(shard_window) stream_state.json parity
    data_cfg = {
        "variable_length": True,
        "min_encoded_latents": 7,
        "transport": {"kind": "local", "root": str(tmp_path), "max_cached_shards": 8},
        "index_root": str(tmp_path),
        "train_index": "index.train.jsonl.gz",
        "test_index": "index.test.jsonl.gz",
        "encoder_contract_path": str(tmp_path / "encoder-contract.json"),
        "pixel_frames": 158,
        "height": 128,
        "width": 128,
        "av": {"profile": "native24_158f_v1", "enabled": True},
        "encoded_latents": 47,
        "latent_channels": 24,
        "latent_height": 8,
        "latent_width": 8,
        "seed": 314,
        "shuffle_mode": "shard_window",
        "active_shard_window": 6,
    }
    packing_cfg = {
        "enabled": True,
        "strategy": "best_fit",
        "max_tokens_per_rank": 1600,
        "pad_to_max_tokens": False,
        "packing_buffer_size": 16,
        "max_samples_per_pack": 8,
        "oversize_policy": "allow_single",
    }

    stream_a = build_training_stream(
        data_cfg,
        packing_cfg=packing_cfg,
        sp_size=1,
        stage="stage0p5",
    )
    batches_a = []
    ckpt_payload: dict[str, Any] = {}
    for idx in range(18):
        if idx == 7:
            ckpt_payload = json.loads(json.dumps(stream_a.state_dict()))
        b = stream_a.next()
        batches_a.append(([s.sample_id for s in b.samples], b.active_tokens))
    stream_a.close()

    stream_b = build_training_stream(
        data_cfg,
        packing_cfg=packing_cfg,
        sp_size=1,
        stage="stage0p5",
    )
    stream_b.load_state_dict(ckpt_payload)
    batches_b = []
    for _ in range(7, 18):
        b = stream_b.next()
        batches_b.append(([s.sample_id for s in b.samples], b.active_tokens))
    stream_b.close()

    assert batches_b == batches_a[7:]


class _CountingObjectStore:
    def __init__(self, remote_root: Path) -> None:
        self.remote_root = remote_root
        self.downloads: Counter[str] = Counter()

    def download_to_path(self, key: str, destination: Path) -> int:
        clean = key.lstrip("/")
        self.downloads[clean] += 1
        src = self.remote_root / clean
        data = src.read_bytes()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        return len(data)


def test_shard_window_prefetch_tracks_live_shards_at_epoch_end(tmp_path: Path) -> None:
    from solar.backends.solar_video.data.stream import PreencodedStream

    rows, _ = _write_synthetic_wds_dataset(tmp_path, num_shards=12, samples_per_shard=1)
    stream = PreencodedStream(
        {
            "transport": {
                "kind": "s3",
                "cache_dir": str(tmp_path / "cache"),
                "prefetch_shards": 2,
                "warmup_shards": 0,
            },
            "index_root": str(tmp_path),
            "train_index": "index.train.jsonl.gz",
            "variable_length": True,
            "latent_height": 8,
            "latent_width": 8,
            "seed": 55,
            "shuffle_mode": "shard_window",
            "active_shard_window": 5,
        },
        object_client=_CountingObjectStore(tmp_path),
    )
    try:
        prefetcher = stream.prefetcher
        assert prefetcher is not None
        # Check requests directly so worker completion and cancellation cannot hide overfetch.
        with patch.object(prefetcher, "prefetch", wraps=prefetcher.prefetch) as prefetch:
            for _ in rows:
                stream.next()
                requested = set(prefetch.call_args.args[0])
                active = set(stream.sampler.active_shards())
                assert active <= requested
                assert len(requested - active) == 2

            state = stream.state_dict()
            # The weighted first draw can be outside the first two slots of the new window.
            first = stream.sampler.peek_upcoming_rows(1)[0]
            assert first.shard in requested
            stream.load_state_dict(state)
            assert stream.state_dict() == state
            assert set(prefetch.call_args.args[0]) == requested
            assert stream.next().sample_id == first.sample_id
    finally:
        stream.close()


def test_s3_shard_window_zero_redownload_and_strict_local_cache_cap(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote_bucket"
    rows, shard_sizes = _write_synthetic_wds_dataset(
        remote_dir,
        num_shards=12,
        samples_per_shard=4,
    )
    max_single_shard = max(shard_sizes.values())
    # Tight local disk budget: holds at most 4 shards concurrently even though window requests 10!
    tight_budget_gb = (max_single_shard * 4.2) / float(1024**3)
    cache_dir = tmp_path / "local_nvme_cache"
    store = _CountingObjectStore(remote_dir)

    from solar.backends.solar_video.data.stream import PreencodedStream

    stream = PreencodedStream(
        {
            "variable_length": True,
            "min_encoded_latents": 7,
            "transport": {
                "kind": "s3",
                "bucket": remote_dir.name,
                "prefix": "",
                "cache_dir": str(cache_dir),
                "max_cache_gb": tight_budget_gb,
                "prefetch_shards": 2,
                "prefetch_workers": 2,
                "warmup_shards": 2,
                "max_cached_shards": 16,
            },
            "index_root": str(remote_dir),
            "train_index": "index.train.jsonl.gz",
            "test_index": "index.test.jsonl.gz",
            "encoder_contract_path": "encoder-contract.json",
            "pixel_frames": 158,
            "height": 128,
            "width": 128,
            "av": {"profile": "native24_158f_v1", "enabled": True},
            "encoded_latents": 47,
            "latent_channels": 24,
            "latent_height": 8,
            "latent_width": 8,
            "seed": 55,
            "shuffle_mode": "shard_window",
            "active_shard_window": 10,
        },
        object_client=store,
    )
    assert stream.prefetcher is not None
    max_bytes = stream.prefetcher.max_cache_bytes
    assert max_bytes is not None

    seen_ids: list[str] = []
    for _ in range(len(rows)):
        sample = stream.next()
        seen_ids.append(sample.sample_id)
        stats = stream.prefetch_stats()
        assert stats["cached_bytes"] <= max_bytes

    final_stats = stream.prefetch_stats()
    stream.close()

    # 1. 100% of samples consumed across all 12 shards
    assert Counter(seen_ids) == Counter(r.sample_id for r in rows)
    # 2. Zero intra-epoch re-downloads: 12 Epoch-0 shards + <= 2 Epoch-1 lookahead prefetches
    tar_downloads = {k: v for k, v in store.downloads.items() if k.endswith(".tar")}
    assert len(tar_downloads) == 12
    assert sum(tar_downloads.values()) <= 12 + 2
    assert final_stats["cache_misses"] == 0
    assert final_stats["cache_hits"] + final_stats["in_flight_hits"] == 12
    # 3. Consumed shards were actively evicted to stay strictly within tight_budget_gb
    assert final_stats["evicted_shards"] >= 8
    assert final_stats["cached_bytes"] <= max_bytes

    # 4. Ample local cache regime: across 2 full epochs, every .tar is downloaded ONCE and reused!
    ample_cache_dir = tmp_path / "ample_nvme_cache"
    ample_store = _CountingObjectStore(remote_dir)
    ample_stream = PreencodedStream(
        {
            "variable_length": True,
            "min_encoded_latents": 7,
            "transport": {
                "kind": "s3",
                "bucket": remote_dir.name,
                "prefix": "",
                "cache_dir": str(ample_cache_dir),
                "max_cache_gb": 1.0,
                "prefetch_shards": 4,
                "prefetch_workers": 2,
                "warmup_shards": 4,
                "max_cached_shards": 16,
            },
            "index_root": str(remote_dir),
            "train_index": "index.train.jsonl.gz",
            "test_index": "index.test.jsonl.gz",
            "encoder_contract_path": "encoder-contract.json",
            "pixel_frames": 158,
            "height": 128,
            "width": 128,
            "av": {"profile": "native24_158f_v1", "enabled": True},
            "encoded_latents": 47,
            "latent_channels": 24,
            "latent_height": 8,
            "latent_width": 8,
            "seed": 55,
            "shuffle_mode": "shard_window",
            "active_shard_window": 8,
        },
        object_client=ample_store,
    )
    for _ in range(len(rows) * 2):
        ample_stream.next()
    ample_stream.close()
    ample_tars = {k: v for k, v in ample_store.downloads.items() if k.endswith(".tar")}
    assert len(ample_tars) == 12
    assert set(ample_tars.values()) == {1}


def test_in_flight_prefetch_join_vs_unprefetched_cache_miss(tmp_path: Path) -> None:
    """Joining an already-scheduled lookahead prefetch must not count as an unscheduled miss."""

    from solar.backends.solar_video.data.prefetch import ShardPrefetcher
    from solar.backends.solar_video.data.stream import PreencodedStream

    remote_dir = tmp_path / "slow_remote"
    rows, shard_sizes = _write_synthetic_wds_dataset(
        remote_dir,
        num_shards=6,
        samples_per_shard=2,
    )
    tight_budget_gb = (max(shard_sizes.values()) * 4.2) / float(1024**3)

    class _SlowStore(_CountingObjectStore):
        def download_to_path(self, key: str, destination: Path) -> int:
            if key.endswith(".tar"):
                time.sleep(0.015)
            return super().download_to_path(key, destination)

    slow_store = _SlowStore(remote_dir)
    stream = PreencodedStream(
        {
            "variable_length": True,
            "min_encoded_latents": 7,
            "transport": {
                "kind": "s3",
                "bucket": remote_dir.name,
                "prefix": "",
                "cache_dir": str(tmp_path / "slow_cache"),
                "max_cache_gb": tight_budget_gb,
                "prefetch_shards": 2,
                "prefetch_workers": 2,
                "warmup_shards": 1,
                "max_cached_shards": 8,
            },
            "index_root": str(remote_dir),
            "train_index": "index.train.jsonl.gz",
            "test_index": "index.test.jsonl.gz",
            "encoder_contract_path": "encoder-contract.json",
            "pixel_frames": 158,
            "height": 128,
            "width": 128,
            "av": {"profile": "native24_158f_v1", "enabled": True},
            "encoded_latents": 47,
            "latent_channels": 24,
            "latent_height": 8,
            "latent_width": 8,
            "seed": 55,
            "shuffle_mode": "shard_window",
            "active_shard_window": 6,
        },
        object_client=slow_store,
    )
    for _ in range(len(rows)):
        stream.next()
    st = stream.prefetch_stats()
    stream.close()
    assert st["cache_misses"] == 0
    assert st["in_flight_hits"] >= 1
    assert st["cache_hits"] + st["in_flight_hits"] == 6

    # Conversely, resolving an unprefetched shard cold must record an honest cache_misses == 1:
    cold_pf = ShardPrefetcher(
        _CountingObjectStore(remote_dir),
        cache_dir=tmp_path / "cold_cache",
        prefetch_shards=0,
        num_workers=1,
    )
    try:
        resolved, _waited = cold_pf.resolve_shard_path("shards/train/00000.tar")
        assert resolved.is_file()
        cold_st = cold_pf.stats()
        assert cold_st["cache_misses"] == 1
        assert cold_st["in_flight_hits"] == 0
    finally:
        cold_pf.close()


def test_cross_source_wds_sharding_disperses_same_video_batches(tmp_path: Path) -> None:
    # Build 12 bad single-batch .tar archives (10 clips per long video = 120 clips)
    bad_dir = tmp_path / "single_batch_tars"
    bad_tars: list[Path] = []
    bad_pairs: list[tuple[str, str]] = []
    for b_idx in range(12):
        b_name = f"batch-{b_idx:04d}"
        tar_p = bad_dir / f"{b_name}.tar"
        entries = {
            f"{b_name}__clip_{c_idx:03d}": _make_synthetic_sample(
                f"{b_name}__clip_{c_idx:03d}",
                encoded_latents=7,
                audio_steps=38,
                source_group=b_name,
            )
            for c_idx in range(10)
        }
        write_tar_shard(tar_p, entries)
        bad_tars.append(tar_p)
        for _ in range(10):
            bad_pairs.append((tar_p.name, b_name))

    bad_audit = audit_shard_source_diversity(bad_pairs)
    assert bad_audit["single_source_multi_item_shards"] == 12
    assert bad_audit["max_dominant_source_fraction"] == 1.0

    one_tar_bytes = bad_tars[0].stat().st_size
    out_dir = tmp_path / "formal_cross_batch_wds"
    summary = repack_tar_shards_cross_source(
        bad_tars,
        out_dir,
        target_shard_bytes=one_tar_bytes,
        mode="hash_bucket",
        seed=42,
    )
    assert summary["samples_written"] == 120
    div = summary["diversity"]
    assert div["single_source_multi_item_shards"] == 0
    assert div["min_unique_sources_per_shard"] >= 4
    assert div["max_dominant_source_fraction"] <= 0.45

    # Also verify plan_cross_source_shards global_shuffle determinism
    cands = [
        ShardCandidate(
            sample_id=f"b{b}/c{c}",
            source_group=f"b{b}",
            clip_id=f"c{c}",
            estimated_bytes=100,
        )
        for b in range(16)
        for c in range(8)
    ]
    plan_1 = plan_cross_source_shards(cands, target_shard_bytes=1600, mode="global_shuffle", seed=7)
    plan_2 = plan_cross_source_shards(cands, target_shard_bytes=1600, mode="global_shuffle", seed=7)
    assert plan_1 == plan_2
    assert sum(len(g) for g in plan_1) == 128


def test_config_validator_accepts_shard_window_and_rejects_invalid_shuffle_mode(
    tmp_path: Path,
) -> None:
    import yaml

    repo_root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load(
        (
            repo_root
            / "configs"
            / "solar_video_audio"
            / "stage1-varlen-df-inversecfg-audio-lora384-sp2.yaml"
        ).read_text(encoding="utf-8")
    )
    cfg["data"]["shuffle_mode"] = "shard_window"
    cfg["data"]["active_shard_window"] = 64
    validate_config(cfg)

    cfg["data"]["shuffle_mode"] = "random_jump_invalid"
    with pytest.raises(ConfigurationError, match="shuffle_mode"):
        validate_config(cfg)


def test_cache_budget_applies_when_discovering_a_completed_download(tmp_path: Path) -> None:
    """A reader can discover a completed tar before the worker records the download."""
    from solar.backends.solar_video.data.prefetch import ShardPrefetcher

    cache = ShardPrefetcher(
        _CountingObjectStore(tmp_path / "store"), cache_dir=tmp_path / "cache", max_cache_bytes=16
    )
    try:
        first = cache.shards_root / "first.tar"
        second = cache.shards_root / "second.tar"
        first.write_bytes(b"x" * 12)
        assert cache.is_cached(first.name)
        cache.mark_shard_consumed(first.name)
        second.write_bytes(b"y" * 12)
        assert cache.is_cached(second.name)
        assert cache.stats()["cached_bytes"] == 12
        assert not first.exists()
        assert second.is_file()
    finally:
        cache.close()
