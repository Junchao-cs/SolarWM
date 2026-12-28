"""Contract tests for Best-Fit sequence packing, 158f budget-cliff elimination,
large local shard caching, and coordinated schema validation.
"""

from __future__ import annotations

import copy
import json
import os
import random
import shutil
from collections import namedtuple
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from solar.backends.solar_video.config import validate_config
from solar.backends.solar_video.data.archive import (
    DEFAULT_MAX_CACHED_SHARDS,
    ShardArchiveCache,
    ShardTarCache,
    write_tar_shard,
)
from solar.backends.solar_video.data.contracts import PreencodedSample, build_encoder_contract
from solar.backends.solar_video.data.index import IndexRow, write_index
from solar.backends.solar_video.data.packing import (
    DEFAULT_MAX_SAMPLES_PER_PACK,
    DEFAULT_PACKING_BUFFER_SIZE,
    PackedPreencodedStream,
    SequencePackingConfig,
    simulate_index_packing,
)
from solar.backends.solar_video.data.prefetch import (
    DEFAULT_MAX_CACHE_GB,
    DEFAULT_MAX_FREE_SPACE_FRACTION,
    DEFAULT_PREFETCH_SHARDS,
    DEFAULT_PREFETCH_WORKERS,
    DEFAULT_WARMUP_SHARDS,
    MIN_AUTO_CACHE_BYTES,
    ShardPrefetcher,
    build_prefetcher_from_transport,
    resolve_max_cache_bytes,
)
from solar.backends.solar_video.data.stream import PreencodedStream, build_training_stream
from solar.backends.solar_video.modeling.geometry import (
    audio_latents_for_video,
    latent_frames_to_pixel_frames,
)
from solar.config import load_config
from solar.errors import ConfigurationError

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "configs" / "solar_video_audio"


def _make_stub_sample(
    sample_id: str,
    *,
    total_tokens: int,
    latent_frames: int = 2,
    latent_height: int = 2,
    latent_width: int = 2,
    audio_steps: int = 1,
) -> PreencodedSample:
    """Create a lightweight CPU PreencodedSample with exact Stage 0.5 bidirectional token length."""

    rows_per_frame = (latent_height // 2) * (latent_width // 2)
    fixed_tokens = rows_per_frame * (1 + latent_frames) + 2 * audio_steps
    num_text_tokens = total_tokens - fixed_tokens
    assert num_text_tokens >= 1, f"total_tokens={total_tokens} must exceed {fixed_tokens}"
    return PreencodedSample(
        sample_id=sample_id,
        prompt_embeds=torch.zeros((num_text_tokens, 4), dtype=torch.float32),
        text_token_tags=torch.ones((num_text_tokens,), dtype=torch.long),
        anchor_latents=torch.zeros((24, 1, latent_height, latent_width), dtype=torch.float32),
        target_latents=torch.zeros(
            (24, latent_frames, latent_height, latent_width), dtype=torch.float32
        ),
        has_audio=True,
        audio_latents=torch.zeros((2, 4, audio_steps), dtype=torch.float32),
        audio_valid_fraction=torch.ones((audio_steps,), dtype=torch.float32),
        caption="",
    )


class _InMemoryListStream:
    """Deterministic resumable stream over an in-memory sequence of PreencodedSample items."""

    def __init__(self, samples: list[PreencodedSample]) -> None:
        self._samples = list(samples)
        self._by_id = {s.sample_id: s for s in samples}
        self._cursor = 0

    def next_with_locator(self) -> tuple[dict[str, Any], PreencodedSample]:
        sample = self._samples[self._cursor % len(self._samples)]
        loc = {"cursor": self._cursor, "sample_id": sample.sample_id}
        self._cursor += 1
        return loc, sample

    def read_from_locator(self, locator: dict[str, Any]) -> PreencodedSample:
        return self._by_id[str(locator["sample_id"])]

    def state_dict(self) -> dict[str, Any]:
        return {"schema": "solar_video.sampler.v1", "cursor": self._cursor}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._cursor = int(state["cursor"])

    def close(self) -> None:
        pass


class _CountingObjectStore:
    """Zero-network local object store fake tracking every download call."""

    def __init__(self, origin: Path) -> None:
        self.origin = Path(origin)
        self.downloads: list[str] = []

    def download_to_path(self, key: str, destination: Path) -> int:
        clean = key.lstrip("/")
        data = (self.origin / clean).read_bytes()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        self.downloads.append(clean)
        return len(data)


def test_packing_defaults_and_batch_budget_properties() -> None:
    cfg = SequencePackingConfig()
    assert cfg.strategy == "best_fit"
    assert cfg.pad_to_max_tokens is False
    assert cfg.packing_buffer_size == 128 == DEFAULT_PACKING_BUFFER_SIZE
    assert cfg.max_samples_per_pack == 32 == DEFAULT_MAX_SAMPLES_PER_PACK

    # On 2x2 latent grid with patch (1,2,2), rows_per_frame=1, anchor=1, target(2f)=2 -> 3 + text:
    samples = [_make_stub_sample(f"s{i}", total_tokens=50) for i in range(4)]
    packer = PackedPreencodedStream(
        _InMemoryListStream(samples),
        token_budget=160,
        latent_height=2,
        latent_width=2,
        packing_buffer_size=4,
    )
    assert packer.strategy == "best_fit"
    assert packer.pad_to_max_tokens is False
    assert packer.max_samples_per_pack == 32

    batch = packer.next()
    assert batch.num_samples == 3
    assert batch.active_tokens == 150
    assert batch.budget_tokens == 160
    assert batch.padded_tokens == 150  # pad_to_max_tokens=False -> zero wasted pad tokens
    assert batch.utilization == pytest.approx(1.0)
    assert batch.budget_fill_ratio == pytest.approx(150.0 / 160.0)
    packer.close()


def test_best_fit_eliminates_tail_fragmentation_and_tie_breaks_fifo() -> None:
    # Each sample on 2x2 grid (2 latent frames, 0 audio) has total tokens = 3 + num_text_tokens.
    # Budget = 1000.
    # Anchor s0 = 600 tokens -> remaining budget = 400.
    # Buffer holds: s1=120, s2=130, s3=395 (tie A), s4=395 (tie B), s5=200.
    # - First-Fit picks s1 (120) + s2 (130) -> 600 + 120 + 130 = 850 (85.0% fill).
    # - Best-Fit picks s3 (395, earliest among 395-token ties!) -> 600 + 395 = 995 (99.5% fill),
    #   leaving [s1, s2, s4, s5] in exact FIFO order without starving s1/s2!
    spec = [
        ("s0", 600),
        ("s1", 120),
        ("s2", 130),
        ("s3_tie_first", 395),
        ("s4_tie_second", 395),
        ("s5", 200),
    ]
    samples = [_make_stub_sample(sid, total_tokens=tot) for sid, tot in spec]

    ff = PackedPreencodedStream(
        _InMemoryListStream(samples),
        token_budget=1000,
        latent_height=2,
        latent_width=2,
        packing_buffer_size=6,
        strategy="first_fit",
    )
    bf = PackedPreencodedStream(
        _InMemoryListStream(samples),
        token_budget=1000,
        latent_height=2,
        latent_width=2,
        packing_buffer_size=6,
        strategy="best_fit",
    )

    ff_batch = ff.next()
    bf_batch = bf.next()
    assert [s.sample_id for s in ff_batch.samples] == ["s0", "s1", "s2"]
    assert ff_batch.active_tokens == 850
    assert ff_batch.budget_fill_ratio == pytest.approx(0.85)

    assert [s.sample_id for s in bf_batch.samples] == ["s0", "s3_tie_first"]
    assert bf_batch.active_tokens == 995
    assert bf_batch.budget_fill_ratio == pytest.approx(0.995)

    # Next Best-Fit pack must anchor on s1 (earliest remaining buffered sample -> no starvation)
    # and preserve exact state_dict / load_state_dict resume determinism:
    saved = bf.state_dict()
    next_expected = ([s.sample_id for s in bf.next().samples],)
    assert next_expected[0][0] == "s1"

    bf_resumed = PackedPreencodedStream(
        _InMemoryListStream(samples),
        token_budget=1000,
        latent_height=2,
        latent_width=2,
        packing_buffer_size=6,
        strategy="best_fit",
    )
    bf_resumed.load_state_dict(saved)
    assert [s.sample_id for s in bf_resumed.next().samples] == next_expected[0]


def test_158f_budget_cliff_eliminated_and_varlen_reaches_98_percent_fill() -> None:
    # 1) Homogeneous 158f (768x1344 -> 48x84 latent grid, T=47, audio=263, prompt=256..512):
    # Each 158f sample occupies 49,166..49,422 tokens.
    rng = random.Random(2026)
    rows_158f = [
        IndexRow(
            sample_id=f"clip158_{i:04d}",
            shard="shards/00000.tar",
            key=f"clip158_{i:04d}",
            has_audio=True,
            encoded_latents=47,
            audio_steps=263,
            prompt_tokens=rng.choice([256, 320, 384, 448, 512]),
        )
        for i in range(72)
    ]

    # Old 49,152 per-rank budget at SP=4 (196,608 total) hits the 4x158f cliff -> 3 clips (~75%):
    cliff_sim = simulate_index_packing(
        rows_158f,
        max_tokens_per_rank=49152,
        sp_size=4,
        stage="stage0p5",
        packing_buffer_size=128,
        max_samples_per_pack=32,
        strategy="best_fit",
    )
    assert 49166 <= cliff_sim["sample_tokens_min"] <= 49422
    assert 49166 <= cliff_sim["sample_tokens_max"] <= 49422
    assert cliff_sim["mean_samples_per_pack"] == pytest.approx(3.0, abs=0.05)
    assert cliff_sim["mean_budget_fill_ratio"] < 0.76

    # Cliff-free 50,176 per-rank budget at SP=4 (200,704 total) fits 4x158f -> ~98.3% fill!
    fixed_sim = simulate_index_packing(
        rows_158f,
        max_tokens_per_rank=50176,
        sp_size=4,
        stage="stage0p5",
        packing_buffer_size=128,
        max_samples_per_pack=32,
        strategy="best_fit",
    )
    assert fixed_sim["mean_samples_per_pack"] == pytest.approx(4.0, abs=0.05)
    assert fixed_sim["mean_budget_fill_ratio"] >= 0.98

    # 2) Variable-length AV mix (2..47 latents, 5f..158f) across 2,048 samples:
    latent_choices = [2, 7, 12, 17, 22, 27, 32, 37, 42, 47]
    varlen_rows = []
    for i in range(2048):
        t_lat = rng.choice(latent_choices)
        a_steps = audio_latents_for_video(latent_frames_to_pixel_frames(t_lat))
        varlen_rows.append(
            IndexRow(
                sample_id=f"var_{i:04d}",
                shard=f"shards/{i // 32:05d}.tar",
                key=f"var_{i:04d}",
                has_audio=True,
                encoded_latents=t_lat,
                audio_steps=a_steps,
                prompt_tokens=rng.randint(64, 512),
            )
        )

    old_ff_sim = simulate_index_packing(
        varlen_rows,
        max_tokens_per_rank=49152,
        sp_size=2,
        stage="stage0p5",
        packing_buffer_size=16,
        max_samples_per_pack=16,
        strategy="first_fit",
    )
    new_bf_sp2_sim = simulate_index_packing(
        varlen_rows,
        max_tokens_per_rank=50176,
        sp_size=2,
        stage="stage0p5",
        packing_buffer_size=128,
        max_samples_per_pack=32,
        strategy="best_fit",
    )
    new_bf_sp4_sim = simulate_index_packing(
        varlen_rows,
        max_tokens_per_rank=50176,
        sp_size=4,
        stage="stage0p5",
        packing_buffer_size=128,
        max_samples_per_pack=32,
        strategy="best_fit",
    )
    assert new_bf_sp2_sim["mean_budget_fill_ratio"] > old_ff_sim["mean_budget_fill_ratio"]
    assert new_bf_sp2_sim["mean_budget_fill_ratio"] >= 0.98
    assert new_bf_sp4_sim["mean_budget_fill_ratio"] >= 0.99


def test_large_local_cache_defaults_auto_sizing_and_persistent_zero_wait_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DEFAULT_MAX_CACHE_GB == 512.0
    assert DEFAULT_MAX_FREE_SPACE_FRACTION == 0.80
    assert DEFAULT_PREFETCH_SHARDS == 16
    assert DEFAULT_PREFETCH_WORKERS == 8
    assert DEFAULT_WARMUP_SHARDS == 4
    assert DEFAULT_MAX_CACHED_SHARDS == 64
    assert ShardTarCache is ShardArchiveCache
    assert ShardTarCache(tmp_path).max_cached_shards == 64

    origin = tmp_path / "remote_store"
    store = _CountingObjectStore(origin)

    # 1) Default S3 transport prefetcher uses 512 GiB cache, 16 prefetch shards, 8 workers:
    default_pf = build_prefetcher_from_transport(
        {"kind": "s3", "bucket": origin.name, "cache_dir": str(tmp_path / "c_default")},
        object_client=store,
    )
    assert default_pf is not None
    try:
        assert default_pf.max_cache_bytes == int(512.0 * (1024**3))
        assert default_pf.prefetch_shards == 16
        assert default_pf.num_workers == 8
    finally:
        default_pf.close()

    # 2) Auto cache sizing inspects shutil.disk_usage(cache_dir) + existing complete .tar bytes:
    disk_tuple = namedtuple("usage", ["total", "used", "free"])
    auto_cache_dir = tmp_path / "nvme_cache"
    shards_dir = auto_cache_dir / "shards_data" / "shards"
    shards_dir.mkdir(parents=True)
    (shards_dir / "00000.tar").write_bytes(b"a" * 4096)
    (shards_dir / ".00001.tar.999.part").write_bytes(b"x" * 99999)  # ignored incomplete .part

    fake_free = 800 * (1024**3)  # e.g. 800 GiB free local NVMe / tmpfs
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: disk_tuple(1000 * (1024**3), 200 * (1024**3), fake_free),
    )

    auto_pf = build_prefetcher_from_transport(
        {
            "kind": "s3",
            "bucket": origin.name,
            "cache_dir": str(auto_cache_dir),
            "max_cache_gb": "auto",
            "max_free_space_fraction": 0.80,
        },
        object_client=store,
    )
    assert auto_pf is not None
    try:
        expected_auto = int((fake_free + 4096) * 0.80)
        assert auto_pf.max_cache_bytes == expected_auto
        assert auto_pf.cached_shards == 1
        assert auto_pf.cached_bytes == 4096
    finally:
        auto_pf.close()

    # Also verify 1 GiB minimum clamp when free space is tiny and max_cache_gb <= 0 triggers auto:
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: disk_tuple(2048, 1024, 1024))
    clamped = resolve_max_cache_bytes(auto_cache_dir, max_cache_gb=0, existing_cached_bytes=4096)
    assert clamped == MIN_AUTO_CACHE_BYTES

    # 3) Persistent NVMe cache scan across restarts: sort by st_mtime, ignore *.part*,
    # evict oldest if over budget, and serve surviving shards with 0.00 ms wait & 0 downloads!
    persist_cache = tmp_path / "persistent_nvme"
    persist_shards = persist_cache / "shards_data" / "shards"
    persist_shards.mkdir(parents=True)
    base_ts = 1_700_000_000.0
    for idx in range(4):
        rel = f"shards/{idx:05d}.tar"
        payload = bytes([65 + idx]) * 1000
        (origin / rel).parent.mkdir(parents=True, exist_ok=True)
        (origin / rel).write_bytes(payload)
        cached_fp = persist_cache / "shards_data" / rel
        cached_fp.write_bytes(payload)
        os.utime(cached_fp, (base_ts + idx * 10, base_ts + idx * 10))

    # Add two incomplete .part artifacts that must be ignored:
    (persist_shards / "00004.tar.part").write_bytes(b"incomplete" * 500)
    (persist_shards / ".00005.tar.1234.part").write_bytes(b"incomplete" * 500)

    # Budget = 2500 bytes -> keeps newest two (00002.tar, 00003.tar = 2000B), evicts 00000 & 00001:
    restarted = ShardPrefetcher(
        store,
        cache_dir=persist_cache,
        max_cache_bytes=2500,
        prefetch_shards=4,
        num_workers=2,
    )
    try:
        assert restarted.evicted_shards == 2
        assert list(restarted._known_sizes.keys()) == ["shards/00002.tar", "shards/00003.tar"]
        assert restarted.cached_bytes == 2000
        assert not (persist_shards / "00000.tar").exists()
        assert not (persist_shards / "00001.tar").exists()

        downloads_before = len(store.downloads)
        p2, wait2 = restarted.resolve_shard_path("shards/00002.tar")
        p3, wait3 = restarted.resolve_shard_path("shards/00003.tar")
        assert p2.is_file() and p3.is_file()
        assert wait2 == 0.0
        assert wait3 == 0.0
        assert len(store.downloads) == downloads_before  # 100% cache hit, zero S3 traffic!
        st = restarted.stats()
        assert st["cache_hits"] == 2
        assert st["cache_misses"] == 0
        assert st["cached_bytes"] == 2000
    finally:
        restarted.close()


def test_stream_defaults_and_validator_contracts_for_packing_cache_and_speedup(
    tmp_path: Path,
) -> None:
    # 1) Packed example configs must validate with cliff-free budgets, best_fit,
    # pad_to_max_tokens=False, buffer=128, max_samples=32, and train.speedup=True:
    expected_budgets = {
        "stage0p5-varlen-inversecfg-audio-lora384-sp2.yaml": 50176,
        "stage1-varlen-df-inversecfg-audio-lora384-sp2.yaml": 50176,
        "stage1-varlen-sctf-inversecfg-audio-lora384-sp1.yaml": 50176,
        "stage1-varlen-ptf-inversecfg-audio-lora384-sp4.yaml": 50176,
        "stage1p5-varlen-rf-df-inversecfg-audio-lora384-sp2.yaml": 50176,
    }
    for fname, budget in expected_budgets.items():
        cfg = load_config(EXAMPLES_DIR / fname).values
        assert cfg["train"]["speedup"] is True
        contract = validate_config(cfg)
        assert contract.sequence_packing is not None
        assert contract.sequence_packing.strategy == "best_fit"
        assert contract.sequence_packing.pad_to_max_tokens is False
        assert contract.sequence_packing.packing_buffer_size == 128
        assert contract.sequence_packing.max_samples_per_pack == 32
        assert contract.sequence_packing.max_tokens_per_rank == budget

    # 2) Verify omitted packing & transport fields resolve to the new high-fill / large-cache
    # defaults, and test full train.speedup mapping validation + invalid rejection:
    base_cfg = yaml.safe_load(
        (EXAMPLES_DIR / "stage0p5-varlen-inversecfg-audio-lora384-sp2.yaml").read_text(
            encoding="utf-8"
        )
    )
    base_cfg["train"]["sequence_packing"] = {
        "enabled": True,
        "max_tokens_per_rank": 50176,
    }
    base_cfg["data"]["transport"] = {
        "kind": "s3",
        "bucket": tmp_path.name,
        "prefix": "wds/v1",
        "cache_dir": "cache/local-nvme",
        "max_cache_gb": "auto",
        "max_free_space_fraction": 0.85,
        "max_cached_shards": 64,
        "prefetch_shards": 16,
        "prefetch_workers": 8,
        "warmup_shards": 4,
    }
    base_cfg["train"]["speedup"] = {
        "enabled": True,
        "saved_attention_blocks": 16,
        "no_ac_blocks": [0, 1, 2, 3],
        "fused_block": True,
        "fused_swiglu": True,
        "fast_lora": True,
        "fast_a2a": True,
        "stage1_prefix_reuse": True,
        "foreach_adamw": True,
    }
    contract = validate_config(base_cfg)
    assert contract.sequence_packing is not None
    assert contract.sequence_packing.strategy == "best_fit"
    assert contract.sequence_packing.pad_to_max_tokens is False
    assert contract.sequence_packing.packing_buffer_size == 128
    assert contract.sequence_packing.max_samples_per_pack == 32

    # Invalid packing strategy:
    bad_strat = copy.deepcopy(base_cfg)
    bad_strat["train"]["sequence_packing"]["strategy"] = "greedy_random"
    with pytest.raises(ConfigurationError, match="strategy"):
        validate_config(bad_strat)

    # Invalid transport max_cache_gb and max_free_space_fraction:
    bad_gb = copy.deepcopy(base_cfg)
    bad_gb["data"]["transport"]["max_cache_gb"] = "unlimited"
    with pytest.raises(ConfigurationError, match="max_cache_gb"):
        validate_config(bad_gb)

    bad_frac = copy.deepcopy(base_cfg)
    bad_frac["data"]["transport"]["max_free_space_fraction"] = 0.99
    with pytest.raises(ConfigurationError, match="max_free_space_fraction"):
        validate_config(bad_frac)

    # Invalid speedup key & value type:
    bad_speedup_key = copy.deepcopy(base_cfg)
    bad_speedup_key["train"]["speedup"]["unknown_knob"] = True
    with pytest.raises(ConfigurationError, match=r"unknown train\.speedup\.unknown_knob"):
        validate_config(bad_speedup_key)

    bad_speedup_type = copy.deepcopy(base_cfg)
    bad_speedup_type["train"]["speedup"]["fast_lora"] = "yes"
    with pytest.raises(ConfigurationError, match="fast_lora"):
        validate_config(bad_speedup_type)

    # 3) Verify build_training_stream wires new defaults end-to-end on a tiny local dataset:
    wds_dir = tmp_path / "tiny_wds"
    tensors = {
        "prompt_embeds": torch.randn((8, 16), dtype=torch.bfloat16),
        "text_token_tags": torch.ones((8,), dtype=torch.long),
        "anchor_latents": torch.randn((24, 1, 4, 4), dtype=torch.bfloat16),
        "target_latents": torch.randn((24, 7, 4, 4), dtype=torch.bfloat16),
        "audio_latents": torch.randn((2, 32, 37), dtype=torch.bfloat16),
        "audio_valid_fraction": torch.ones((37,), dtype=torch.float32),
        "has_audio": torch.tensor([True]),
    }
    write_tar_shard(wds_dir / "shards" / "00000.tar", {"c0": (tensors, {"caption": "c0"})})
    rows = [
        IndexRow(
            sample_id="c0",
            shard="shards/00000.tar",
            key="c0",
            has_audio=True,
            encoded_latents=7,
            audio_steps=37,
            prompt_tokens=8,
        )
    ]
    write_index(wds_dir / "index.train.jsonl.gz", rows)
    write_index(wds_dir / "index.test.jsonl.gz", rows)
    (wds_dir / "encoder-contract.json").write_text(
        json.dumps(
            build_encoder_contract(
                pixel_frames=22,
                encoded_latents=7,
                height=64,
                width=64,
                variable_length=True,
            )
        ),
        encoding="utf-8",
    )
    local_data_cfg = {
        "transport": {"kind": "local", "root": str(wds_dir)},
        "index_root": str(wds_dir),
        "train_index": "index.train.jsonl.gz",
        "test_index": "index.test.jsonl.gz",
        "encoder_contract_path": str(wds_dir / "encoder-contract.json"),
        "variable_length": True,
        "pixel_frames": 22,
        "encoded_latents": 7,
        "height": 64,
        "width": 64,
        "latent_channels": 24,
        "latent_height": 4,
        "latent_width": 4,
    }
    raw_stream = PreencodedStream(local_data_cfg, split="train")
    assert raw_stream.archive.max_cached_shards == 64
    raw_stream.close()

    packed_stream = build_training_stream(
        local_data_cfg,
        packing_cfg={"enabled": True, "max_tokens_per_rank": 512},
        sp_size=1,
        stage="stage0p5",
    )
    assert isinstance(packed_stream, PackedPreencodedStream)
    assert packed_stream.strategy == "best_fit"
    assert packed_stream.pad_to_max_tokens is False
    assert packed_stream.packing_buffer_size == 128
    assert packed_stream.max_samples_per_pack == 32
    packed_stream.close()
