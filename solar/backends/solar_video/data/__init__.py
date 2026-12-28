"""Data contracts, index inspection, and packed WebDataset streams."""

from __future__ import annotations

from .archive import ShardArchiveCache, read_tar_shard, write_tar_shard
from .contracts import (
    PreencodedSample,
    build_encoder_contract,
    parse_sample_tensors,
    sample_audio_steps,
    sample_latent_frames,
)
from .index import IndexRow, inventory, read_index, resolve_index_path, write_index
from .packing import (
    PackedPreencodedStream,
    PackedSampleBatch,
    compute_sample_bidirectional_tokens,
    compute_sample_causal_tokens,
    simulate_index_packing,
)
from .sampling import (
    DEFAULT_ACTIVE_SHARD_WINDOW,
    SUPPORTED_SHUFFLE_MODES,
    CanonicalSampler,
    ReaderIdentity,
    ShardWindowSampler,
)
from .sharding import (
    DEFAULT_TARGET_SHARD_MB,
    MAX_FORMAL_SHARD_MB,
    MIN_FORMAL_SHARD_MB,
    ShardCandidate,
    audit_shard_source_diversity,
    infer_source_group,
    plan_cross_source_shards,
    repack_tar_shards_cross_source,
)
from .stream import MultiDomainPreencodedStream, PreencodedStream, build_training_stream

__all__ = [
    "DEFAULT_ACTIVE_SHARD_WINDOW",
    "DEFAULT_TARGET_SHARD_MB",
    "MAX_FORMAL_SHARD_MB",
    "MIN_FORMAL_SHARD_MB",
    "SUPPORTED_SHUFFLE_MODES",
    "CanonicalSampler",
    "IndexRow",
    "MultiDomainPreencodedStream",
    "PackedPreencodedStream",
    "PackedSampleBatch",
    "PreencodedSample",
    "PreencodedStream",
    "ReaderIdentity",
    "ShardArchiveCache",
    "ShardCandidate",
    "ShardWindowSampler",
    "audit_shard_source_diversity",
    "build_encoder_contract",
    "build_training_stream",
    "compute_sample_bidirectional_tokens",
    "compute_sample_causal_tokens",
    "infer_source_group",
    "inventory",
    "parse_sample_tensors",
    "plan_cross_source_shards",
    "read_index",
    "read_tar_shard",
    "repack_tar_shards_cross_source",
    "resolve_index_path",
    "sample_audio_steps",
    "sample_latent_frames",
    "simulate_index_packing",
    "write_index",
    "write_tar_shard",
]
