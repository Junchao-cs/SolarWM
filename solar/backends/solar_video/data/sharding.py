"""Torch-free cross-source WebDataset ``.tar`` sharding planner, repacker, and auditor.

Formal training WebDataset shards MUST NOT map one long-video source batch (``batch-*`` /
``source_group``) to a single ``.tar`` archive. All ``(source_group, clip_id)`` items must first
be globally dispersed via deterministic SHA-256 hash bucketing or seeded global shuffle before
cutting fixed-size (256-512 MiB) ``.tar`` shards so every shard mixes diverse source videos.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import tarfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from solar.errors import DataContractError

from .archive import read_tar_shard
from .index import IndexRow, write_index

MIN_FORMAL_SHARD_MB = 256
MAX_FORMAL_SHARD_MB = 512
DEFAULT_TARGET_SHARD_MB = 384
SUPPORTED_DISPERSION_MODES = frozenset({"hash_bucket", "global_shuffle"})


@dataclass(frozen=True)
class ShardCandidate:
    """Metadata descriptor for one clip prior to cross-source ``.tar`` shard assignment."""

    sample_id: str
    source_group: str
    clip_id: str
    estimated_bytes: int
    payload_ref: Any = None


def infer_source_group(sample_id: str, *, explicit_group: str | None = None) -> str:
    """Extract canonical source-video group from explicit metadata or ``sample_id`` prefix."""
    if explicit_group is not None and str(explicit_group).strip():
        return str(explicit_group).strip()
    sid = str(sample_id).strip()
    for sep in ("/", "__", ":"):
        if sep in sid:
            head = sid.split(sep, 1)[0].strip()
            if head:
                return head
    if "-" in sid:
        parts = sid.split("-")
        if len(parts) >= 3 and parts[0] == "batch":
            return f"{parts[0]}-{parts[1]}"
    return sid


def plan_cross_source_shards(
    candidates: Sequence[ShardCandidate],
    *,
    target_shard_bytes: int = DEFAULT_TARGET_SHARD_MB * 1024 * 1024,
    mode: str = "hash_bucket",
    num_buckets: int | None = None,
    seed: int = 42,
) -> list[list[ShardCandidate]]:
    """Disperse ``(source_group, clip_id)`` globally and cut fixed-byte ``.tar`` shard plans."""
    if not candidates:
        return []
    target_bytes = int(target_shard_bytes)
    if target_bytes < 1:
        raise ValueError(f"target_shard_bytes must be >= 1, got {target_shard_bytes!r}")
    norm_mode = str(mode).strip().lower()
    if norm_mode not in SUPPORTED_DISPERSION_MODES:
        raise ValueError(
            f"unsupported dispersion mode {mode!r}; expected one of "
            f"{sorted(SUPPORTED_DISPERSION_MODES)}"
        )

    canonical = sorted(
        candidates,
        key=lambda c: (str(c.source_group), str(c.clip_id), str(c.sample_id)),
    )
    total_bytes = sum(max(1, int(c.estimated_bytes)) for c in canonical)

    if norm_mode == "global_shuffle":
        ordered = list(canonical)
        random.Random(int(seed)).shuffle(ordered)
    else:
        bucket_count = (
            max(1, int(num_buckets))
            if num_buckets is not None
            else max(1, round(total_bytes / target_bytes))
        )
        if num_buckets is None and len(canonical) >= 8 and bucket_count < 4:
            bucket_count = min(len(canonical), 8)
        buckets: list[list[ShardCandidate]] = [[] for _ in range(bucket_count)]
        for item in canonical:
            token = f"{int(seed)}:{item.source_group}/{item.clip_id}:{item.sample_id}".encode()
            digest = int.from_bytes(hashlib.sha256(token).digest()[:8], "big")
            buckets[digest % bucket_count].append(item)
        bucket_order = list(range(bucket_count))
        random.Random(int(seed) + 104729).shuffle(bucket_order)
        ordered = []
        for b_idx in bucket_order:
            b_items = buckets[b_idx]
            random.Random(int(seed) + 7919 * b_idx + 31).shuffle(b_items)
            ordered.extend(b_items)

    shards: list[list[ShardCandidate]] = []
    cur_shard: list[ShardCandidate] = []
    cur_bytes = 0
    for item in ordered:
        item_bytes = max(1, int(item.estimated_bytes))
        if cur_shard and cur_bytes + item_bytes > target_bytes:
            shards.append(cur_shard)
            cur_shard = []
            cur_bytes = 0
        cur_shard.append(item)
        cur_bytes += item_bytes
    if cur_shard:
        shards.append(cur_shard)
    return shards


def audit_shard_source_diversity(
    shard_source_pairs: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Audit per-shard source-video diversity to detect forbidden single-batch ``.tar`` packing."""
    by_shard: dict[str, list[str]] = defaultdict(list)
    all_sources: set[str] = set()
    for shard, source_group in shard_source_pairs:
        src = str(source_group)
        by_shard[str(shard)].append(src)
        all_sources.add(src)

    if not by_shard:
        return {
            "num_shards": 0,
            "total_samples": 0,
            "total_unique_sources": 0,
            "mean_unique_sources_per_shard": 0.0,
            "min_unique_sources_per_shard": 0,
            "max_dominant_source_fraction": 0.0,
            "single_source_multi_item_shards": 0,
        }

    unique_counts: list[int] = []
    dominant_fracs: list[float] = []
    single_source_multi = 0
    for sources in by_shard.values():
        counts = Counter(sources)
        n_unique = len(counts)
        unique_counts.append(n_unique)
        dom = max(counts.values()) / float(len(sources))
        dominant_fracs.append(dom)
        if len(sources) > 1 and n_unique == 1:
            single_source_multi += 1

    return {
        "num_shards": len(by_shard),
        "total_samples": sum(len(v) for v in by_shard.values()),
        "total_unique_sources": len(all_sources),
        "mean_unique_sources_per_shard": round(sum(unique_counts) / len(unique_counts), 3),
        "min_unique_sources_per_shard": min(unique_counts),
        "max_dominant_source_fraction": round(max(dominant_fracs), 4),
        "single_source_multi_item_shards": single_source_multi,
    }


def repack_tar_shards_cross_source(
    input_shards: Sequence[str | Path],
    output_root: str | Path,
    *,
    target_shard_bytes: int = DEFAULT_TARGET_SHARD_MB * 1024 * 1024,
    mode: str = "hash_bucket",
    seed: int = 42,
    split: str = "train",
    shard_prefix: str = "shards/train",
) -> dict[str, Any]:
    """Repack source-grouped ``.tar`` archives into cross-source dispersed fixed-size shards."""
    out_dir = Path(output_root)
    candidates: list[ShardCandidate] = []
    for raw_p in input_shards:
        sp = Path(raw_p)
        entries = read_tar_shard(sp)
        fallback_group = sp.stem
        for key, members in entries.items():
            meta: Mapping[str, Any] = {}
            if "json" in members:
                parsed = json.loads(members["json"].decode("utf-8"))
                if isinstance(parsed, dict):
                    meta = parsed
            sample_id = str(meta.get("sample_id", key))
            src_group = infer_source_group(
                sample_id,
                explicit_group=(
                    str(meta["source_group"])
                    if meta.get("source_group") is not None
                    else (str(meta["batch"]) if meta.get("batch") is not None else fallback_group)
                ),
            )
            clip_id = str(meta.get("clip_id", key))
            nbytes = sum(len(b) for b in members.values())
            candidates.append(
                ShardCandidate(
                    sample_id=sample_id,
                    source_group=src_group,
                    clip_id=clip_id,
                    estimated_bytes=max(1, nbytes),
                    payload_ref=(sp, key),
                )
            )

    if not candidates:
        raise DataContractError("repack_tar_shards_cross_source found zero input samples")

    planned = plan_cross_source_shards(
        candidates,
        target_shard_bytes=target_shard_bytes,
        mode=mode,
        seed=seed,
    )

    loaded_cache: dict[Path, dict[str, dict[str, bytes]]] = {}
    index_rows: list[IndexRow] = []
    audit_pairs: list[tuple[str, str]] = []
    clean_pfx = shard_prefix.strip("/")

    for shard_idx, group in enumerate(planned):
        rel_shard = f"{clean_pfx}/{shard_idx:06d}.tar"
        dst_tar = out_dir / rel_shard
        dst_tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dst_tar, mode="w") as archive:
            for cand in group:
                src_tar, src_key = cand.payload_ref
                if src_tar not in loaded_cache:
                    loaded_cache[src_tar] = read_tar_shard(src_tar)
                raw_members = dict(loaded_cache[src_tar][src_key])
                meta_dict: dict[str, Any] = {}
                if "json" in raw_members:
                    parsed = json.loads(raw_members["json"].decode("utf-8"))
                    if isinstance(parsed, dict):
                        meta_dict.update(parsed)
                meta_dict.setdefault("sample_id", cand.sample_id)
                meta_dict["source_group"] = cand.source_group
                raw_members["json"] = json.dumps(meta_dict, sort_keys=True).encode("utf-8")

                out_key = cand.sample_id.replace("/", "__")
                for ext in sorted(raw_members):
                    payload = raw_members[ext]
                    info = tarfile.TarInfo(name=f"{out_key}.{ext}")
                    info.size = len(payload)
                    archive.addfile(info, io.BytesIO(payload))

                index_rows.append(
                    IndexRow(
                        sample_id=cand.sample_id,
                        shard=rel_shard,
                        key=out_key,
                        source_group=cand.source_group,
                        has_audio=bool(meta_dict.get("has_audio", False)),
                        domain=str(meta_dict.get("domain", "default")),
                        encoded_latents=(
                            int(meta_dict["encoded_latents"])
                            if "encoded_latents" in meta_dict
                            else None
                        ),
                        audio_steps=(
                            int(meta_dict["audio_steps"]) if "audio_steps" in meta_dict else None
                        ),
                        prompt_tokens=(
                            int(meta_dict["prompt_tokens"])
                            if "prompt_tokens" in meta_dict
                            else None
                        ),
                    )
                )
                audit_pairs.append((rel_shard, cand.source_group))

    index_file = out_dir / f"index.{split}.jsonl.gz"
    write_index(index_file, index_rows)
    diversity = audit_shard_source_diversity(audit_pairs)
    return {
        "output_root": str(out_dir),
        "index_path": str(index_file),
        "shards_written": len(planned),
        "samples_written": len(index_rows),
        "diversity": diversity,
    }


__all__ = [
    "DEFAULT_TARGET_SHARD_MB",
    "MAX_FORMAL_SHARD_MB",
    "MIN_FORMAL_SHARD_MB",
    "SUPPORTED_DISPERSION_MODES",
    "ShardCandidate",
    "audit_shard_source_diversity",
    "infer_source_group",
    "plan_cross_source_shards",
    "repack_tar_shards_cross_source",
]
