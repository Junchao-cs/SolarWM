"""JSONL / JSONL.GZ dataset index reader and inventory statistics."""

from __future__ import annotations

import gzip
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from solar.errors import DataContractError


@dataclass(frozen=True)
class IndexRow:
    """Canonical index entry pointing to one sample inside a WebDataset tar shard."""

    sample_id: str
    shard: str
    key: str
    has_audio: bool = True
    domain: str = "default"
    encoded_latents: int | None = None
    audio_steps: int | None = None
    prompt_tokens: int | None = None
    source_group: str | None = None
    # Assigned when combining indexes. A standalone index is resolution-agnostic.
    resolution: int = 0


def resolve_index_path(index_root: str | Path, index_name: str | Path) -> Path:
    candidate = Path(index_name)
    if candidate.is_file():
        return candidate
    joined = Path(index_root) / candidate
    if joined.is_file():
        return joined
    raise DataContractError(f"dataset index file does not exist: {joined}")


def read_index(path: str | Path) -> list[IndexRow]:
    """Read a `.jsonl` or `.jsonl.gz` shard index."""

    resolved = Path(path)
    if not resolved.is_file():
        raise DataContractError(f"index file not found: {resolved}")
    opener = gzip.open if resolved.name.endswith(".gz") else open
    rows: list[IndexRow] = []
    with opener(resolved, "rt", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                item = json.loads(text)
            except json.JSONDecodeError as exc:
                raise DataContractError(f"invalid JSON at {resolved}:{line_no}") from exc
            if not isinstance(item, dict):
                raise DataContractError(f"index row at {resolved}:{line_no} must be an object")
            sample_id = str(item.get("sample_id") or item.get("key") or "").strip()
            shard = str(item.get("shard") or "").strip()
            key = str(item.get("key") or sample_id).strip()
            if not sample_id or not shard:
                raise DataContractError(
                    f"index row at {resolved}:{line_no} requires 'sample_id' and 'shard'"
                )
            if Path(shard).is_absolute() or ".." in Path(shard).parts:
                raise DataContractError(f"index row shard {shard!r} must be a safe relative path")
            enc_lat = (
                int(item["encoded_latents"]) if item.get("encoded_latents") is not None else None
            )
            aud_steps = int(item["audio_steps"]) if item.get("audio_steps") is not None else None
            prm_toks = int(item["prompt_tokens"]) if item.get("prompt_tokens") is not None else None
            rows.append(
                IndexRow(
                    sample_id=sample_id,
                    shard=shard,
                    key=key,
                    has_audio=bool(item.get("has_audio", True)),
                    domain=str(item.get("domain", "default")),
                    encoded_latents=enc_lat,
                    audio_steps=aud_steps,
                    prompt_tokens=prm_toks,
                    source_group=str(
                        item.get("source_group") or item.get("source_id") or ""
                    ).strip()
                    or None,
                )
            )
    if not rows:
        raise DataContractError(f"dataset index is empty: {resolved}")
    return rows


def write_index(path: str | Path, rows: Sequence[IndexRow]) -> None:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if resolved.name.endswith(".gz") else open
    with opener(resolved, "wt", encoding="utf-8") as handle:
        for row in rows:
            payload: dict[str, Any] = {
                "sample_id": row.sample_id,
                "shard": row.shard,
                "key": row.key,
                "has_audio": row.has_audio,
                "domain": row.domain,
            }
            if row.source_group is not None:
                payload["source_group"] = row.source_group
            if row.encoded_latents is not None:
                payload["encoded_latents"] = int(row.encoded_latents)
            if row.audio_steps is not None:
                payload["audio_steps"] = int(row.audio_steps)
            if row.prompt_tokens is not None:
                payload["prompt_tokens"] = int(row.prompt_tokens)
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


def inventory(rows: Sequence[IndexRow]) -> dict[str, Any]:
    shards = {row.shard for row in rows}
    domains = Counter(row.domain for row in rows)
    audio_count = sum(1 for row in rows if row.has_audio)
    summary: dict[str, Any] = {
        "samples": len(rows),
        "shards": len(shards),
        "audio_samples": audio_count,
        "domains": dict(sorted(domains.items())),
    }
    lat_counts = Counter(row.encoded_latents for row in rows if row.encoded_latents is not None)
    if lat_counts:
        summary["encoded_latents_histogram"] = {str(k): lat_counts[k] for k in sorted(lat_counts)}
    return summary


__all__ = ["IndexRow", "inventory", "read_index", "resolve_index_path", "write_index"]
