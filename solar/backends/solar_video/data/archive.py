"""Safe WebDataset tar archive reader and writer for preencoded samples."""

from __future__ import annotations

import io
import json
import tarfile
from collections import OrderedDict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from solar.errors import DataContractError

DEFAULT_MAX_CACHED_SHARDS = 64


def _validate_member_name(name: str) -> str:
    cleaned = name.lstrip("./")
    if not cleaned or cleaned.startswith("/") or ".." in Path(cleaned).parts:
        raise DataContractError(f"unsafe tar archive member path: {name!r}")
    return cleaned


def read_tar_shard(shard_path: str | Path) -> dict[str, dict[str, bytes]]:
    """Read a WebDataset `.tar` shard into ``{sample_key: {extension: raw_bytes}}``."""

    resolved = Path(shard_path)
    if not resolved.is_file():
        raise DataContractError(f"WebDataset shard not found: {resolved}")
    grouped: dict[str, dict[str, bytes]] = {}
    with tarfile.open(resolved, mode="r:*") as archive:
        for member in archive.getmembers():
            if member.issym() or member.islnk():
                raise DataContractError(
                    f"symlinks are forbidden in shard {resolved}: {member.name}"
                )
            if not member.isfile():
                continue
            rel = _validate_member_name(member.name)
            base = Path(rel).name
            if "." not in base:
                continue
            key, ext = base.split(".", 1)
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            grouped.setdefault(key, {})[ext] = extracted.read()
    return grouped


def decode_member_payload(
    members: Mapping[str, bytes],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Decode `.safetensors` / `.npz` tensors and optional `.json` metadata."""

    tensors: dict[str, Any] = {}
    meta: dict[str, Any] = {}

    if "json" in members:
        parsed = json.loads(members["json"].decode("utf-8"))
        if isinstance(parsed, dict):
            meta.update(parsed)

    if "safetensors" in members:
        from safetensors.torch import load

        tensors.update(load(members["safetensors"]))
    elif "npz" in members:
        import torch

        with np.load(io.BytesIO(members["npz"]), allow_pickle=False) as npz:
            for k in npz.files:
                tensors[k] = torch.from_numpy(npz[k])
    elif "pt" in members:
        import torch

        loaded = torch.load(io.BytesIO(members["pt"]), map_location="cpu", weights_only=True)
        if not isinstance(loaded, Mapping):
            raise DataContractError(".pt shard member must contain a tensor mapping")
        tensors.update(loaded)
    else:
        raise DataContractError(
            f"shard entry lacks supported tensor payload (.safetensors/.npz/.pt): {sorted(members)}"
        )

    return tensors, meta


class ShardArchiveCache:
    """Bounded LRU cache over parsed WebDataset `.tar` files."""

    def __init__(
        self,
        root: str | Path,
        *,
        max_cached_shards: int = DEFAULT_MAX_CACHED_SHARDS,
        shard_resolver: Callable[[str], tuple[Path, float]] | None = None,
    ) -> None:
        self.root = Path(root)
        self.max_cached_shards = max(1, int(max_cached_shards))
        self._shard_resolver = shard_resolver
        self._pending_wait_s = 0.0
        self.shard_loads = 0
        self.released_shards = 0
        self._cache: OrderedDict[str, dict[str, dict[str, bytes]]] = OrderedDict()

    def get_member(self, relative_shard: str, key: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if relative_shard not in self._cache:
            if self._shard_resolver is not None:
                shard_file, waited = self._shard_resolver(relative_shard)
                self._pending_wait_s += float(waited)
            else:
                shard_file = self.root / relative_shard
            self._cache[relative_shard] = read_tar_shard(shard_file)
            self.shard_loads += 1
            while len(self._cache) > self.max_cached_shards:
                self._cache.popitem(last=False)
        self._cache.move_to_end(relative_shard)
        shard_entries = self._cache[relative_shard]
        if key not in shard_entries:
            raise DataContractError(f"sample key {key!r} missing from shard {relative_shard!r}")
        return decode_member_payload(shard_entries[key])

    def release_shard(self, relative_shard: str) -> bool:
        """Immediately release an exhausted shard from the in-memory archive cache."""
        if self._cache.pop(relative_shard, None) is not None:
            self.released_shards += 1
            return True
        return False

    def consume_wait_time(self) -> float:
        waited = self._pending_wait_s
        self._pending_wait_s = 0.0
        return waited

    def clear(self) -> None:
        self._cache.clear()


ShardTarCache = ShardArchiveCache


def write_tar_shard(
    shard_path: str | Path,
    samples: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> None:
    """Write ``{key: (tensors_dict, metadata_dict)}`` as a `.safetensors` + `.json` tar shard."""

    from safetensors.torch import save

    resolved = Path(shard_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(resolved, mode="w") as archive:
        for key, (tensors, meta) in samples.items():
            st_bytes = save(dict(tensors))
            st_info = tarfile.TarInfo(name=f"{key}.safetensors")
            st_info.size = len(st_bytes)
            archive.addfile(st_info, io.BytesIO(st_bytes))

            json_bytes = json.dumps(dict(meta), sort_keys=True).encode("utf-8")
            js_info = tarfile.TarInfo(name=f"{key}.json")
            js_info.size = len(json_bytes)
            archive.addfile(js_info, io.BytesIO(json_bytes))


__all__ = [
    "DEFAULT_MAX_CACHED_SHARDS",
    "ShardArchiveCache",
    "ShardTarCache",
    "decode_member_payload",
    "read_tar_shard",
    "write_tar_shard",
]
