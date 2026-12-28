"""Torch-free object-storage shard resolver and cursor-driven lookahead prefetcher."""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

from solar.errors import DataContractError

DEFAULT_MAX_CACHE_GB = 512.0
DEFAULT_MAX_FREE_SPACE_FRACTION = 0.80
MIN_AUTO_CACHE_BYTES = 1024**3
DEFAULT_PREFETCH_SHARDS = 16
DEFAULT_PREFETCH_WORKERS = 8
DEFAULT_WARMUP_SHARDS = 4


class ObjectStoreClient(Protocol):
    """Minimal protocol for downloading one object key into a local file path."""

    def download_to_path(self, key: str, destination: Path) -> int: ...


class S3ObjectStoreClient:
    """Thread-local S3-compatible client configured strictly via standard environment variables."""

    def __init__(
        self,
        bucket: str,
        *,
        endpoint_url: str | None = None,
        region_name: str | None = None,
    ) -> None:
        self.bucket = str(bucket).strip()
        if not self.bucket:
            raise DataContractError("S3 transport requires a non-empty bucket name")
        self.endpoint_url = (
            endpoint_url
            or os.environ.get("SOLAR_VIDEO_S3_ENDPOINT")
            or os.environ.get("AWS_ENDPOINT_URL")
            or None
        )
        self.region_name = (
            region_name
            or os.environ.get("SOLAR_VIDEO_S3_REGION")
            or os.environ.get("AWS_DEFAULT_REGION")
            or "auto"
        )
        self._local = threading.local()

    def _client(self) -> Any:
        client = getattr(self._local, "client", None)
        if client is None:
            import boto3

            kwargs: dict[str, Any] = {"region_name": self.region_name}
            if self.endpoint_url:
                kwargs["endpoint_url"] = self.endpoint_url
            client = boto3.client("s3", **kwargs)
            self._local.client = client
        return client

    def download_to_path(self, key: str, destination: Path) -> int:
        client = self._client()
        resp = client.get_object(Bucket=self.bucket, Key=key.lstrip("/"))
        body = resp["Body"]
        total = 0
        with destination.open("wb") as handle:
            while True:
                chunk = body.read(8 * 1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                total += len(chunk)
        return total


@contextlib.contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except ImportError:
            pass
        try:
            yield
        finally:
            with contextlib.suppress(Exception):
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _validate_relative_key(relative_key: str) -> str:
    cleaned = str(relative_key).strip().lstrip("./")
    if not cleaned or cleaned.startswith("/") or ".." in Path(cleaned).parts:
        raise DataContractError(f"unsafe relative transport key: {relative_key!r}")
    return cleaned


def _is_complete_tar_file(fp: Path) -> bool:
    if fp.name.startswith(".") or ".part" in fp.name or not fp.name.endswith(".tar"):
        return False
    try:
        return not fp.is_symlink() and fp.is_file()
    except OSError:
        return False


def _scan_existing_tar_files(
    cache_dir: Path,
    shards_root: Path,
) -> list[tuple[float, int, str, Path]]:
    """Scan complete ``*.tar`` files in ``cache_dir`` sorted oldest-first by ``st_mtime``."""

    entries: list[tuple[float, int, str, Path]] = []
    seen: set[str] = set()

    if shards_root.is_dir():
        for fp in shards_root.rglob("*"):
            if not _is_complete_tar_file(fp):
                continue
            try:
                st = fp.stat()
            except OSError:
                continue
            if st.st_size <= 0:
                continue
            rel = fp.relative_to(shards_root).as_posix()
            seen.add(rel)
            entries.append((float(st.st_mtime), int(st.st_size), rel, fp))

    if cache_dir.is_dir():
        reserved = {"shards_data", "_meta", ".locks"}
        for fp in cache_dir.rglob("*.tar"):
            try:
                rel_to_cache = fp.relative_to(cache_dir)
            except ValueError:
                continue
            if not rel_to_cache.parts or rel_to_cache.parts[0] in reserved:
                continue
            if not _is_complete_tar_file(fp):
                continue
            try:
                st = fp.stat()
            except OSError:
                continue
            if st.st_size <= 0:
                continue
            rel = rel_to_cache.as_posix()
            if rel in seen:
                continue
            seen.add(rel)
            entries.append((float(st.st_mtime), int(st.st_size), rel, fp))

    entries.sort(key=lambda item: (item[0], item[2]))
    return entries


def resolve_max_cache_bytes(
    cache_dir: str | Path,
    *,
    max_cache_bytes: int | None = None,
    max_cache_gb: float | str | None = None,
    max_free_space_fraction: float = DEFAULT_MAX_FREE_SPACE_FRACTION,
    existing_cached_bytes: int = 0,
) -> int | None:
    """Resolve explicit GiB or dynamic disk-usage ``auto`` shard cache byte budget."""

    frac = float(max_free_space_fraction)
    if not (0.0 < frac <= 0.98):
        raise DataContractError(
            f"max_free_space_fraction must lie in (0.0, 0.98], got {max_free_space_fraction!r}"
        )
    if max_cache_bytes is not None and int(max_cache_bytes) > 0:
        return int(max_cache_bytes)
    if max_cache_gb is None:
        return None
    if isinstance(max_cache_gb, bool):
        raise DataContractError("max_cache_gb must be a positive number or 'auto', not bool")
    if isinstance(max_cache_gb, str):
        if max_cache_gb.strip().lower() != "auto":
            raise DataContractError(
                f"max_cache_gb must be a positive number or 'auto', got {max_cache_gb!r}"
            )
        use_auto = True
    else:
        use_auto = float(max_cache_gb) <= 0.0

    if use_auto:
        root = Path(cache_dir)
        root.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(root)
        budget = int((int(usage.free) + max(0, int(existing_cached_bytes))) * frac)
        return max(MIN_AUTO_CACHE_BYTES, budget)
    return int(float(max_cache_gb) * (1024**3))


class ShardPrefetcher:
    """Asynchronous lookahead shard downloader with atomic local caching and LRU eviction."""

    def __init__(
        self,
        client: ObjectStoreClient,
        *,
        cache_dir: str | Path,
        prefix: str = "",
        max_cache_bytes: int | None = None,
        max_cache_gb: float | str | None = None,
        max_free_space_fraction: float = DEFAULT_MAX_FREE_SPACE_FRACTION,
        prefetch_shards: int = DEFAULT_PREFETCH_SHARDS,
        num_workers: int = DEFAULT_PREFETCH_WORKERS,
    ) -> None:
        self.client = client
        self.cache_dir = Path(cache_dir)
        self.shards_root = self.cache_dir / "shards_data"
        self.meta_root = self.cache_dir / "_meta"
        self.locks_root = self.cache_dir / ".locks"
        self.shards_root.mkdir(parents=True, exist_ok=True)
        self.meta_root.mkdir(parents=True, exist_ok=True)
        self.locks_root.mkdir(parents=True, exist_ok=True)

        self.prefix = str(prefix).strip().strip("/")
        existing_entries = _scan_existing_tar_files(self.cache_dir, self.shards_root)
        existing_bytes = sum(size for _mtime, size, _rel, _fp in existing_entries)

        self.max_free_space_fraction = float(max_free_space_fraction)
        self.max_cache_bytes = resolve_max_cache_bytes(
            self.cache_dir,
            max_cache_bytes=max_cache_bytes,
            max_cache_gb=max_cache_gb,
            max_free_space_fraction=self.max_free_space_fraction,
            existing_cached_bytes=existing_bytes,
        )
        self.prefetch_shards = max(0, int(prefetch_shards))
        self.num_workers = max(1, int(num_workers))

        self._lock = threading.RLock()
        self._in_flight: dict[str, Future[Path]] = {}
        self._protected: set[str] = set()
        self._last_resolved: str | None = None
        self._known_sizes: OrderedDict[str, int] = OrderedDict()
        self._known_paths: dict[str, Path] = {}
        for _mtime, size, rel, fp in existing_entries:
            self._known_sizes[rel] = size
            self._known_paths[rel] = fp

        self._closed = False
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=self.num_workers, thread_name_prefix="os-shard-prefetch")
            if self.prefetch_shards > 0 or self.num_workers > 0
            else None
        )

        self.cache_hits = 0
        self.in_flight_hits = 0
        self.cache_misses = 0
        self.prefetched_shards = 0
        self.bytes_downloaded = 0
        self.evicted_shards = 0
        self.consumed_shards = 0
        self.wait_time_s = 0.0

        self._evict_if_needed()

    @property
    def cached_bytes(self) -> int:
        with self._lock:
            return sum(self._known_sizes.values())

    @property
    def cached_shards(self) -> int:
        with self._lock:
            return len(self._known_sizes)

    def _remote_key(self, relative_key: str) -> str:
        rel = _validate_relative_key(relative_key)
        return f"{self.prefix}/{rel}" if self.prefix else rel

    def _local_shard_path(self, relative_shard: str) -> Path:
        rel = _validate_relative_key(relative_shard)
        return self.shards_root / rel

    def _lock_path_for(self, namespace: str, relative_key: str) -> Path:
        digest = hashlib.sha1(f"{namespace}:{relative_key}".encode()).hexdigest()[:20]
        return self.locks_root / f"{namespace}-{digest}.lock"

    def _register_shard_file(self, rel: str, path: Path) -> None:
        try:
            size = int(path.stat().st_size)
        except OSError:
            return
        if size <= 0:
            return
        with self._lock:
            self._known_sizes[rel] = size
            self._known_paths[rel] = path
            self._known_sizes.move_to_end(rel)
            # Readers may discover a completed file before its download worker returns.
            # Publish registration and LRU eviction under the same reentrant lock.
            self._evict_if_needed(keep=rel)

    def _find_cached_shard_path(self, rel: str) -> Path | None:
        with self._lock:
            known_path = self._known_paths.get(rel)
        if known_path is not None:
            try:
                if ".part" not in known_path.name and known_path.is_file():
                    size = int(known_path.stat().st_size)
                    if size > 0:
                        with self._lock:
                            if self._known_paths.get(rel) != known_path:
                                return None
                            if self._known_sizes[rel] != size:
                                self._known_sizes[rel] = size
                                self._evict_if_needed(keep=rel)
                        return known_path
            except OSError:
                pass
            with self._lock:
                self._known_sizes.pop(rel, None)
                self._known_paths.pop(rel, None)

        primary = self.shards_root / rel
        if ".part" not in primary.name:
            try:
                if primary.is_file() and primary.stat().st_size > 0:
                    self._register_shard_file(rel, primary)
                    return primary
            except OSError:
                pass

        rel_parts = Path(rel).parts
        if rel_parts and rel_parts[0] not in {"shards_data", "_meta", ".locks"}:
            direct = self.cache_dir / rel
            if ".part" not in direct.name:
                try:
                    if direct.is_file() and direct.stat().st_size > 0:
                        self._register_shard_file(rel, direct)
                        return direct
                except OSError:
                    pass
        return None

    def is_cached(self, relative_shard: str) -> bool:
        rel = _validate_relative_key(relative_shard)
        return self._find_cached_shard_path(rel) is not None

    def _download_atomic(self, *, remote_key: str, dst: Path, lock_path: Path) -> tuple[Path, bool]:
        """Download ``remote_key`` to ``dst`` atomically under cross-process lock."""
        if dst.is_file() and dst.stat().st_size > 0:
            return dst, False
        with _file_lock(lock_path):
            if dst.is_file() and dst.stat().st_size > 0:
                return dst, False
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.part")
            try:
                nbytes = self.client.download_to_path(remote_key, tmp)
                if nbytes <= 0 or not tmp.is_file():
                    raise DataContractError(f"downloaded empty shard payload for {remote_key!r}")
                os.replace(tmp, dst)
            finally:
                with contextlib.suppress(OSError):
                    if tmp.exists():
                        tmp.unlink()
            with self._lock:
                self.bytes_downloaded += int(nbytes)
            return dst, True

    def _prefetch_worker(self, relative_shard: str) -> Path:
        try:
            existing = self._find_cached_shard_path(relative_shard)
            if existing is not None:
                return existing
            dst = self._local_shard_path(relative_shard)
            path, downloaded = self._download_atomic(
                remote_key=self._remote_key(relative_shard),
                dst=dst,
                lock_path=self._lock_path_for("shard", relative_shard),
            )
            self._register_shard_file(relative_shard, path)
            if downloaded:
                with self._lock:
                    self.prefetched_shards += 1
            return path
        finally:
            with self._lock:
                self._in_flight.pop(relative_shard, None)

    def prefetch(self, upcoming_shards: Sequence[str]) -> int:
        """Asynchronously enqueue uncached shards from ``upcoming_shards``."""
        if self._closed or self._executor is None or not upcoming_shards:
            return 0
        normalized: list[str] = []
        seen: set[str] = set()
        for raw in upcoming_shards:
            rel = _validate_relative_key(raw)
            if rel not in seen:
                seen.add(rel)
                normalized.append(rel)

        submitted = 0
        with self._lock:
            self._protected = set(normalized)
            for rel in normalized:
                if rel in self._in_flight or self.is_cached(rel):
                    continue
                self._in_flight[rel] = self._executor.submit(self._prefetch_worker, rel)
                submitted += 1
        return submitted

    def warm(self, shard_names: Sequence[str]) -> float:
        """Synchronously warm ``shard_names`` before training timers start."""
        if not shard_names:
            return 0.0
        t0 = time.monotonic()
        self.prefetch(shard_names)
        for raw in shard_names:
            rel = _validate_relative_key(raw)
            fut: Future[Path] | None
            with self._lock:
                fut = self._in_flight.get(rel)
            if fut is not None:
                fut.result()
            elif not self.is_cached(rel):
                dst, _ = self._download_atomic(
                    remote_key=self._remote_key(rel),
                    dst=self._local_shard_path(rel),
                    lock_path=self._lock_path_for("shard", rel),
                )
                self._register_shard_file(rel, dst)
        return time.monotonic() - t0

    def resolve_shard_path(self, relative_shard: str) -> tuple[Path, float]:
        """Return ``(local_shard_path, io_wait_seconds)``."""
        rel = _validate_relative_key(relative_shard)
        cached = self._find_cached_shard_path(rel)
        if cached is not None:
            with contextlib.suppress(OSError):
                os.utime(cached, None)
            with self._lock:
                self.cache_hits += 1
                self._last_resolved = rel
                self._protected.add(rel)
                if rel in self._known_sizes:
                    self._known_sizes.move_to_end(rel)
            return cached, 0.0

        t0 = time.monotonic()
        fut: Future[Path] | None = None
        with self._lock:
            self._last_resolved = rel
            self._protected.add(rel)
            fut = self._in_flight.get(rel)
        if fut is not None:
            resolved = fut.result()
            waited = time.monotonic() - t0
            with self._lock:
                self._last_resolved = rel
                self.in_flight_hits += 1
                self.wait_time_s += waited
            return resolved, waited

        cached = self._find_cached_shard_path(rel)
        if cached is not None:
            with contextlib.suppress(OSError):
                os.utime(cached, None)
            with self._lock:
                self.cache_hits += 1
                self._last_resolved = rel
                self._protected.add(rel)
                if rel in self._known_sizes:
                    self._known_sizes.move_to_end(rel)
            return cached, 0.0

        resolved, downloaded = self._download_atomic(
            remote_key=self._remote_key(rel),
            dst=self._local_shard_path(rel),
            lock_path=self._lock_path_for("shard", rel),
        )
        self._register_shard_file(rel, resolved)
        waited = time.monotonic() - t0
        with self._lock:
            self._last_resolved = rel
            if downloaded:
                self.cache_misses += 1
            else:
                self.in_flight_hits += 1
            self.wait_time_s += waited
        return resolved, waited

    def mark_shard_consumed(self, relative_shard: str) -> None:
        """Mark a shard 100% consumed so LRU eviction reclaims it before any active shard."""
        rel = _validate_relative_key(relative_shard)
        with self._lock:
            self._protected.discard(rel)
            if self._last_resolved == rel:
                self._last_resolved = None
            if rel in self._known_sizes:
                self._known_sizes.move_to_end(rel, last=False)
            self.consumed_shards += 1
        self._evict_if_needed()

    def max_shards_fitting_budget(self) -> int | None:
        """Estimate how many full ``.tar`` shards fit concurrently within ``max_cache_bytes``."""
        if self.max_cache_bytes is None:
            return None
        with self._lock:
            if not self._known_sizes:
                return None
            max_observed = max(self._known_sizes.values())
        if max_observed <= 0:
            return None
        return max(1, int((self.max_cache_bytes * 0.80) // max_observed))

    def effective_window_for_budget(
        self,
        requested_window: int,
        *,
        reserve_prefetch: int = 2,
    ) -> int:
        """Cap ``active_shard_window`` so active shards + lookahead never overflow local disk."""
        req = max(1, int(requested_window))
        max_fit = self.max_shards_fitting_budget()
        if max_fit is None:
            return req
        reserve = min(max(0, int(reserve_prefetch)), max(0, max_fit - 1))
        return max(1, min(req, max_fit - reserve))

    def ensure_metadata_file(self, relative_key: str) -> Path:
        """Ensure an index, encoder-contract, or silence metadata object exists on local disk."""
        rel = _validate_relative_key(relative_key)
        dst = self.meta_root / rel
        path, _ = self._download_atomic(
            remote_key=self._remote_key(rel),
            dst=dst,
            lock_path=self._lock_path_for("meta", rel),
        )
        return path

    def _evict_if_needed(self, *, keep: str | None = None) -> None:
        if self.max_cache_bytes is None:
            return
        with self._lock:
            total_bytes = sum(self._known_sizes.values())
            if total_bytes <= self.max_cache_bytes:
                return
            in_flight = set(self._in_flight.keys())
            if keep is not None:
                in_flight.add(keep)
            if self._last_resolved is not None:
                in_flight.add(self._last_resolved)
            soft_protected = set(self._protected) | in_flight

            # Pass 1: evict consumed / unprotected shards oldest-first.
            # Pass 2: hard disk-cap guarantee if protected shards alone exceed max_cache_bytes.
            for guard_set in (soft_protected, in_flight):
                if total_bytes <= self.max_cache_bytes:
                    break
                for rel, size in list(self._known_sizes.items()):
                    if total_bytes <= self.max_cache_bytes:
                        break
                    if rel in guard_set:
                        continue
                    fp = self._known_paths.get(rel, self._local_shard_path(rel))
                    removed = False
                    try:
                        fp.unlink()
                        removed = True
                    except FileNotFoundError:
                        removed = True
                    except OSError:
                        removed = not fp.exists()
                    if removed:
                        self._known_sizes.pop(rel, None)
                        self._known_paths.pop(rel, None)
                        self._protected.discard(rel)
                        total_bytes -= size
                        self.evicted_shards += 1

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "cache_hits": self.cache_hits,
                "in_flight_hits": self.in_flight_hits,
                "cache_misses": self.cache_misses,
                "prefetched_shards": self.prefetched_shards,
                "bytes_downloaded": self.bytes_downloaded,
                "evicted_shards": self.evicted_shards,
                "consumed_shards": self.consumed_shards,
                "cached_shards": len(self._known_sizes),
                "cached_bytes": sum(self._known_sizes.values()),
                "max_cache_bytes": self.max_cache_bytes,
                "wait_time_s": round(self.wait_time_s, 6),
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            ex = self._executor
            self._executor = None
        if ex is not None:
            ex.shutdown(wait=False, cancel_futures=True)


def build_prefetcher_from_transport(
    transport_cfg: Mapping[str, Any],
    *,
    object_client: ObjectStoreClient | None = None,
) -> ShardPrefetcher | None:
    """Construct a :class:`ShardPrefetcher` when ``transport.kind == 's3'``."""
    kind = str(transport_cfg.get("kind", "local")).strip().lower()
    if kind != "s3":
        return None
    client = (
        object_client
        if object_client is not None
        else S3ObjectStoreClient(bucket=str(transport_cfg["bucket"]))
    )
    cache_dir = Path(str(transport_cfg.get("cache_dir", "cache/shards")))
    raw_fraction = transport_cfg.get("max_free_space_fraction")
    fraction = float(raw_fraction) if raw_fraction is not None else DEFAULT_MAX_FREE_SPACE_FRACTION
    if "max_cache_gb" in transport_cfg:
        max_gb = transport_cfg.get("max_cache_gb")
    elif raw_fraction is not None:
        max_gb = "auto"
    else:
        max_gb = DEFAULT_MAX_CACHE_GB
    return ShardPrefetcher(
        client,
        cache_dir=cache_dir,
        prefix=str(transport_cfg.get("prefix", "")),
        max_cache_gb=max_gb,
        max_free_space_fraction=fraction,
        prefetch_shards=int(transport_cfg.get("prefetch_shards", DEFAULT_PREFETCH_SHARDS)),
        num_workers=int(transport_cfg.get("prefetch_workers", DEFAULT_PREFETCH_WORKERS)),
    )


def resolve_auxiliary_file(
    data_cfg: Mapping[str, Any],
    raw_path: str | Path | None,
    *,
    object_client: ObjectStoreClient | None = None,
) -> Path | None:
    """Resolve an auxiliary file locally or materialize it from S3 transport metadata cache."""
    if raw_path is None:
        return None
    candidate = Path(str(raw_path))
    if candidate.is_file():
        return candidate
    transport = data_cfg.get("transport") or {}
    if str(transport.get("kind", "local")).strip().lower() == "s3":
        prefetcher = build_prefetcher_from_transport(transport, object_client=object_client)
        if prefetcher is not None:
            try:
                return prefetcher.ensure_metadata_file(str(raw_path))
            finally:
                prefetcher.close()
    return candidate


__all__ = [
    "DEFAULT_MAX_CACHE_GB",
    "DEFAULT_MAX_FREE_SPACE_FRACTION",
    "DEFAULT_PREFETCH_SHARDS",
    "DEFAULT_PREFETCH_WORKERS",
    "DEFAULT_WARMUP_SHARDS",
    "MIN_AUTO_CACHE_BYTES",
    "ObjectStoreClient",
    "S3ObjectStoreClient",
    "ShardPrefetcher",
    "build_prefetcher_from_transport",
    "resolve_auxiliary_file",
    "resolve_max_cache_bytes",
]
