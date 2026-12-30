"""Camera-free single-stream and multi-domain preencoded WebDataset streams."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from solar.backends.solar_video.config import validate_window_sampling
from solar.backends.solar_video.modeling.geometry import audio_latents_for_video
from solar.errors import DataContractError

from .archive import DEFAULT_MAX_CACHED_SHARDS, ShardArchiveCache
from .contracts import PreencodedSample, parse_sample_tensors, verify_encoder_contract_file
from .index import IndexRow, read_index, resolve_index_path
from .packing import (
    DEFAULT_MAX_SAMPLES_PER_PACK,
    DEFAULT_PACKING_BUFFER_SIZE,
    PackedPreencodedStream,
)
from .prefetch import (
    DEFAULT_PREFETCH_SHARDS,
    DEFAULT_WARMUP_SHARDS,
    ObjectStoreClient,
    ShardPrefetcher,
    build_prefetcher_from_transport,
)
from .sampling import (
    DEFAULT_ACTIVE_SHARD_WINDOW,
    SUPPORTED_SHUFFLE_MODES,
    CanonicalSampler,
    ReaderIdentity,
)
from .windows import WindowRequest


class PreencodedStream:
    """Resumable stream yielding validated :class:`PreencodedSample` batches."""

    def __init__(
        self,
        data_cfg: Mapping[str, Any],
        *,
        split: str = "train",
        dp_rank: int = 0,
        dp_world_size: int = 1,
        allow_condition_only: bool = False,
        default_min_encoded_latents: int = 2,
        object_client: ObjectStoreClient | None = None,
        text_encoder: Any = None,
        window_requests: tuple[WindowRequest, ...] = (),
    ) -> None:
        self.data_cfg = data_cfg
        self.online = data_cfg.get("text_encoding", "preencoded") == "online"
        self.text_encoder = text_encoder
        if self.online and text_encoder is None:
            raise DataContractError("Online training requires a text encoder")
        transport_cfg = data_cfg["transport"]
        self.prefetcher: ShardPrefetcher | None = build_prefetcher_from_transport(
            transport_cfg, object_client=object_client
        )
        self._windows = window_requests if split == "train" else ()
        # One sampler and one cache keep source choice global across all resolutions.
        # Validation uses the original test index and reference canvas.
        self._resolutions = tuple(data_cfg.get("resolutions", ())) if split == "train" else ()
        self._source_digests = []
        self.rows: list[IndexRow] = []
        self._grids: list[tuple[int, int]] = []
        for resolution, entry in enumerate(self._resolutions or (data_cfg,)):
            if self._resolutions:
                h, w = int(entry["height"]), int(entry["width"])
                grid = (h // 16, w // 16)
                geometry = dict(
                    data_cfg, height=h, width=w, latent_height=grid[0], latent_width=grid[1]
                )
                prefix = entry.get("shard_prefix", "")
            else:
                grid = (
                    int(data_cfg.get("latent_height", 48)),
                    int(data_cfg.get("latent_width", 84)),
                )
                geometry, prefix = data_cfg, ""
            self._grids.append(grid)
            contract_raw = entry.get("encoder_contract_path")
            if (
                contract_raw is not None
                and self.prefetcher is not None
                and not Path(str(contract_raw)).is_file()
            ):
                contract_raw = self.prefetcher.ensure_metadata_file(str(contract_raw))
            verify_encoder_contract_file(contract_raw, data_cfg=geometry)

            index_name = entry["train_index" if split == "train" else "test_index"]
            try:
                index_path = resolve_index_path(data_cfg["index_root"], index_name)
            except DataContractError:
                if self.prefetcher is None:
                    raise
                index_path = self.prefetcher.ensure_metadata_file(str(index_name))
            for source in (index_path, contract_raw):
                if source is not None:
                    digest = hashlib.sha256()
                    with Path(source).open("rb") as handle:
                        for block in iter(lambda: handle.read(1024 * 1024), b""):
                            digest.update(block)
                    self._source_digests.append(digest.hexdigest())
            rows = read_index(index_path)
            if self._resolutions:
                self.rows.extend(
                    replace(row, resolution=resolution, shard=str(Path(prefix) / row.shard))
                    for row in rows
                )
            else:
                self.rows = rows

        shuffle_mode = str(data_cfg.get("shuffle_mode", "global")).strip().lower()
        if shuffle_mode not in SUPPORTED_SHUFFLE_MODES:
            raise DataContractError(
                f"data.shuffle_mode={shuffle_mode!r} must be one of "
                f"{sorted(SUPPORTED_SHUFFLE_MODES)}"
            )
        active_shard_window = int(data_cfg.get("active_shard_window", DEFAULT_ACTIVE_SHARD_WINDOW))
        if active_shard_window < 1:
            raise DataContractError(
                f"data.active_shard_window must be >= 1, got {active_shard_window}"
            )
        max_cached_cfg = int(transport_cfg.get("max_cached_shards", DEFAULT_MAX_CACHED_SHARDS))
        max_cached = (
            max(max_cached_cfg, active_shard_window)
            if shuffle_mode == "shard_window"
            else max_cached_cfg
        )
        if self.prefetcher is not None:
            self.archive = ShardArchiveCache(
                self.prefetcher.shards_root,
                max_cached_shards=max_cached,
                shard_resolver=self.prefetcher.resolve_shard_path,
            )
        else:
            self.archive = ShardArchiveCache(
                transport_cfg["root"],
                max_cached_shards=max_cached,
            )
        self.sampler = CanonicalSampler(
            self.rows,
            identity=ReaderIdentity(
                dp_rank=dp_rank,
                dp_world_size=dp_world_size,
                seed=int(data_cfg.get("seed", 42)),
            ),
            shuffle_mode=shuffle_mode,
            active_shard_window=active_shard_window,
            unique_sources=self.online and split == "train",
            rotate_sources=bool(self._windows),
            resolution_weights=tuple(int(r.get("weight", 1)) for r in self._resolutions),
        )
        self._prefetch_window = (
            int(transport_cfg.get("prefetch_shards", DEFAULT_PREFETCH_SHARDS))
            if self.prefetcher is not None
            else 0
        )
        self._sync_budget_window_cap()
        if self.prefetcher is not None and (
            self._prefetch_window > 0 or self.sampler.shuffle_mode == "shard_window"
        ):
            warmup_cfg = int(transport_cfg.get("warmup_shards", DEFAULT_WARMUP_SHARDS))
            max_lookahead = self._target_lookahead_shards()
            warmup_n = min(max(0, warmup_cfg), max_lookahead)
            if warmup_n > 0:
                self.prefetcher.warm(self.sampler.peek_upcoming_shards(warmup_n))
                self._sync_budget_window_cap()
            self._schedule_lookahead()
        self.latent_channels = int(data_cfg.get("latent_channels", 24))
        self.encoded_latents = int(data_cfg.get("encoded_latents", 47))
        self.latent_height = int(data_cfg.get("latent_height", 48))
        self.latent_width = int(data_cfg.get("latent_width", 84))
        self.default_audio_steps = audio_latents_for_video(int(data_cfg.get("pixel_frames", 158)))
        self.allow_condition_only = bool(allow_condition_only)
        self.allow_variable_length = bool(data_cfg.get("variable_length", False))
        self.min_encoded_latents = int(
            data_cfg.get("min_encoded_latents", default_min_encoded_latents)
        )
        self.max_encoded_latents = (
            int(data_cfg["max_encoded_latents"])
            if data_cfg.get("max_encoded_latents") is not None
            else None
        )
        self._seed = int(data_cfg.get("seed", 42))
        raw_t2va_prob = float(data_cfg.get("t2va_prob", 0.0)) if split == "train" else 0.0
        if not (0.0 <= raw_t2va_prob <= 1.0):
            raise DataContractError(f"data.t2va_prob must lie in [0.0, 1.0], got {raw_t2va_prob}")
        self.t2va_prob = raw_t2va_prob

    def _choose_cond_mode(self, sample_id: str, *, epoch: int | None = None) -> str:
        if self.t2va_prob <= 0.0:
            return "i2va"
        if self.t2va_prob >= 1.0:
            return "t2va"
        ep = self.sampler.epoch if epoch is None else int(epoch)
        digest = hashlib.blake2s(f"t2va:{self._seed}:{ep}:{sample_id}".encode()).digest()
        u = int.from_bytes(digest[:8], "little") / float(1 << 64)
        return "t2va" if u < self.t2va_prob else "i2va"

    def read_row(
        self, row: IndexRow, *, cond_mode: str = "i2va", visit: int | None = None
    ) -> PreencodedSample:
        if not 0 <= row.resolution < len(self._grids):
            raise DataContractError(f"Invalid resolution index {row.resolution}")
        height, width = self._grids[row.resolution]
        tensors, meta = self.archive.get_member(row.shard, row.key)
        segments = None
        if self.online:
            from .segments import prepare_online_sample

            target = tensors.get("target_latents")
            if target is not None and target.ndim not in (4, 5):
                raise DataContractError(
                    f"sample {row.sample_id!r} has invalid target_latents shape"
                )
            num_latents = (
                int(target.shape[-3])
                if target is not None
                else (
                    row.encoded_latents
                    or (meta or {}).get("encoded_latents")
                    or self.encoded_latents
                )
            )
            window = None
            if self._windows and visit is not None:
                window = replace(
                    self._windows[row.resolution],
                    source=row.source_group or row.sample_id,
                    epoch=visit,
                )
            try:
                tensors, segments = prepare_online_sample(
                    tensors,
                    meta or {},
                    encoder=self.text_encoder,
                    data_cfg=self.data_cfg,
                    cond_mode=cond_mode,
                    num_latents=num_latents,
                    window=window,
                )
            except (DataContractError, ValueError) as exc:
                raise DataContractError(f"sample {row.sample_id!r}: {exc}") from exc
        return parse_sample_tensors(
            row.sample_id,
            tensors,
            meta,
            latent_channels=self.latent_channels,
            encoded_latents=self.encoded_latents,
            latent_height=height,
            latent_width=width,
            segments=segments,
            audio_steps=self.default_audio_steps,
            allow_condition_only=self.allow_condition_only,
            allow_variable_length=self.allow_variable_length,
            min_encoded_latents=self.min_encoded_latents,
            max_encoded_latents=self.max_encoded_latents,
            cond_mode=cond_mode,
        )

    def _sync_budget_window_cap(self) -> None:
        if self.prefetcher is None or self.sampler.shuffle_mode != "shard_window":
            return
        reserve = min(2, self._prefetch_window)
        cap = self.prefetcher.effective_window_for_budget(
            self.sampler.active_shard_window,
            reserve_prefetch=reserve,
        )
        self.sampler.set_runtime_window_cap(cap)

    def _target_lookahead_shards(self) -> int:
        if self.prefetcher is None or self._prefetch_window <= 0:
            return 0
        if self.sampler.shuffle_mode != "shard_window":
            return self._prefetch_window
        # Empty slots as an epoch drains do not extend the next epoch's lookahead.
        desired = len(self.sampler.active_shards()) + self._prefetch_window
        max_fit = self.prefetcher.max_shards_fitting_budget()
        return min(desired, max_fit) if max_fit is not None else desired

    def _release_completed_shards(self) -> None:
        for done_shard in self.sampler.pop_completed_shards():
            self.archive.release_shard(done_shard)
            if self.prefetcher is not None:
                self.prefetcher.mark_shard_consumed(done_shard)

    def _schedule_lookahead(self) -> None:
        self._sync_budget_window_cap()
        target = self._target_lookahead_shards()
        if self.prefetcher is not None and target > 0:
            self.prefetcher.prefetch(self.sampler.peek_upcoming_shards(target))

    def next_with_locator(self) -> tuple[dict[str, Any], PreencodedSample]:
        row = self.sampler.next_row()
        cond_mode = self._choose_cond_mode(row.sample_id)
        visit = self.sampler.visit_index(row, self.sampler.epoch) if self._windows else None
        sample = self.read_row(row, cond_mode=cond_mode, visit=visit)
        self._release_completed_shards()
        self._schedule_lookahead()
        locator = {
            "stream": 0,
            "sample_id": row.sample_id,
            "shard": row.shard,
            "key": row.key,
            "has_audio": row.has_audio,
            "domain": row.domain,
            "encoded_latents": row.encoded_latents,
            "cond_mode": sample.cond_mode,
        }
        if self._resolutions:
            locator["resolution"] = row.resolution
        if visit is not None:
            locator.update(visit=visit, source_group=row.source_group)
        return locator, sample

    def read_from_locator(self, locator: Mapping[str, Any]) -> PreencodedSample:
        row = IndexRow(
            sample_id=str(locator["sample_id"]),
            shard=str(locator["shard"]),
            key=str(locator["key"]),
            has_audio=bool(locator.get("has_audio", True)),
            domain=str(locator.get("domain", "default")),
            encoded_latents=locator.get("encoded_latents"),
            resolution=int(locator.get("resolution", 0)),
            source_group=locator.get("source_group"),
        )
        cond_mode = (
            str(locator["cond_mode"])
            if locator.get("cond_mode") is not None
            else self._choose_cond_mode(row.sample_id)
        )
        return self.read_row(row, cond_mode=cond_mode, visit=locator.get("visit"))

    def next(self) -> PreencodedSample:
        return self.next_with_locator()[1]

    def fixed_samples(
        self, count: int, *, seed: int = 42, cond_mode: str = "i2va"
    ) -> list[PreencodedSample]:
        rng = random.Random(seed)
        indices = list(range(len(self.rows)))
        rng.shuffle(indices)
        chosen = [self.rows[indices[i % len(indices)]] for i in range(count)]
        return [self.read_row(r, cond_mode=cond_mode) for r in chosen]

    def state_dict(self) -> dict[str, Any]:
        state = self.sampler.state_dict()
        state["source_digests"] = self._source_digests
        if self.online:
            state["online"] = {
                "shot_mode": self.data_cfg.get("shot_mode", "single"),
                "chunking": dict(self.data_cfg.get("chunking", {})),
            }
            if self._resolutions:
                state["online"]["resolutions"] = [dict(r) for r in self._resolutions]
            if self._windows:
                first = self._windows[0]
                state["online"]["rotation"] = {
                    "seed": self._seed,
                    "stage": first.stage,
                    "forcing_mode": first.forcing_mode,
                    "patch_size": list(first.patch_size),
                    "budgets": [request.budget for request in self._windows],
                    "t2va_prob": self.t2va_prob,
                }
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("source_digests") != self._source_digests:
            raise DataContractError("Training index or encoder contract changed on resume")
        if state.get("online") != self.state_dict().get("online"):
            raise DataContractError(
                "Encoding, segmentation, resolution or window settings changed on resume"
            )
        self.sampler.load_state_dict(state)
        self.archive.clear()
        self._schedule_lookahead()

    def consume_wait_time(self) -> float:
        return self.archive.consume_wait_time()

    def prefetch_stats(self) -> dict[str, Any]:
        return self.prefetcher.stats() if self.prefetcher is not None else {}

    def close(self) -> None:
        self.archive.clear()
        if self.prefetcher is not None:
            self.prefetcher.close()

    def __iter__(self) -> Iterator[PreencodedSample]:
        while True:
            yield self.next()


class MultiDomainPreencodedStream:
    """Weighted stream over multiple preencoded datasets."""

    def __init__(
        self,
        data_cfg: Mapping[str, Any],
        *,
        dp_rank: int = 0,
        dp_world_size: int = 1,
        text_encoder: Any = None,
    ) -> None:
        long_cfg = data_cfg.get("long", {}) or {}
        allow_cond_only = bool(long_cfg.get("allow_condition_only", True))
        sources = long_cfg.get("sources") or []
        seed = int(data_cfg.get("seed", 42))
        self._rng = random.Random(seed + 7919 * dp_rank)

        if not sources:
            self._names = ("default",)
            self._weights = (1.0,)
            self._streams = [
                PreencodedStream(
                    data_cfg,
                    split="train",
                    dp_rank=dp_rank,
                    dp_world_size=dp_world_size,
                    allow_condition_only=allow_cond_only,
                    text_encoder=text_encoder,
                )
            ]
        else:
            domain_weights = long_cfg.get("domain_weights") or {}
            names = []
            weights = []
            streams = []
            for idx, src in enumerate(sources):
                name = str(src.get("name", f"source_{idx}"))
                merged = dict(data_cfg)
                if "transport_root" in src:
                    merged["transport"] = {"kind": "local", "root": src["transport_root"]}
                if "index_root" in src:
                    merged["index_root"] = src["index_root"]
                if "train_index" in src:
                    merged["train_index"] = src["train_index"]
                names.append(name)
                weights.append(float(src.get("weight", domain_weights.get(name, 1.0))))
                streams.append(
                    PreencodedStream(
                        merged,
                        split="train",
                        dp_rank=dp_rank,
                        dp_world_size=dp_world_size,
                        allow_condition_only=allow_cond_only,
                        text_encoder=text_encoder,
                    )
                )
            total_w = sum(weights)
            if total_w <= 0:
                raise DataContractError("MultiDomainPreencodedStream weights must sum to > 0")
            self._names = tuple(names)
            self._weights = tuple(w / total_w for w in weights)
            self._streams = streams

    def next(self) -> PreencodedSample:
        if len(self._streams) == 1:
            return self._streams[0].next()
        chosen = self._rng.choices(range(len(self._streams)), weights=self._weights, k=1)[0]
        return self._streams[chosen].next()

    def next_with_locator(self) -> tuple[dict[str, Any], PreencodedSample]:
        chosen = (
            0
            if len(self._streams) == 1
            else self._rng.choices(range(len(self._streams)), weights=self._weights, k=1)[0]
        )
        loc, sample = self._streams[chosen].next_with_locator()
        loc["stream"] = int(chosen)
        return loc, sample

    def read_from_locator(self, locator: Mapping[str, Any]) -> PreencodedSample:
        idx = int(locator.get("stream", 0))
        if not (0 <= idx < len(self._streams)):
            raise DataContractError(f"invalid multi-domain locator stream index {idx}")
        return self._streams[idx].read_from_locator(locator)

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema": "solar_video.multi-stream.v1",
            "names": list(self._names),
            "streams": [s.state_dict() for s in self._streams],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("schema") == "solar_video.sampler.v1" and len(self._streams) == 1:
            self._streams[0].load_state_dict(state)
            return
        if state.get("schema") != "solar_video.multi-stream.v1":
            raise DataContractError(f"unsupported stream schema: {state.get('schema')!r}")
        raw_streams = state.get("streams", [])
        if state.get("names") != list(self._names) or len(raw_streams) != len(self._streams):
            raise DataContractError("multi-domain stream topology changed on resume")
        for stream, sub in zip(self._streams, raw_streams, strict=True):
            stream.load_state_dict(sub)

    def consume_wait_time(self) -> float:
        return sum(s.consume_wait_time() for s in self._streams)

    def prefetch_stats(self) -> dict[str, Any]:
        return self._streams[0].prefetch_stats() if len(self._streams) == 1 else {}

    def close(self) -> None:
        for stream in self._streams:
            stream.close()

    def __iter__(self) -> Iterator[PreencodedSample]:
        while True:
            yield self.next()


def build_training_stream(
    data_cfg: Mapping[str, Any],
    *,
    dp_rank: int = 0,
    dp_world_size: int = 1,
    text_encoder: Any = None,
    packing_cfg: Mapping[str, Any] | None = None,
    sp_size: int = 1,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    stage: str = "stage0p5",
    forcing_mode: str = "upgraded_df",
) -> PreencodedStream | MultiDomainPreencodedStream | PackedPreencodedStream:
    default_min_lat = 7 if stage in {"stage1", "stage1p5"} else 2
    packing = isinstance(packing_cfg, Mapping) and bool(packing_cfg.get("enabled"))
    validate_window_sampling(data_cfg, packing=packing)
    resolutions = data_cfg.get("resolutions", ())
    budgets: tuple[int, ...] = ()
    requests: tuple[WindowRequest, ...] = ()
    if packing and packing_cfg is not None:
        default_budget = int(packing_cfg["max_tokens_per_rank"])
        budgets = tuple(
            int(entry.get("max_tokens_per_rank", default_budget)) * sp_size for entry in resolutions
        )
        if data_cfg.get("window_sampling", "rotate" if resolutions else "prefix") == "rotate":
            requests = tuple(
                WindowRequest(
                    seed=int(data_cfg.get("seed", 42)),
                    source="",
                    epoch=0,
                    budget=budget,
                    stage=stage,
                    forcing_mode=forcing_mode,
                    patch_size=patch_size,
                )
                for budget in (budgets or (default_budget * sp_size,))
            )
    long_cfg = data_cfg.get("long")
    base: PreencodedStream | MultiDomainPreencodedStream
    if isinstance(long_cfg, Mapping) and bool(long_cfg.get("enabled", False)):
        base = MultiDomainPreencodedStream(
            data_cfg, dp_rank=dp_rank, dp_world_size=dp_world_size, text_encoder=text_encoder
        )
    else:
        base = PreencodedStream(
            data_cfg,
            split="train",
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            default_min_encoded_latents=default_min_lat,
            window_requests=requests,
            text_encoder=text_encoder,
        )

    if packing and packing_cfg is not None:
        return PackedPreencodedStream(
            base,
            token_budget=default_budget * int(sp_size),
            resolution_budgets=budgets,
            latent_height=int(data_cfg.get("latent_height", 48)),
            latent_width=int(data_cfg.get("latent_width", 84)),
            stage=stage,
            forcing_mode=forcing_mode,
            seed=int(data_cfg.get("seed", 42)),
            dp_rank=dp_rank,
            default_latents=int(data_cfg.get("encoded_latents", 47)),
            patch_size=patch_size,
            pad_to_max_tokens=bool(packing_cfg.get("pad_to_max_tokens", False)),
            packing_buffer_size=int(
                packing_cfg.get("packing_buffer_size", DEFAULT_PACKING_BUFFER_SIZE)
            ),
            max_samples_per_pack=int(
                packing_cfg.get("max_samples_per_pack", DEFAULT_MAX_SAMPLES_PER_PACK)
            ),
            oversize_policy=str(packing_cfg.get("oversize_policy", "error")).strip().lower(),
            strategy=str(packing_cfg.get("strategy", "best_fit")).strip().lower(),
        )
    return base


__all__ = [
    "MultiDomainPreencodedStream",
    "PackedPreencodedStream",
    "PreencodedStream",
    "build_training_stream",
]
