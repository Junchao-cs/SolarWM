"""Resumable global 1:1 Memory/AV replay, with 3:1 static/moving Memory."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import replace

from solar.config.loader import canonical_json
from solar.data import ReaderIdentity, read_index, select_index_rows
from solar.data.sampling import SamplePlan
from solar.errors import DataContractError

from .artifacts import H3CameraFilterError, H3PreencodedStream

_MEMORY_DATASET_ALIASES = {
    "pano-static-60s": "memory-pano-static",
    "sekai2-panoramic-60s": "memory-sekai2-panoramic",
}


class MemoryMixtureSampler:
    def __init__(self, rows, *, seed, dp_world_size):
        self.seed, self.world = int(seed), int(dp_world_size)
        self.cursor = 0
        self.groups = {
            name: [] for name in ("memory-pano-static", "memory-sekai2-panoramic", "nonmemory")
        }
        for row in rows:
            if row.values.get("event") is not None:
                raise DataContractError("Memory replay excludes Event samples")
            name = row.values.get("metadata", {}).get("dataset", row.sample_id.split("/")[0])
            if row.values.get("memory") is not None:
                name = _MEMORY_DATASET_ALIASES.get(name, name)
                if name not in self.groups or name == "nonmemory":
                    raise DataContractError("Unknown Memory dataset")
                self.groups[name].append(row)
            else:
                self.groups["nonmemory"].append(row)
        if not all(self.groups.values()) or self.world < 1:
            raise DataContractError("Memory mixture requires both Memory datasets and AV replay")
        self.identity = hashlib.sha256(
            canonical_json(
                {
                    "schema": "solar.h3-memory-mixture.v1",
                    "seed": self.seed,
                    "world": self.world,
                    "rows": [dict(row.values) for row in rows],
                }
            )
        ).hexdigest()

    def _rng(self, *key):
        # Match the published recipe's sampling.py bytes (no manifest newline).
        payload = json.dumps([self.seed, *key], separators=(",", ":")).encode()
        return random.Random(int(hashlib.sha256(payload).hexdigest(), 16))

    def selection(self, cursor, rank, attempt=0):
        if not 0 <= rank < self.world:
            raise DataContractError("Memory sampler logical rank is out of range")
        cycle, offset = divmod(cursor, 2)
        labels = ["memory", "nonmemory"]
        self._rng("mixture", cycle).shuffle(labels)
        source = labels[offset]
        # Exactly one of each source per cycle; an unfinished cycle has no earlier
        # occurrence of its second source. Child cursors are thus derived, not mutable.
        child_cursor = cycle
        name = "nonmemory"
        if source == "memory":
            cycle4, offset4 = divmod(child_cursor, 4)
            names = ["memory-pano-static"] * 3 + ["memory-sekai2-panoramic"]
            self._rng("memory-dataset", cycle4).shuffle(names)
            name = names[offset4]
        pool = self.groups[name]
        index = self._rng(source, child_cursor, rank).randrange(len(pool))
        return source, pool[(index + attempt) % len(pool)], len(pool)

    def state_dict(self):
        return {"identity": self.identity, "cursor": self.cursor}

    def load_state_dict(self, state):
        if (
            state.get("identity") != self.identity
            or type(state.get("cursor")) is not int
            or state["cursor"] < 0
        ):
            raise DataContractError("Memory recipe, topology or resume cursor differs")
        self.cursor = state["cursor"]


class H3MemoryStream(H3PreencodedStream):
    def __init__(self, **kwargs):
        allow_nonmemory_fill = bool(kwargs.pop("allow_nonmemory_fill", False))
        allow_mixed_val = False
        if kwargs.get("fixed_validation"):
            all_rows = read_index(kwargs["index"])
            memory = [r for r in all_rows if r.values.get("memory") is not None]
            nonmemory = [r for r in all_rows if r.values.get("memory") is None]
            count = int(kwargs["fixed_validation_sample_count"])
            seed = int(kwargs.get("fixed_validation_selection_seed", 0))
            if kwargs.get("fixed_validation_sample_ids") is None:
                if len(memory) >= count:
                    selected = select_index_rows(memory, sample_count=count, seed=seed)
                    kwargs["fixed_validation_sample_ids"] = [r.sample_id for r in selected]
                elif (
                    allow_nonmemory_fill
                    and len(memory) > 0
                    and len(memory) + len(nonmemory) >= count
                ):
                    sel_mem = select_index_rows(memory, sample_count=len(memory), seed=seed)
                    sel_non = select_index_rows(
                        nonmemory, sample_count=count - len(memory), seed=seed
                    )
                    kwargs["fixed_validation_sample_ids"] = [
                        r.sample_id for r in (*sel_mem, *sel_non)
                    ]
                    allow_mixed_val = True
                else:
                    raise DataContractError(
                        "Memory validation has fewer Memory samples than requested"
                    )
            elif allow_nonmemory_fill and 0 < len(memory) < count:
                allow_mixed_val = True
        super().__init__(**kwargs, memory_enabled=True)
        if (
            self.fixed_validation
            and not allow_mixed_val
            and any(r.values.get("memory") is None for r in self.rows)
        ):
            raise DataContractError("Memory validation requires only Memory samples")

    def _initialize_plan(self, *, num_workers):
        self.mixture = None
        if self.fixed_validation:
            super()._initialize_plan(num_workers=num_workers)
            return
        # Training uses a global, with-replacement mixture, so constructing the
        # unused node-shard plan can reject valid recipes on idle local workers.
        self.identity = ReaderIdentity.from_topology(self.topology, num_workers=num_workers)
        self.mixture = MemoryMixtureSampler(
            self.rows, seed=self.sampling.seed, dp_world_size=self.topology.dp_world_size
        )

    @property
    def epoch(self):
        return super().epoch if self.fixed_validation else 0

    @property
    def cursor(self):
        return super().cursor if self.fixed_validation else self.mixture.cursor

    @property
    def current_plan_fingerprint(self):
        mixture = getattr(self, "mixture", None)
        return mixture.identity if mixture else super().current_plan_fingerprint

    def state_dict(self):
        if self.fixed_validation:
            return super().state_dict()
        return {
            "schema": "solar.h3-memory-reader.v1",
            "mixture": self.mixture.state_dict(),
            "encoder_profile": self.encoder_profile,
        }

    def load_state_dict(self, state):
        if self.fixed_validation:
            return super().load_state_dict(state)
        if (
            state.get("schema") != "solar.h3-memory-reader.v1"
            or state.get("encoder_profile") != self.encoder_profile
        ):
            raise DataContractError("Memory reader contract changed at resume")
        self.mixture.load_state_dict(state["mixture"])

    def _memory_plan(self, row, cursor):
        start = int(row.values["start_frame"])
        return SamplePlan(
            row.sample_id,
            row.key,
            row.shard,
            row.ordinal,
            0,
            cursor,
            start,
            tuple(range(start, start + 158)),
            self.topology.dp_rank,
            0,
        )

    def next(self):
        if self.fixed_validation:
            return super().next()
        cursor, attempt = self.mixture.cursor, 0
        if self._shard_prefetcher is not None:
            upcoming = []
            for future in range(cursor, cursor + self._prefetch_depth):
                _, row, _ = self.mixture.selection(future, self.topology.dp_rank)
                upcoming.append(self._memory_plan(row, future))
            self._shard_prefetcher.schedule_plans(tuple(upcoming))
        while True:
            source, row, count = self.mixture.selection(cursor, self.topology.dp_rank, attempt)
            plan = self._memory_plan(row, cursor)
            try:
                batch = self.read_artifact(row, plan)
            except H3CameraFilterError as exc:
                attempt += 1
                if attempt >= count:
                    raise DataContractError(
                        "Memory mixture source has no camera-safe samples"
                    ) from exc
                continue
            self.mixture.cursor += 1
            self.last_source = source
            return replace(batch, plan_fingerprint=self.current_plan_fingerprint)
