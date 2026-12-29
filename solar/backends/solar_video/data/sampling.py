"""Deterministic DP-sharded, SP-replicated sample planning with exact resume cursors.

Supports two shuffle modes:
- ``"global"``: full sample-level epoch permutation across the index (suitable when the working
  set fits comfortably in cache).
- ``"shard_window"``: streaming-friendly two-level shuffle that permutes ``.tar`` shard order per
  epoch, maintains an active window of ``active_shard_window`` open shards (default 32), and
  interleaves draws across the window weighted by remaining samples per shard so every downloaded
  ``.tar`` shard is 100% consumed before LRU eviction while adjacent training packs mix dozens of
  distinct shards.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .index import IndexRow

SUPPORTED_SHUFFLE_MODES = frozenset({"global", "shard_window"})
DEFAULT_ACTIVE_SHARD_WINDOW = 32


@dataclass(frozen=True)
class ReaderIdentity:
    dp_rank: int = 0
    dp_world_size: int = 1
    seed: int = 42


@dataclass(frozen=True, slots=True)
class _ResolutionCycle:
    resolution: int
    indices: tuple[int, ...]
    weight: int
    remaining_weight: int
    phase: int


def _source_cycle(
    rows: Sequence[IndexRow], source: str, indices: list[int], weights: tuple[int, ...], seed: int
) -> tuple[_ResolutionCycle, ...]:
    """Group alternatives by resolution so extra windows never inflate its weight."""
    by_resolution: dict[int, list[int]] = {}
    for i in indices:
        by_resolution.setdefault(rows[i].resolution, []).append(i)
    remaining = sum(weights[r] for r in by_resolution)
    cycle = []
    for r, candidates in sorted(by_resolution.items()):
        key = f"{seed}:{r}:{source}".encode()
        phase = int.from_bytes(hashlib.blake2s(key, digest_size=8).digest(), "little") % remaining
        if len(candidates) > 1:
            random.Random(key).shuffle(candidates)
        cycle.append(_ResolutionCycle(r, tuple(candidates), weights[r], remaining, phase))
        remaining -= weights[r]
    return tuple(cycle)


def _resolution_visits(
    cycle: tuple[_ResolutionCycle, ...], epoch: int, resolution: int | None = None
) -> tuple[tuple[int, ...], int]:
    """Return a bucket and its visit count before epoch, without replaying the sampler.

    Each bucket takes its proportional share of the visits left by earlier buckets.
    A carry selects that bucket this epoch. Over one full cycle of the available
    resolutions each gets exactly its weight, regardless of the initial phases.
    """
    remaining = epoch
    for bucket in cycle:
        count, phase = divmod(remaining * bucket.weight + bucket.phase, bucket.remaining_weight)
        if bucket.resolution == resolution or (
            resolution is None and phase + bucket.weight >= bucket.remaining_weight
        ):
            return bucket.indices, count
        remaining -= count
    raise ValueError(f"source does not have resolution {resolution}")


def _normalize_shuffle_mode(mode: str) -> str:
    norm = str(mode).strip().lower()
    if norm not in SUPPORTED_SHUFFLE_MODES:
        raise ValueError(
            f"unsupported shuffle_mode {mode!r}; expected one of {sorted(SUPPORTED_SHUFFLE_MODES)}"
        )
    return norm


class CanonicalSampler:
    """Infinite epoch-shuffled sample planner with portable JSON checkpoint state."""

    def __init__(
        self,
        rows: Sequence[IndexRow],
        *,
        identity: ReaderIdentity | None = None,
        shuffle_mode: str = "global",
        active_shard_window: int = DEFAULT_ACTIVE_SHARD_WINDOW,
        unique_sources: bool = False,
        rotate_sources: bool = False,
        resolution_weights: tuple[int, ...] = (),
    ) -> None:
        if not rows:
            raise ValueError("CanonicalSampler requires at least one IndexRow")
        resolved_id = ReaderIdentity() if identity is None else identity
        if resolved_id.dp_world_size < 1 or not (
            0 <= resolved_id.dp_rank < resolved_id.dp_world_size
        ):
            raise ValueError(f"invalid ReaderIdentity: {resolved_id}")
        norm_mode = _normalize_shuffle_mode(shuffle_mode)
        win = int(active_shard_window)
        if win < 1:
            raise ValueError(f"active_shard_window must be >= 1, got {active_shard_window!r}")

        self.unique_sources = unique_sources
        self._source_options: tuple[tuple[int, ...], ...] = ()
        self._cycles: dict[str, tuple[_ResolutionCycle, ...]] = {}
        self._rotation_state: dict[str, Any] | None = None
        rotate_sources = rotate_sources or bool(resolution_weights)
        if rotate_sources and not unique_sources:
            raise ValueError("Source rotation requires unique_sources=True")
        if unique_sources:
            weights = resolution_weights or (1,)
            if any(type(w) is not int or w < 1 for w in weights):
                raise ValueError("resolution_weights must be positive integers")
            if any(
                type(r.resolution) is not int or not 0 <= r.resolution < len(weights) for r in rows
            ):
                raise ValueError("IndexRow.resolution outside resolution_weights")
            if len({(row.resolution, row.sample_id) for row in rows}) != len(rows):
                raise ValueError("Online sampling requires unique sample_id values per resolution")
            if resolution_weights or any(row.source_group for row in rows):
                groups: dict[str, list[int]] = {}
                for idx, row in enumerate(rows):
                    groups.setdefault(row.source_group or row.sample_id, []).append(idx)
                if len(groups) < len(rows):
                    if rotate_sources:
                        self._cycles = {
                            source: _source_cycle(rows, source, indices, weights, resolved_id.seed)
                            for source, indices in groups.items()
                        }
                    else:
                        self._source_options = tuple(tuple(v) for v in groups.values())
            if len(self._cycles or self._source_options or rows) < resolved_id.dp_world_size:
                raise ValueError("Online sampling requires at least one source per DP rank")
            if rotate_sources:
                digest = hashlib.blake2s()
                for r in rows:
                    item = (r.resolution, r.source_group, r.sample_id, r.shard, r.key)
                    digest.update(repr(item).encode())
                self._rotation_state = {"weights": list(weights), "index": digest.hexdigest()}
        self.rows = tuple(rows)
        self.identity = resolved_id
        self.shuffle_mode = norm_mode
        self.active_shard_window = win
        self._runtime_window_cap: int | None = None

        shard_groups: dict[str, list[int]] = {}
        for idx, row in enumerate(self.rows):
            shard_groups.setdefault(row.shard, []).append(idx)
        self._shard_rows: dict[str, tuple[int, ...]] = {
            k: tuple(v) for k, v in shard_groups.items()
        }

        self.epoch = 0
        self.cursor = 0
        self._order: list[int] = []
        self._epoch_slots: list[tuple[int, str, tuple[int, ...]]] = []
        self._next_slot = 0
        self._window: list[list[int]] = []
        self._completed_shards: list[str] = []
        self._build_epoch(0)

    @property
    def effective_window(self) -> int:
        if self.shuffle_mode != "shard_window":
            return 1
        if self._runtime_window_cap is None:
            return self.active_shard_window
        return max(1, min(self.active_shard_window, int(self._runtime_window_cap)))

    def set_runtime_window_cap(self, max_open_shards: int | None) -> None:
        """Dynamically cap active open shards so local disk cache budget is never exceeded."""
        if max_open_shards is None:
            self._runtime_window_cap = None
        else:
            self._runtime_window_cap = max(1, int(max_open_shards))
        if self.shuffle_mode == "shard_window":
            cap = self.effective_window
            while (
                len(self._window) > cap
                and self._window[-1][1] == 0
                and self._window[-1][0] == self._next_slot - 1
            ):
                self._window.pop()
                self._next_slot -= 1
            self._fill_window()

    def _rows_for_epoch(self, epoch: int) -> list[int]:
        """Select a window before DP sharding so replicas cannot repeat a source."""
        if self._cycles:
            result = []
            for cycle in self._cycles.values():
                options, count = _resolution_visits(cycle, epoch)
                result.append(options[count % len(options)])
            return result
        if not self._source_options:
            return list(range(len(self.rows)))
        rng = random.Random(self.identity.seed + 1000003 * epoch + 317)
        return [rng.choice(group) for group in self._source_options]

    def visit_index(self, row: IndexRow, epoch: int) -> int:
        """Count earlier selections of this row across all replicas in rotation mode."""
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        if self._source_options or not self.unique_sources:
            raise ValueError("visit_index requires deterministic source rotation")
        if not self._cycles:
            return epoch
        cycle = self._cycles[row.source_group or row.sample_id]
        options, count = _resolution_visits(cycle, epoch, row.resolution)
        completed, position = divmod(count, len(options))
        # The next row has had exactly one visit per completed cycle.
        if self.rows[options[position]].sample_id == row.sample_id:
            return completed
        for i, idx in enumerate(options):
            if self.rows[idx].sample_id == row.sample_id:
                return completed + int(i < position)
        raise ValueError(f"unknown sample_id {row.sample_id!r} in source rotation")

    def _order_for_epoch(self, epoch: int) -> list[int]:
        if self.shuffle_mode == "global" and epoch == self.epoch and self._order:
            return self._order
        rng = random.Random(self.identity.seed + 1000003 * epoch)
        indices = self._rows_for_epoch(epoch)
        rng.shuffle(indices)
        rem = len(indices) % self.identity.dp_world_size
        if rem != 0 and not self.unique_sources:
            need = self.identity.dp_world_size - rem
            indices.extend(indices[:need])
        return indices[self.identity.dp_rank :: self.identity.dp_world_size]

    def _slots_for_epoch(self, epoch: int) -> list[tuple[int, str, tuple[int, ...]]]:
        if self.shuffle_mode == "shard_window" and epoch == self.epoch and self._epoch_slots:
            return self._epoch_slots
        rng_shards = random.Random(self.identity.seed + 1000003 * epoch)
        shard_rows: Mapping[str, Sequence[int]] = self._shard_rows
        if self._cycles or self._source_options:
            selected: dict[str, list[int]] = {}
            for idx in self._rows_for_epoch(epoch):
                selected.setdefault(self.rows[idx].shard, []).append(idx)
            shard_rows = selected
        shards = list(shard_rows)
        rng_shards.shuffle(shards)
        dp_w = self.identity.dp_world_size
        dp_r = self.identity.dp_rank

        if len(shards) >= dp_w:
            rem = len(shards) % dp_w
            if rem != 0 and not self.unique_sources:
                shards.extend(shards[: dp_w - rem])
            slots: list[tuple[int, str, tuple[int, ...]]] = []
            for g_slot in range(dp_r, len(shards), dp_w):
                sname = shards[g_slot]
                inner = list(shard_rows[sname])
                random.Random(self.identity.seed + 1000003 * epoch + 7919 * g_slot + 97).shuffle(
                    inner
                )
                slots.append((g_slot, sname, tuple(inner)))
            return slots

        # Fewer distinct shards than DP ranks: slice contiguous per-shard blocks per rank
        flat: list[tuple[str, int]] = []
        for g_slot, sname in enumerate(shards):
            inner = list(shard_rows[sname])
            random.Random(self.identity.seed + 1000003 * epoch + 7919 * g_slot + 97).shuffle(inner)
            for r_idx in inner:
                flat.append((sname, r_idx))
        rem_items = len(flat) % dp_w
        if rem_items != 0 and not self.unique_sources:
            flat.extend(flat[: dp_w - rem_items])
        chunk = flat[dp_r * len(flat) // dp_w : (dp_r + 1) * len(flat) // dp_w]
        grouped_slots: list[tuple[int, str, tuple[int, ...]]] = []
        cur_name = ""
        cur_rows: list[int] = []
        for sname, r_idx in chunk:
            if cur_rows and sname != cur_name:
                grouped_slots.append((len(grouped_slots), cur_name, tuple(cur_rows)))
                cur_rows = []
            cur_name = sname
            cur_rows.append(r_idx)
        if cur_rows:
            grouped_slots.append((len(grouped_slots), cur_name, tuple(cur_rows)))
        return grouped_slots

    def _fill_window_state(
        self,
        slots: Sequence[tuple[int, str, tuple[int, ...]]],
        window: list[list[int]],
        next_slot: int,
        cap: int,
    ) -> int:
        open_names = {slots[s_idx][1] for s_idx, _pos in window}
        while len(window) < cap and next_slot < len(slots):
            cand_name = slots[next_slot][1]
            if cand_name in open_names and window:
                break
            window.append([next_slot, 0])
            open_names.add(cand_name)
            next_slot += 1
        return next_slot

    def _fill_window(self) -> None:
        self._next_slot = self._fill_window_state(
            self._epoch_slots,
            self._window,
            self._next_slot,
            self.effective_window,
        )

    def _choose_window_index(
        self,
        *,
        epoch: int,
        cursor: int,
        slots: Sequence[tuple[int, str, tuple[int, ...]]],
        window: Sequence[Sequence[int]],
    ) -> int:
        if len(window) <= 1:
            return 0
        step_seed = (
            self.identity.seed * 0x9E3779B97F4A7C15
            + self.identity.dp_rank * 0xBF58476D1CE4E5B9
            + epoch * 0x94D049BB133111EB
            + cursor * 0xD6E8FEB86659FD93
        ) & 0xFFFFFFFFFFFFFFFF
        draw_rng = random.Random(step_seed)
        rem_counts = [len(slots[s_idx][2]) - pos for s_idx, pos in window]
        total_rem = sum(rem_counts)
        target = draw_rng.randrange(total_rem)
        acc = 0
        for idx, count in enumerate(rem_counts):
            acc += count
            if target < acc:
                return idx
        return len(window) - 1

    def _build_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self.cursor = 0
        if self.shuffle_mode == "global":
            self._order = []
            self._order = self._order_for_epoch(epoch)
            self._epoch_slots = []
            self._next_slot = 0
            self._window = []
        else:
            self._order = []
            self._epoch_slots = []
            self._epoch_slots = self._slots_for_epoch(epoch)
            self._next_slot = 0
            self._window = []
            self._fill_window()

    def next_row(self) -> IndexRow:
        if self.shuffle_mode == "global":
            if self.cursor >= len(self._order):
                self._build_epoch(self.epoch + 1)
            row = self.rows[self._order[self.cursor]]
            self.cursor += 1
            return row

        if not self._window and self._next_slot >= len(self._epoch_slots):
            self._build_epoch(self.epoch + 1)
        self._fill_window()
        w_idx = self._choose_window_index(
            epoch=self.epoch,
            cursor=self.cursor,
            slots=self._epoch_slots,
            window=self._window,
        )
        slot_idx, pos = self._window[w_idx]
        _g_slot, shard_name, row_indices = self._epoch_slots[slot_idx]
        row = self.rows[row_indices[pos]]
        pos += 1
        self.cursor += 1
        if pos >= len(row_indices):
            self._window.pop(w_idx)
            self._completed_shards.append(shard_name)
            self._fill_window()
        else:
            self._window[w_idx][1] = pos
        return row

    def active_shards(self) -> list[str]:
        """Return currently open ``.tar`` shard paths in the active shard window."""
        if self.shuffle_mode != "shard_window":
            return []
        out: list[str] = []
        seen: set[str] = set()
        for s_idx, _pos in self._window:
            sname = self._epoch_slots[s_idx][1]
            if sname not in seen:
                seen.add(sname)
                out.append(sname)
        return out

    def pop_completed_shards(self) -> list[str]:
        """Return and clear shard paths that reached 100% consumption since the last poll."""
        if not self._completed_shards:
            return []
        done = list(self._completed_shards)
        self._completed_shards.clear()
        return done

    def peek_upcoming_rows(self, count: int) -> list[IndexRow]:
        """Inspect upcoming ``count`` rows from the current cursor without mutating state."""
        limit = max(0, int(count))
        if limit == 0:
            return []
        if self.shuffle_mode == "global":
            result: list[IndexRow] = []
            ep = self.epoch
            cur = self.cursor
            order = self._order_for_epoch(ep)
            while len(result) < limit:
                if cur >= len(order):
                    ep += 1
                    order = self._order_for_epoch(ep)
                    cur = 0
                result.append(self.rows[order[cur]])
                cur += 1
            return result

        result_sw: list[IndexRow] = []
        ep = self.epoch
        cur = self.cursor
        slots = self._slots_for_epoch(ep)
        next_slot = self._next_slot
        window = [[s_idx, pos] for s_idx, pos in self._window]
        cap = self.effective_window
        while len(result_sw) < limit:
            if not window and next_slot >= len(slots):
                ep += 1
                cur = 0
                slots = self._slots_for_epoch(ep)
                next_slot = 0
            next_slot = self._fill_window_state(slots, window, next_slot, cap)
            w_idx = self._choose_window_index(epoch=ep, cursor=cur, slots=slots, window=window)
            s_idx, pos = window[w_idx]
            row_indices = slots[s_idx][2]
            result_sw.append(self.rows[row_indices[pos]])
            pos += 1
            cur += 1
            if pos >= len(row_indices):
                window.pop(w_idx)
                next_slot = self._fill_window_state(slots, window, next_slot, cap)
            else:
                window[w_idx][1] = pos
        return result_sw

    def peek_upcoming_shards(self, max_shards: int) -> list[str]:
        """Return the next ``max_shards`` distinct shard paths in deterministic cursor order."""
        target = max(0, int(max_shards))
        if target == 0:
            return []
        if self.shuffle_mode == "global":
            shards: list[str] = []
            seen: set[str] = set()
            ep = self.epoch
            cur = self.cursor
            order = self._order_for_epoch(ep)
            max_scan = max(len(self.rows) * 2, target * 32)
            scanned = 0
            while len(shards) < target and scanned < max_scan:
                if cur >= len(order):
                    ep += 1
                    order = self._order_for_epoch(ep)
                    cur = 0
                shard = self.rows[order[cur]].shard
                if shard not in seen:
                    seen.add(shard)
                    shards.append(shard)
                cur += 1
                scanned += 1
            return shards

        shards_sw: list[str] = []
        seen_sw: set[str] = set()
        for s_idx, _pos in self._window:
            sname = self._epoch_slots[s_idx][1]
            if sname not in seen_sw:
                seen_sw.add(sname)
                shards_sw.append(sname)
                if len(shards_sw) >= target:
                    return shards_sw

        ep = self.epoch
        slots = self._epoch_slots
        slot_cur = self._next_slot
        max_epochs = 4
        epochs_scanned = 0
        while len(shards_sw) < target and epochs_scanned < max_epochs:
            while slot_cur < len(slots) and len(shards_sw) < target:
                sname = slots[slot_cur][1]
                if sname not in seen_sw:
                    seen_sw.add(sname)
                    shards_sw.append(sname)
                slot_cur += 1
            if len(shards_sw) >= target:
                break
            ep += 1
            slots = self._slots_for_epoch(ep)
            slot_cur = 0
            epochs_scanned += 1
            # A short lookahead may cover only part of the next window. Prioritize
            # its actual first draw without advancing the live sampler.
            if epochs_scanned == 1 and slots:
                window: list[list[int]] = []
                self._fill_window_state(slots, window, 0, self.effective_window)
                first = self._choose_window_index(epoch=ep, cursor=0, slots=slots, window=window)
                sname = slots[window[first][0]][1]
                if sname not in seen_sw:
                    seen_sw.add(sname)
                    shards_sw.append(sname)
        return shards_sw

    def state_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": "solar_video.sampler.v1",
            "shuffle_mode": self.shuffle_mode,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "dp_rank": self.identity.dp_rank,
            "dp_world_size": self.identity.dp_world_size,
            "seed": self.identity.seed,
        }
        if self._rotation_state is not None:
            payload["source_rotation"] = deepcopy(self._rotation_state)
        if self.shuffle_mode == "shard_window":
            payload["active_shard_window"] = self.active_shard_window
            payload["next_slot"] = self._next_slot
            payload["window"] = [[int(s_idx), int(pos)] for s_idx, pos in self._window]
        return payload

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("schema") != "solar_video.sampler.v1":
            raise ValueError(f"unsupported sampler checkpoint schema: {state.get('schema')!r}")
        if state.get("source_rotation") != self._rotation_state or (
            self._rotation_state is not None and state.get("seed") != self.identity.seed
        ):
            raise ValueError("source rotation, resolution weights, seed or index changed on resume")
        saved_mode = _normalize_shuffle_mode(str(state.get("shuffle_mode", "global")))
        if saved_mode != self.shuffle_mode:
            raise ValueError(
                f"sampler shuffle_mode mismatch on resume: checkpoint has {saved_mode!r}, "
                f"stream configured with {self.shuffle_mode!r}"
            )
        epoch = int(state["epoch"])
        cursor = int(state["cursor"])
        saved_dp = state.get("dp_rank")
        saved_dp_world = state.get("dp_world_size")
        same_dp = (saved_dp is None or int(saved_dp) == self.identity.dp_rank) and (
            saved_dp_world is None or int(saved_dp_world) == self.identity.dp_world_size
        )
        self._completed_shards.clear()

        if self.shuffle_mode == "global":
            self._build_epoch(epoch)
            if not same_dp:
                eff_cursor = min(max(0, cursor), len(self._order))
                self.cursor = eff_cursor
                return
            if not (0 <= cursor <= len(self._order)):
                raise ValueError(f"sampler cursor {cursor} outside epoch length {len(self._order)}")
            self.cursor = cursor
            return

        if "active_shard_window" in state:
            saved_win = int(state["active_shard_window"])
            if saved_win < 1:
                raise ValueError(f"invalid checkpoint active_shard_window={saved_win}")
            self.active_shard_window = saved_win

        self._build_epoch(epoch)
        total_epoch_samples = sum(len(x[2]) for x in self._epoch_slots)
        if not same_dp:
            eff_cursor = min(max(0, cursor), total_epoch_samples)
            for _ in range(eff_cursor):
                self.next_row()
            self._completed_shards.clear()
            return
        if not (0 <= cursor <= total_epoch_samples):
            raise ValueError(
                f"shard_window cursor {cursor} outside epoch sample count {total_epoch_samples}"
            )

        if "window" in state and "next_slot" in state:
            next_slot = int(state["next_slot"])
            if not (0 <= next_slot <= len(self._epoch_slots)):
                raise ValueError(
                    f"shard_window next_slot {next_slot} outside [0, {len(self._epoch_slots)}]"
                )
            restored_window: list[list[int]] = []
            seen_slots: set[int] = set()
            for entry in state["window"]:
                if not isinstance(entry, Sequence) or len(entry) != 2:
                    raise ValueError(f"malformed shard_window state entry: {entry!r}")
                s_idx, pos = int(entry[0]), int(entry[1])
                if not (0 <= s_idx < next_slot):
                    raise ValueError(f"window slot {s_idx} outside opened range [0, {next_slot})")
                if s_idx in seen_slots:
                    raise ValueError(f"duplicate slot {s_idx} in shard_window checkpoint")
                seen_slots.add(s_idx)
                slot_len = len(self._epoch_slots[s_idx][2])
                if not (0 <= pos < slot_len):
                    raise ValueError(f"window slot {s_idx} position {pos} outside [0, {slot_len})")
                restored_window.append([s_idx, pos])

            closed_consumed = sum(
                len(self._epoch_slots[idx][2]) for idx in range(next_slot) if idx not in seen_slots
            )
            open_consumed = sum(pos for _s_idx, pos in restored_window)
            if closed_consumed + open_consumed != cursor:
                raise ValueError(
                    f"inconsistent shard_window checkpoint: cursor={cursor} != "
                    f"consumed={closed_consumed + open_consumed}"
                )
            self._next_slot = next_slot
            self._window = restored_window
            self.cursor = cursor
            self._fill_window()
        else:
            for _ in range(cursor):
                self.next_row()
            self._completed_shards.clear()


class ShardWindowSampler(CanonicalSampler):
    """Convenience wrapper constructing :class:`CanonicalSampler` in ``shard_window`` mode."""

    def __init__(
        self,
        rows: Sequence[IndexRow],
        *,
        identity: ReaderIdentity | None = None,
        active_shard_window: int = DEFAULT_ACTIVE_SHARD_WINDOW,
        unique_sources: bool = False,
        rotate_sources: bool = False,
        resolution_weights: tuple[int, ...] = (),
    ) -> None:
        super().__init__(
            rows,
            identity=identity,
            shuffle_mode="shard_window",
            active_shard_window=active_shard_window,
            unique_sources=unique_sources,
            rotate_sources=rotate_sources,
            resolution_weights=resolution_weights,
        )


__all__ = [
    "DEFAULT_ACTIVE_SHARD_WINDOW",
    "SUPPORTED_SHUFFLE_MODES",
    "CanonicalSampler",
    "ReaderIdentity",
    "ShardWindowSampler",
]
