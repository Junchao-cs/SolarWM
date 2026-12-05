"""Read the four Memory compiler receipts from this deployment, never from its cache."""
import json
import math
import statistics
import threading
import time
from pathlib import Path


PHASES = ("dynamic-d0", "derived-fill", "reuse", "refresh")


def _duration(row):
    seconds = row["seconds"]
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid compiler duration")
    return seconds


def _read_rank(root, rank):
    fill, query = root / f"d0-rank{rank}", root / f"query-rank{rank}"
    starts, durations = {}, {}
    for phase in PHASES:
        folder = fill if phase == PHASES[0] else query
        try:
            starts[phase] = (folder / (phase + "-fx.py")).stat().st_mtime
        except FileNotFoundError:
            pass
    try:
        raw = (fill / "compile.json").read_bytes()
    except FileNotFoundError:
        raw = b""
    # The compiler writes directly to this file, not via rename.
    if raw:
        try:
            receipt = json.loads(raw)
        except json.JSONDecodeError:
            return starts, durations, False
        if receipt.get("calls") != 1:
            raise ValueError("Unexpected D0 compile count")
        durations[PHASES[0]] = _duration(receipt)
    try:
        with (query / "events.jsonl").open("rb") as stream:
            data = stream.read(16385)
    except FileNotFoundError:
        data = b""
    if len(data) > 16384:
        raise ValueError("Unexpected query log size")
    for line in data.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            return starts, durations, False
        event = json.loads(line)
        phase = event["phase"]
        if event["rank"] != rank or phase not in PHASES[1:] or phase in durations:
            raise ValueError("Unexpected query compiler event")
        durations[phase] = _duration(event)
    # A start and return may straddle our reads. Re-sample, do not infer readiness.
    return starts, durations, durations.keys() <= starts.keys()


class PreparationProgress:
    def __init__(self, root, deployment, ranks=8):
        self.root, self.deployment, self.ranks = Path(root), deployment, ranks
        if self.root.name != deployment:
            raise ValueError("Compiler directory does not match deployment")
        self.lock = threading.Lock()
        self.cached, self.checked = None, -math.inf

    def snapshot(self):
        with self.lock:
            clock = time.monotonic()
            if self.cached is not None and clock - self.checked < 2:
                return dict(self.cached)
            now = time.time()
            row = dict(deployment_id=self.deployment, supported=True, observed_at=now,
                       total=len(PHASES), ranks=self.ranks, estimate_scope="dit_compilation_only",
                       remaining_low_s=None, remaining_high_s=None, error=None)
            try:
                records = [_read_rank(self.root, rank) for rank in range(self.ranks)]
                done = {p for p in PHASES if all(p in d for _, d, _ in records)}
                pending = next((p for p in PHASES if p not in done and
                                any(p in s for s, _, _ in records)), None)
                elapsed = max([0] + [now-s[pending] for s, _, _ in records if pending in s])
                stamps = [t + d.get(p, 0) for s, d, _ in records for p, t in s.items()]
                caught_up = all(ok for _, _, ok in records)
                row.update(completed=len(done), completed_by_rank=[len(d) for _, d, _ in records],
                           current_phase=PHASES.index(pending)+1 if pending else None,
                           operation=pending, phase_elapsed_s=elapsed, caught_up=caught_up,
                           last_event_age_s=max(0, now-max(stamps)) if stamps else None, overdue=False)
                if caught_up and 2 <= len(done) < len(PHASES):
                    # Whole-cohort wall spans, not the sum of parallel rank times.
                    spans = [max(s[p]+d[p] for s, d, _ in records) -
                             min(s[p] for s, _, _ in records) for p in done]
                    typical = statistics.median(spans)
                    left = len(PHASES)-len(done)
                    row["overdue"] = elapsed > max(spans)*1.75
                    if not row["overdue"] and typical > 0:
                        row["remaining_low_s"] = max(0, .75*min(spans)*left-elapsed)
                        row["remaining_high_s"] = max(0, 1.35*max(spans)*left-elapsed)
            except (OSError, ValueError, KeyError, TypeError) as error:
                row.update(error=str(error), caught_up=False)
            self.cached, self.checked = row, clock
            return dict(row)
