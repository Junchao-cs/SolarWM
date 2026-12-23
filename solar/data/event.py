"""Optional event annotations, independent of model packing and source sampling."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from solar.errors import DataContractError


@dataclass(frozen=True)
class EventCondition:
    """Semantic E features with a structured onset, quantized to one absolute chunk."""

    embeddings: Any
    frame: int
    identity: str

    def chunk_index(self, *, source_frames: Sequence[int], frames_per_block: int) -> int:
        if (
            type(self.frame) is not int
            or type(frames_per_block) is not int
            or frames_per_block <= 0
        ):
            raise DataContractError("event frame and block size must be integers")
        if not self.identity or len(set(source_frames)) != len(source_frames):
            raise DataContractError("event requires an identity and unique source frames")
        try:
            offset = tuple(source_frames).index(self.frame)
        except ValueError as exc:
            raise DataContractError("event frame lies outside its encoded window") from exc
        return offset // frames_per_block


def event_frame(*, annotation: Mapping[str, Any]) -> int:
    """Use an observed point, or the left bound of a declared uncertain interval.

    Follows SolarEvent's observed-point-else-left-bound-v1 contract at 2c89f326.
    The original annotation remains in the index; this is a conditioning time,
    not a new claim that a coarse onset was observed exactly.
    """
    timing = annotation.get("timing") or {}
    if not isinstance(timing, Mapping):
        raise DataContractError("event timing must be a mapping")
    if annotation.get("timing_precision") in {"onset_interval", "coarse_window"}:
        for name in ("onset_range_frames", "resolved_window_frames"):
            bounds = timing.get(name)
            if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                lo, hi = bounds
                if type(lo) is int and type(hi) is int and 0 <= lo <= hi:
                    return lo
        lo, hi = timing.get("start_frame"), timing.get("end_frame")
        if type(lo) is int and lo >= 0 and (hi is None or (type(hi) is int and hi >= lo)):
            return lo
        raise DataContractError("event interval has no valid left bound")
    for name in ("primary_frame", "model_frame", "first_positive_frame", "start_frame"):
        frame = timing.get(name)
        if type(frame) is int and frame >= 0:
            return frame
    raise DataContractError("event has no structured onset")
