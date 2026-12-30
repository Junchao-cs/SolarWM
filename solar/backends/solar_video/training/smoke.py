"""Exhaustive token census and one real longest-prefix update for SCTF."""

from __future__ import annotations

import torch

from solar.backends.solar_video.data.packing import PackedPreencodedStream, PackedSampleBatch
from solar.errors import DataContractError

from .integrity import coordinated, rank_world


def largest_window(stream: PackedPreencodedStream, probability: float):
    """Score each eligible row and mode at its final group, the longest legal prefix."""
    base = stream.base_stream
    encoder = base.text_encoder
    rank, world = rank_world()
    modes = (["i2va"] if probability < 1 else []) + (["t2va"] if probability > 0 else [])

    class Counter:
        def encode(self, text, *, image):
            n = encoder.count_tokens(text, image=image)
            return torch.zeros(n, 1), torch.ones(n, dtype=torch.long)

    def scan():
        best = None
        try:
            if hasattr(encoder, "count_tokens"):
                base.text_encoder = Counter()
            for i in range(rank, len(base.rows), world):
                row = base.rows[i]
                budget = stream._budget({"resolution": row.resolution})
                for mode in modes:
                    sample = base.read_row(row, cond_mode=mode)
                    k = len(sample.segments.video_ends) - 1
                    cost = stream._score_sample(sample, sampled_chunk=k)
                    if cost > budget:
                        raise DataContractError(
                            f"{row.sample_id!r} ({mode}) needs {cost} tokens, budget {budget}"
                        )
                    candidate = (cost, i, mode, k, budget)
                    if best is None or candidate > best:
                        best = candidate
                    del sample
        finally:
            base.text_encoder = encoder
        return best

    candidates = coordinated(scan, "largest window scan")
    cost, i, mode, k, budget = max(c for c in candidates if c is not None)
    sample = base.read_row(base.rows[i], cond_mode=mode)
    if stream._score_sample(sample, sampled_chunk=k) != cost:
        raise DataContractError("Online encoder token count disagrees with the smoke scan")
    pack = PackedSampleBatch(
        (sample,), (cost,), cost, budget, budget if stream.pad_to_max_tokens else None, (k,)
    )
    return pack, dict(
        smoke_windows_scanned=len(base.rows) * len(modes),
        smoke_sample=sample.sample_id,
        smoke_mode=mode,
        smoke_target=k,
        smoke_tokens=cost,
        smoke_budget=budget,
    )
