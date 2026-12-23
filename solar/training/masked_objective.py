"""Feature MSE with fractional validity and update-wide supervision scaling.

Weights describe valid observations, not model receptive fields.
The conditional velocity objective follows Flow Matching (arXiv:2210.02747,
Section 4); missing supervision is excluded from its empirical mean. The caller
owns modality layout and distributed sample ownership.
"""

from __future__ import annotations

import math
from typing import Any


def masked_feature_mse(*, prediction: Any, target: Any, weights: Any) -> Any:
    """Mean squared error over valid elements; empty masks retain a zero gradient."""

    import torch

    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes differ")
    weight = weights.to(device=prediction.device, dtype=torch.float32).expand_as(prediction)
    if not bool(torch.isfinite(weight).all()) or bool(((weight < 0) | (weight > 1)).any()):
        raise ValueError("validity weights must be finite and in [0,1]")
    residual = torch.where(weight > 0, prediction.float() - target.float(), 0.0)
    denominator = weight.sum()
    return (residual.square() * weight).sum() / torch.where(denominator > 0, denominator, 1.0)


def supervised_mean_scale(*, sample_count: float, supervised_weight: float) -> float:
    """Correct a sample-mean backward to a mean over supervised samples only."""

    if not math.isfinite(sample_count) or sample_count <= 0:
        raise ValueError("sample count must be positive and finite")
    if not math.isfinite(supervised_weight) or supervised_weight < 0:
        raise ValueError("supervised weight must be nonnegative and finite")
    return sample_count / supervised_weight if supervised_weight else 0.0
