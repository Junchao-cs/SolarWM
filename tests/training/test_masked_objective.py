"""Masked MSE and supervised-sample normalization against independent formulas."""

import pytest

from solar.training.masked_objective import masked_feature_mse, supervised_mean_scale


def test_fractional_weights_and_empty_mask_have_correct_gradients():
    torch = pytest.importorskip("torch")
    prediction = torch.tensor([[[2.0], [4.0]]], requires_grad=True)
    weights = torch.tensor([[[0.1], [0.2]]])
    loss = masked_feature_mse(
        prediction=prediction, target=torch.zeros_like(prediction), weights=weights
    )
    expected = (4 * 0.1 + 16 * 0.2) / 0.3
    torch.testing.assert_close(loss, torch.tensor(expected))
    loss.backward()
    torch.testing.assert_close(prediction.grad, torch.tensor([[[4 / 3], [16 / 3]]]))
    prediction.grad = None
    zero = masked_feature_mse(
        prediction=prediction,
        target=torch.full_like(prediction, float("nan")),
        weights=torch.zeros_like(weights),
    )
    zero.backward()
    assert zero.item() == 0 and torch.equal(prediction.grad, torch.zeros_like(prediction))


def test_supervised_mean_is_independent_of_missing_samples():
    torch = pytest.importorskip("torch")
    parameter = torch.tensor(0.3, requires_grad=True)
    flags = [True, False, True]
    scale = supervised_mean_scale(sample_count=3, supervised_weight=2)
    losses = []
    for i, flag in enumerate(flags):
        value = (parameter - (i + 1)) ** 2
        losses.append(0.3 * scale * value * flag / 3)
    sum(losses).backward()
    expected = 0.3 * ((parameter.detach() - 1) + (parameter.detach() - 3))
    torch.testing.assert_close(parameter.grad, expected)
    assert supervised_mean_scale(sample_count=3, supervised_weight=0) == 0
