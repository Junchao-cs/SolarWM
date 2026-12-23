"""Independent loss/gradient checks for coupled flow and partial audio supervision."""

import pytest

from solar.training.joint_flow import joint_flow_matching_loss


def test_fractional_audio_validity_and_gradient_match_weighted_mse():
    torch = pytest.importorskip("torch")
    clean = (torch.ones(1, 2), torch.tensor([[[[1.0], [3.0], [100.0]]]]))
    noise = tuple(torch.zeros_like(x) for x in clean)
    parameter = torch.tensor(0.0, requires_grad=True)
    calls = []

    def velocity(state, times):
        calls.append((state, times))
        return tuple(parameter.expand_as(x) for x in state)

    total, video, audio = joint_flow_matching_loss(
        velocity=velocity,
        clean=clean,
        noise=noise,
        time=torch.tensor(0.5),
        audio_valid=torch.tensor([[[[1.0], [0.5], [0.0]]]]),
        audio_scale=2.0,
        audio_weight=0.3,
    )
    assert len(calls) == 1
    assert video.item() == 1
    assert audio.item() == pytest.approx((1 + 0.5 * 9) / 1.5)
    total.backward()
    assert parameter.grad.item() == pytest.approx(-2 + 0.6 * (-2 - 3) / 1.5)
    assert calls[0][1][0].item() == pytest.approx(1 / 13)
    assert calls[0][1][1].item() == pytest.approx(1 / 4)


def test_unrecorded_diffusion_samples_do_not_rescale_supervised_anyflow_to_zero():
    torch = pytest.importorskip("torch")
    from solar.training.anyflow import adaptive_rescale_non_diffusion_losses

    loss = torch.tensor([8.0], requires_grad=True)
    gathers = iter(
        [torch.tensor([0.0, 8.0]), torch.tensor([True, False]), torch.tensor([False, True])]
    )
    result = adaptive_rescale_non_diffusion_losses(
        loss,
        torch.tensor([False]),
        valid_samples=torch.tensor([True]),
        gather_fn=lambda _: next(gathers),
    )
    assert result.item() == 8.0
    result.sum().backward()
    assert loss.grad.item() == 1.0
