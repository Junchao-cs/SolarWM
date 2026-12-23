"""Independent joint finite-map identities and cross-modal chain derivatives."""

import pytest

from solar.training.anyflow import apply_timestep_shift, gaussian_timestep_weights
from solar.training.joint_anyflow import joint_anyflow_loss


def test_constant_exact_velocity_has_zero_joint_anyflow_residual():
    torch = pytest.importorskip("torch")
    clean = (torch.tensor([[[1.0], [2.0]]]), torch.tensor([[[[3.0], [4.0]]]]))
    noise = tuple(torch.zeros_like(x) for x in clean)

    def velocity(state, t, r):
        return tuple(c - n for c, n in zip(clean, noise, strict=True))

    result = joint_anyflow_loss(
        velocity,
        clean,
        noise,
        torch.tensor([0.6]),
        torch.tensor([0.2]),
        torch.tensor([False]),
        audio_valid=torch.ones(1, 1, 2, 1),
        audio_scale=1,
        audio_weight=0.3,
        epsilon=0.1,
    )
    assert all(x.item() == 0 for x in result)


def test_cross_modal_finite_difference_matches_analytic_chain_derivative():
    torch = pytest.importorskip("torch")
    # Scalar coupled field: u_v=p*x_v+q*x_a, u_a=r*x_v+s*x_a (noise-ward).
    p, q, r, s = 0.2, 0.3, 0.4, 0.1
    clean = (
        torch.tensor([[[1.0]]], dtype=torch.float64),
        torch.tensor([[[[2.0]]]], dtype=torch.float64),
    )
    noise = (
        torch.tensor([[[-0.5]]], dtype=torch.float64),
        torch.tensor([[[[0.25]]]], dtype=torch.float64),
    )
    t = torch.tensor([0.61], dtype=torch.float64)
    end = torch.tensor([0.2], dtype=torch.float64)
    parameter = torch.tensor(1.0, requires_grad=True, dtype=torch.float64)
    calls = []

    def velocity(state, times, ends):
        v, a = state[0].reshape(()), state[1].reshape(())
        uv, ua = parameter * (p * v + q * a), parameter * (r * v + s * a)
        calls.append((torch.is_grad_enabled(), v.item(), a.item()))
        return -uv.reshape_as(state[0]), -ua.reshape_as(state[1])

    total, vl, al = joint_anyflow_loss(
        velocity,
        clean,
        noise,
        t,
        end,
        torch.tensor([False]),
        audio_valid=torch.ones(1, 1, 1, 1),
        audio_scale=1.0,
        audio_weight=0.3,
        epsilon=0.5,
    )
    sigmas = [apply_timestep_shift(t, k) for k in (12.0, 3.0)]
    dest = [apply_timestep_shift(end, k) for k in (12.0, 3.0)]
    x = [
        ((1 - sigma) * c.reshape(()) + sigma * n.reshape(())).item()
        for sigma, c, n in zip(sigmas, clean, noise, strict=True)
    ]
    uv, ua = p * x[0] + q * x[1], r * x[0] + s * x[1]
    gp = [k / (1 + (k - 1) * t.item()) ** 2 for k in (12.0, 3.0)]
    derivatives = [p * uv * gp[0] + q * ua * gp[1], r * uv * gp[0] + s * ua * gp[1]]
    residuals = [
        u + (sigma.item() - e.item()) / g * d - (n - c).item()
        for u, sigma, e, g, d, c, n in zip(
            (uv, ua), sigmas, dest, gp, derivatives, clean, noise, strict=True
        )
    ]
    expected = [
        res**2 * gaussian_timestep_weights(sigma * 1000, shift=k).item()
        for res, sigma, k in zip(residuals, sigmas, (12.0, 3.0), strict=True)
    ]
    assert vl.item() == pytest.approx(expected[0], rel=2e-3, abs=1e-6)
    assert al.item() == pytest.approx(expected[1], rel=2e-3, abs=1e-6)
    total.backward()
    assert torch.isfinite(parameter.grad)
    assert [x[0] for x in calls] == [False, False, False, True]
    assert calls[1][1] != calls[2][1] and calls[1][2] != calls[2][2]
