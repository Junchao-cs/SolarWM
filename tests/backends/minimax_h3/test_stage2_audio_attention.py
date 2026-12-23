"""Independent visibility/backward oracle and native AV rotary-clock checks."""

from __future__ import annotations

import pytest

from solar.backends.minimax_h3.joint_layout import CLEAN, CONDITION, NOISY, audio_edge


def test_joint_sgf_visibility_and_gradients_match_dense_w6(monkeypatch):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3 import stage2_audio_attention as module

    spec = module.build_joint_sgf_layout([1], chunk_index=None, height=2, width=2, device="cpu")
    packed = spec.packed
    control = module.JointSGFAttention(
        spec, torch.eye(4).repeat(1, 51, 1, 1), torch.eye(3).repeat(1, 51, 1, 1)
    )
    control = control.prepare_rotaries(lambda positions: (positions, positions))
    monkeypatch.setattr(
        module, "prope_qkv_separate", lambda q, k, v, **kw: (q, k, v, lambda out: out)
    )
    q, k, v = [torch.randn(1, len(packed.tags), 1, 128, requires_grad=True) for _ in range(3)]

    def attend(q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)

    got = control.attend(q, k, v, layer=0, apply_rotary=lambda x, *r: x, attend=attend)
    qr, kr = packed.roles[:, None], packed.roles[None]
    qc, kc = packed.chunks[:, None], packed.chunks[None]
    visible = (
        (kr == CONDITION)
        | ((qr != CONDITION) & (kr == CLEAN) & (qc - kc >= 1) & (qc - kc <= 5))
        | ((qr == kr) & (qc == kc))
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=visible
    ).transpose(1, 2)
    torch.testing.assert_close(got, expected, rtol=2e-5, atol=2e-6)
    grad = torch.randn_like(got)
    actual_grads = torch.autograd.grad((got * grad).sum(), (q, k, v), retain_graph=True)
    expected_grads = torch.autograd.grad((expected * grad).sum(), (q, k, v))
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-6)
    # W6 applies to clean AV too, so cached clean context equals parallel replay.
    for role in (CLEAN, NOISY):
        query = (packed.roles == role) & (packed.chunks == 6)
        retired = (packed.roles == CLEAN) & (packed.chunks == 0)
        assert not visible[query][:, retired].any()
    assert not (visible & (kc > qc)).any()


@pytest.mark.parametrize("chunk", [0, 5, 6, 7, 9])
def test_rollout_and_replay_rebase_audio_and_video_on_one_fractional_clock(chunk):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.stage2_audio_attention import (
        JointSGFAttention,
        build_joint_sgf_layout,
    )

    specs = [
        build_joint_sgf_layout([1, 0, 1], chunk_index=i, height=2, width=2, device="cpu")
        for i in (None, chunk)
    ]
    controls = [JointSGFAttention(s, None, None).prepare_rotaries(lambda p: (p, p)) for s in specs]
    torch.testing.assert_close(
        controls[0].window_rotaries[chunk][0], controls[1].window_rotaries[chunk][0], rtol=0, atol=0
    )
    first = max(0, chunk - 5)
    positions = controls[1].window_rotaries[chunk][0]
    lengths = [5 + 2 * (audio_edge(i + 1) - audio_edge(i)) for i in range(first, chunk + 1)]
    segments = positions.split(lengths)
    for i, segment in zip(range(first, chunk + 1), segments, strict=True):
        torch.testing.assert_close(
            segment[0, 0], torch.tensor(3 + (i - first) * 85 / 3, dtype=torch.float64)
        )
        steps = audio_edge(i + 1) - audio_edge(i)
        expected = (
            3 + torch.arange(audio_edge(i), audio_edge(i + 1), dtype=torch.float64) - first * 85 / 3
        )
        torch.testing.assert_close(segment[5 : 5 + steps, 0], expected)
        torch.testing.assert_close(segment[5 + steps :, 0], expected)
    packed = specs[1].packed
    # Every output modality keeps channel/frame-major order despite joint packing.
    assert len(packed.video_indices) == 6
    assert len(packed.audio_indices) == 2 * (audio_edge(chunk + 1) - audio_edge(chunk))
    assert packed.camera_frames.tolist() == [0, *range(chunk * 5 + 1, chunk * 5 + 6)]
