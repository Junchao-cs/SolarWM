"""Use upstream retrieval, W6 time coordinates and camera lookup unchanged."""

import torch

from solar.backends.minimax_h3.torch_prope import prope_matrices


def matrices(pair):
    return prope_matrices(*pair, translation_transform="linear_d32", output_dtype=torch.bfloat16)


def prepare(parent, base, inputs, spec, window):
    conditioned, extended, cls = parent._condition_chunk(inputs, spec)
    plan = cls(
        extended,
        conditioned.views,
        conditioned.intrinsics,
        camera_translation_transform="linear_d32",
        local_window_camera=False,
        sink_video_latents=3,
    ).prepare_rotaries(base.rope)
    _, j, prefix, stop = extended.segments[-1]
    n = len(extended.packed.tags) - stop
    end = len(plan.key_rotary[0]) - n
    history = end - stop
    if (
        n not in (2016, 5040)
        or end + n > window.positioned.size(3)
        or len(plan.condition_keys) != prefix + 3024 + 5 * 5040 + n
    ):
        raise ValueError("Unexpected joint retrieval layout")

    # Keep upstream batch sizes when building matrices. Slicing before the
    # FP32 products can round otherwise identical BF16 camera values differently.
    qm, _, om = matrices(plan.query_cameras)
    _, km, _ = matrices(plan.key_cameras)
    qc, qs = (x.to(torch.bfloat16) for x in plan.query_rotary)
    kc, ks = (x.to(torch.bfloat16) for x in plan.key_rotary)
    av = (
        j,
        prefix,
        stop,
        j - 5,
        history,
        (qc[prefix:stop], qs[prefix:stop]),
        (kc[:end], ks[:end]),
        (qm[:, prefix:stop], km[:, :end], om[:, prefix:stop]),
    )
    transforms, av_end = window.prepare(av)
    bank = (qc[stop:], qs[stop:], qm[:, stop:], km[:, end:], om[:, stop:], plan.condition_keys)
    return transforms, av_end + n, bank, conditioned.anchor[:, 1008:], extended.packed.tags[stop:]
