"""Original H3 camera arithmetic for the two non-audio SGF backends."""

from contextlib import contextmanager
from functools import partial

from solar.backends.minimax_h3.torch_prope import (
    _prepare_suffix_transforms,
    logd4_relative_viewmats,
    prope_qkv_separate as upstream_prope,
)


def prope_qkv_separate(q, k, v, *, query_viewmats, query_K, key_viewmats, key_K):
    """Cast before logd4 and SE(3), as in the original cached H3 attention."""
    import torch

    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("H3 cached PRoPE requires BHSD queries and equal BHSD keys/values")
    if q.shape[:2] != k.shape[:2] or q.shape[-1] != 128 or k.shape[-1] != 128:
        raise ValueError("H3 cached PRoPE requires matching batch/heads and head_dim=128")
    apply_q, _, apply_output = _prepare_suffix_transforms(
        viewmats=logd4_relative_viewmats(query_viewmats.to(q.dtype)), Ks=query_K.to(q.dtype)
    )
    _, apply_kv, _ = _prepare_suffix_transforms(
        viewmats=logd4_relative_viewmats(key_viewmats.to(k.dtype)), Ks=key_K.to(k.dtype)
    )

    def suffix(features, transform):
        return torch.cat((features[..., :96], transform(features[..., 96:128])), dim=-1)

    return (
        suffix(q, apply_q),
        suffix(k, apply_kv),
        suffix(v, apply_kv),
        partial(suffix, transform=apply_output),
    )


@contextmanager
def original_camera(attention):
    """Bind only the calling SGF module's alias, never the shared or audio PRoPE."""
    if attention.prope_qkv_separate is not upstream_prope:
        raise RuntimeError("SGF camera projection already bound")
    attention.prope_qkv_separate = prope_qkv_separate
    try:
        yield
    finally:
        attention.prope_qkv_separate = upstream_prope
