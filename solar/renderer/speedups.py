"""Install opt-in SolarRenderer training kernels on this model's blocks."""

from __future__ import annotations

import os
from functools import partial
from typing import Any


def configure_training_kernels(transformer: Any) -> None:
    if os.environ.get("SOLAR_HOPPER_ATTENTION") == "1":
        from solar.backends.minimax_h3.fsdp import _attention_ops

        from .hopper_attention import attention, initialize

        initialize()
        _attention_ops.cache_clear()
        for block in transformer.transformer_blocks:
            block.attn._renderer_dense_attention = attention
    if os.environ.get("SOLAR_FUSED_ADALN") == "1":
        from .fused_adaln import install

        install(transformer)
    if os.environ.get("SOLAR_FUSED_QK_ROPE") == "1":
        from .fused_qk_rope import install as install_qk_rope

        install_qk_rope(transformer)
    if os.environ.get("SOLAR_SP_PACK_B1") == "1":
        from solar.backends.minimax_h3.distributed import sequence_all_to_all

        from .sp_pack import packed_exchange

        exchange = partial(sequence_all_to_all, exchange=packed_exchange)
        for block in transformer.transformer_blocks:
            block.attn._renderer_sp_exchange = exchange
    cache = os.environ.get("SOLAR_ATTN_CPU_CACHE")
    if cache is not None:
        offload_count = int(cache)
        if not 0 <= offload_count <= len(transformer.transformer_blocks):
            raise ValueError("SOLAR_ATTN_CPU_CACHE must be between 0 and the block count")
        for index, block in enumerate(transformer.transformer_blocks):
            block._renderer_attention_offload = index < offload_count
