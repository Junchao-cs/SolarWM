"""Pure 3D MM-RoPE MiniMax-H3 joint audio-video DiT wrapper and synthetic reference model.

Supports native 3D MM-RoPE joint audio-video attention across:
- Stage 0.5 bidirectional dense and packed block-diagonal attention
- Stage 1 / Stage 1.5 blockwise causal segmented attention (W9 or W6) + KV cache
- Ulysses Sequence Parallelism (SP1 / SP2 / SP4 / SP8)
- Fused block AdaLN modulation, QK RMSNorm + MM-RoPE, SwiGLU, and selective AC
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from solar.backends.solar_video.distributed.sp import (
    get_sp_size,
    is_sequence_parallel_enabled,
    sequence_all_gather,
    sequence_all_to_all,
    shard_packed_sequence,
    sp_state,
)

from .anyflow import AnyFlowConditioningMixin
from .fused_ops import (
    _fused_block_forward,
    _fused_swiglu_forward,
    configure_fused_ops,
    fused_enabled,
    qk_norm_rope,
    swiglu_fused_enabled,
)
from .segmented_attention import (
    PackedDocumentPlan,
    SegmentPlan,
    fast_dense_attention,
    packed_document_attention,
    segment_attention,
)

MODALITY_NUM = 3  # 0: video, 1: text, 2: audio


@dataclass(frozen=True)
class TransformerOutput:
    sample: Any
    audio_sample: Any


@dataclass(frozen=True)
class AttentionControl:
    """Non-parameter control payload passed to block attention processors."""

    attention_mask: Any = None
    sequence_lengths: tuple[int, ...] = ()


def configure_transformer_speedups(*, fused_block: bool, fused_swiglu: bool) -> None:
    """Synchronize fused transformer block and SwiGLU patches."""

    configure_fused_ops(fused_block=fused_block, fused_swiglu=fused_swiglu)


def apply_rotary_emb(x: Any, cos: Any, sin: Any) -> Any:
    """Apply interleaved/half-split 3D MM-RoPE ``(cos, sin)`` to ``[B, S, H, D]``."""

    import torch

    cos_t = cos.to(device=x.device, dtype=x.dtype)
    sin_t = sin.to(device=x.device, dtype=x.dtype)
    if cos_t.ndim == 2:
        cos_t = cos_t.unsqueeze(0).unsqueeze(2)
        sin_t = sin_t.unsqueeze(0).unsqueeze(2)
    x1, x2 = x.float().chunk(2, dim=-1)
    c1, _ = cos_t.float().chunk(2, dim=-1)
    s1, _ = sin_t.float().chunk(2, dim=-1)
    rotated = torch.cat((x1 * c1 - x2 * s1, x1 * s1 + x2 * c1), dim=-1)
    return rotated.to(x.dtype)


def _parameter_dtype(module: Any) -> Any:
    import torch

    for param in module.parameters():
        if param.is_floating_point():
            return param.dtype
    for val in module.__dict__.values():
        if torch.is_tensor(val) and val.is_floating_point():
            return val.dtype
    return torch.bfloat16


def _run_block_sequence(
    blocks: Any,
    packed: Any,
    temb: Any,
    adaln_indices: Any,
    rotary_emb: tuple[Any, Any],
    control: Any,
    *,
    ckpt_on: bool,
    ckpt_stride: int,
    saved_attention_blocks: int,
    no_ac_blocks: int,
) -> Any:
    if not ckpt_on:
        for blk in blocks:
            packed = blk(packed, temb, adaln_indices, rotary_emb, control)
        return packed

    from torch.utils.checkpoint import checkpoint

    from solar.backends.solar_video.distributed.fsdp import selective_attention_context_fn

    num_blocks = len(blocks)
    ac_limit = max(0, num_blocks - max(0, int(no_ac_blocks)))
    saved_limit = max(0, int(saved_attention_blocks))
    attn_ctx_fn = selective_attention_context_fn() if saved_limit > 0 else None

    for idx, blk in enumerate(blocks):
        if idx < ac_limit and (idx % ckpt_stride == 0):
            if idx < saved_limit and attn_ctx_fn is not None:
                packed = checkpoint(
                    blk,
                    packed,
                    temb,
                    adaln_indices,
                    rotary_emb,
                    control,
                    use_reentrant=False,
                    context_fn=attn_ctx_fn,
                )
            else:
                packed = checkpoint(
                    blk,
                    packed,
                    temb,
                    adaln_indices,
                    rotary_emb,
                    control,
                    use_reentrant=False,
                )
        else:
            packed = blk(packed, temb, adaln_indices, rotary_emb, control)
    return packed


def run_controlled_attention(
    attn: Any,
    hidden_states: Any,
    rotary_emb: tuple[Any, Any],
    control: AttentionControl | Any,
    *,
    rotary_fn: Any = apply_rotary_emb,
) -> Any:
    """Shared 3D MM-RoPE attention execution for Diffusers H3 and synthetic H3 blocks."""

    if getattr(attn, "fused_projections", False):
        query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
    else:
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

    query = query.unflatten(-1, (attn.heads, -1))
    key = key.unflatten(-1, (attn.heads, -1))
    value = value.unflatten(-1, (attn.heads, -1))

    attn_mask = control.attention_mask if isinstance(control, AttentionControl) else control
    if isinstance(control, AttentionControl) and control.sequence_lengths:
        sp_state().sequence_lengths = control.sequence_lengths

    sp_enabled = is_sequence_parallel_enabled()
    layer_idx = int(getattr(attn, "h3_layer_index", 0))
    use_fused = fused_enabled()

    # Native 3D MM-RoPE across all head dimensions.
    if use_fused:
        query = qk_norm_rope(attn.norm_q, query, *rotary_emb, rotary_fn=rotary_fn)
        key = qk_norm_rope(attn.norm_k, key, *rotary_emb, rotary_fn=rotary_fn)
    else:
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        query = rotary_fn(query, *rotary_emb)
        key = rotary_fn(key, *rotary_emb)

    if sp_enabled:
        sp_size = get_sp_size()
        if attn.heads % sp_size != 0:
            raise RuntimeError(f"attention heads={attn.heads} not divisible by sp_size={sp_size}")
        query = sequence_all_to_all(query, scatter_dim=2, gather_dim=1)
        key = sequence_all_to_all(key, scatter_dim=2, gather_dim=1)
        value = sequence_all_to_all(value, scatter_dim=2, gather_dim=1)

    if isinstance(attn_mask, SegmentPlan):
        attended = segment_attention(query, key, value, attn_mask, layer_idx)
    elif isinstance(attn_mask, PackedDocumentPlan):
        attended = packed_document_attention(query, key, value, attn_mask)
    elif attn_mask is None:
        attended = fast_dense_attention(query.contiguous(), key.contiguous(), value.contiguous())
    else:
        import torch.nn.functional as F

        attended = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
        ).transpose(1, 2)

    if sp_enabled:
        attended = sequence_all_to_all(attended, scatter_dim=1, gather_dim=2)

    attended = attended.flatten(2, 3).to(query.dtype)
    return attn.to_out[1](attn.to_out[0](attended))


def _refine_text_segments(
    refiner: Any,
    text_embeds: Any,
    text_segment_lengths: tuple[int, ...] | None,
) -> Any:
    """Run ``token_refiner`` independently per packed sample to prevent prompt leakage."""

    import torch

    if text_segment_lengths is None or len(text_segment_lengths) <= 1:
        return refiner(text_embeds)
    segments = [int(length) for length in text_segment_lengths]
    if sum(segments) != int(text_embeds.shape[1]):
        raise ValueError(
            f"text_segment_lengths sum={sum(segments)} != encoder tokens={text_embeds.shape[1]}"
        )
    return torch.cat([refiner(seg) for seg in text_embeds.split(segments, dim=1)], dim=1)


def wrap_diffusers_minimax_h3_class() -> type[Any]:
    """Create the Diffusers-backed ``SolarVideoTransformer3DModel`` subclass."""

    import torch
    from diffusers.models.activations import SwiGLU
    from diffusers.models.transformers.transformer_minimax_h3 import (
        MINIMAX_H3_MODALITY_NUM,
        MiniMaxH3AttnProcessor,
        MiniMaxH3Transformer3DModel,
        MiniMaxH3TransformerOutput,
        _apply_rotary_emb,
    )

    from .fused_ops import _fused_block_forward, _fused_swiglu_forward

    class SolarVideoAttnProcessor(MiniMaxH3AttnProcessor):
        def __call__(
            self,
            attn: Any,
            hidden_states: torch.Tensor,
            rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
            attention_mask: Any = None,
        ) -> torch.Tensor:
            if not isinstance(attention_mask, AttentionControl):
                return super().__call__(attn, hidden_states, rotary_emb, attention_mask)
            if rotary_emb is None:
                raise ValueError("solar_video H3 attention requires native 3D MM-RoPE")
            return run_controlled_attention(
                attn,
                hidden_states,
                rotary_emb,
                attention_mask,
                rotary_fn=_apply_rotary_emb,
            )

    class SolarVideoDiffusersH3Model(AnyFlowConditioningMixin, MiniMaxH3Transformer3DModel):
        def _install_processors(self) -> None:
            for idx, block in enumerate(self.transformer_blocks):
                block.attn.set_processor(SolarVideoAttnProcessor())
                block.attn.h3_layer_index = idx
                if fused_enabled():
                    block.forward = _fused_block_forward.__get__(block)
            if swiglu_fused_enabled():
                for layer in self.modules():
                    if isinstance(layer, SwiGLU):
                        layer.forward = _fused_swiglu_forward.__get__(layer)

        @classmethod
        def from_config(
            cls, config: Any = None, return_unused_kwargs: bool = False, **kwargs: Any
        ) -> Any:
            res = super().from_config(config, return_unused_kwargs=return_unused_kwargs, **kwargs)
            if return_unused_kwargs:
                model, unused = res
                model._install_processors()
                return model, unused
            res._install_processors()
            return res

        @classmethod
        def strict_from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs: Any) -> Any:
            kwargs.pop("output_loading_info", None)
            model, info = cls.from_pretrained(
                pretrained_model_name_or_path, output_loading_info=True, **kwargs
            )
            problems = {
                k: info.get(k)
                for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
                if info.get(k)
            }
            if problems:
                raise RuntimeError(f"MiniMax-H3 checkpoint failed strict load: {problems}")
            model._install_processors()
            return model

        def forward(
            self,
            hidden_states: torch.Tensor,
            audio_hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            timestep_indices: torch.Tensor,
            token_tags: torch.Tensor,
            position_ids: torch.Tensor,
            video_indices: torch.Tensor,
            audio_indices: torch.Tensor,
            text_indices: torch.Tensor,
            return_dict: bool = True,
            *,
            r_timestep: torch.Tensor | None = None,
            attention_mask: Any = None,
            packed_sequence_parallel: bool | None = None,
            text_segment_lengths: tuple[int, ...] | None = None,
        ) -> Any:
            seq_len = int(position_ids.shape[0])
            sp_enabled = is_sequence_parallel_enabled()
            if (
                packed_sequence_parallel is not None
                and bool(packed_sequence_parallel) != sp_enabled
            ):
                raise RuntimeError(
                    f"SP flag mismatch: runtime sp_size={get_sp_size()} vs "
                    f"packed_sequence_parallel={packed_sequence_parallel}"
                )

            video_embeds = self.proj_in(hidden_states.to(_parameter_dtype(self.proj_in)))
            audio_embeds = self.audio_proj_in(
                audio_hidden_states.to(_parameter_dtype(self.audio_proj_in))
            )
            text_embeds = self.context_embedder(
                encoder_hidden_states.to(_parameter_dtype(self.context_embedder))
            )
            text_embeds = _refine_text_segments(
                self.token_refiner, text_embeds, text_segment_lengths
            )

            packed = text_embeds.new_zeros((text_embeds.shape[0], seq_len, text_embeds.shape[-1]))
            packed = packed.index_copy(1, text_indices, text_embeds)
            packed = packed.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))
            packed = packed.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))

            temb = self._time_condition(timestep, r_timestep, parameter_dtype=_parameter_dtype)
            adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

            seq_lengths: tuple[int, ...] = ()
            if sp_enabled:
                shard = shard_packed_sequence(
                    hidden_states=packed,
                    position_ids=position_ids,
                    token_tags=token_tags,
                    timestep_indices=timestep_indices,
                )
                packed = shard.hidden_states
                position_ids = shard.position_ids
                token_tags = shard.token_tags
                timestep_indices = shard.timestep_indices
                adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags
                seq_lengths = shard.sequence_lengths

            rotary_emb = self.rope(position_ids)
            control = AttentionControl(
                attention_mask=attention_mask,
                sequence_lengths=seq_lengths,
            )

            raw_stride = int(getattr(self, "_solar_video_ckpt_stride", 1) or 0)
            ckpt_on = (
                torch.is_grad_enabled()
                and bool(getattr(self, "gradient_checkpointing", False))
                and raw_stride >= 0
            )
            ckpt_stride = max(1, raw_stride) if raw_stride > 0 else 1
            saved_blocks = int(getattr(self, "_solar_video_saved_attention_blocks", 0) or 0)
            no_ac_blocks = int(getattr(self, "_solar_video_no_ac_blocks", 0) or 0)

            packed = _run_block_sequence(
                self.transformer_blocks,
                packed,
                temb,
                adaln_indices,
                rotary_emb,
                control,
                ckpt_on=ckpt_on,
                ckpt_stride=ckpt_stride,
                saved_attention_blocks=saved_blocks,
                no_ac_blocks=no_ac_blocks,
            )

            packed = self.norm_out(packed, temb, timestep_indices).to(
                _parameter_dtype(self.proj_out)
            )
            v_out = self.proj_out(packed)
            a_out = self.audio_proj_out(packed)
            if sp_enabled:
                v_out = sequence_all_gather(v_out, dim=1)
                a_out = sequence_all_gather(a_out, dim=1)
            video_output = v_out.index_select(1, video_indices)
            audio_output = a_out.index_select(1, audio_indices)
            # Even a silent DP replica must visit the sharded audio head in backward.
            # An empty sum connects the graph without reading any audio values.
            if self.training and a_out.requires_grad and self.audio_proj_out.weight.requires_grad:
                video_output = video_output + a_out[:, :0].sum()
            if not return_dict:
                return video_output, audio_output
            return MiniMaxH3TransformerOutput(sample=video_output, audio_sample=audio_output)

    return SolarVideoDiffusersH3Model


def build_synthetic_minimax_h3_model(
    *,
    hidden_size: int = 128,
    num_heads: int = 4,
    head_dim: int = 32,
    ffn_inner_dim: int = 256,
    num_main_blocks: int = 2,
    num_refiner_blocks: int = 1,
    video_patch_dim: int = 96,
    audio_dim: int = 32,
    text_dim: int = 64,
    dtype: Any = None,
) -> Any:
    """Build a standalone PyTorch transformer matching MiniMax-H3's exact module/forward contract.

    Used for fast unit tests, CI smoke pipelines, and local architecture verification
    without downloading the 33B checkpoint.
    """

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if dtype is None:
        dtype = torch.bfloat16

    class _3DRoPE(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.dim = dim
            axis_pairs = dim // 6
            rem = (dim // 2) - 2 * axis_pairs
            self.splits = (rem, axis_pairs, axis_pairs)

        def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            pos = position_ids.float()
            angles_list = []
            for axis, count in enumerate(self.splits):
                if count <= 0:
                    continue
                inv_freq = 1.0 / (
                    10000.0
                    ** (
                        torch.arange(0, count, device=pos.device, dtype=torch.float32)
                        / max(count, 1)
                    )
                )
                angles_list.append(pos[:, axis : axis + 1] * inv_freq.unsqueeze(0))
            angles = torch.cat(angles_list, dim=-1)
            full = torch.cat((angles, angles), dim=-1)
            return full.cos(), full.sin()

    class _SwiGLUProj(nn.Module):
        def __init__(self, in_dim: int, inner_dim: int) -> None:
            super().__init__()
            self.proj = nn.Linear(in_dim, 2 * inner_dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if swiglu_fused_enabled():
                return _fused_swiglu_forward(self, x)
            up, gate = self.proj(x).chunk(2, dim=-1)
            return up * F.silu(gate)

    class _FeedForward(nn.Module):
        def __init__(self, in_dim: int, inner_dim: int) -> None:
            super().__init__()
            self.net = nn.ModuleList(
                [
                    _SwiGLUProj(in_dim, inner_dim),
                    nn.Identity(),
                    nn.Linear(inner_dim, in_dim, bias=False),
                ]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net[2](self.net[0](x))

    class _SplitAttention(nn.Module):
        def __init__(self, dim: int, heads: int, h_dim: int, layer_idx: int) -> None:
            super().__init__()
            self.heads = heads
            self.head_dim = h_dim
            self.fused_projections = False
            self.h3_layer_index = layer_idx
            inner = heads * h_dim
            self.to_q = nn.Linear(dim, inner, bias=False)
            self.to_k = nn.Linear(dim, inner, bias=False)
            self.to_v = nn.Linear(dim, inner, bias=False)
            self.norm_q = nn.RMSNorm(h_dim, eps=1e-6)
            self.norm_k = nn.RMSNorm(h_dim, eps=1e-6)
            self.to_out = nn.ModuleList([nn.Linear(inner, dim, bias=False), nn.Identity()])

        def forward(
            self,
            hidden_states: torch.Tensor,
            rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
            attention_mask: Any = None,
        ) -> torch.Tensor:
            if rotary_emb is None:
                q = self.norm_q(self.to_q(hidden_states).unflatten(-1, (self.heads, -1)))
                k = self.norm_k(self.to_k(hidden_states).unflatten(-1, (self.heads, -1)))
                v = self.to_v(hidden_states).unflatten(-1, (self.heads, -1))
                out = fast_dense_attention(q, k, v).flatten(2, 3).to(q.dtype)
                return self.to_out[1](self.to_out[0](out))
            ctrl = (
                attention_mask
                if isinstance(attention_mask, AttentionControl)
                else AttentionControl(attention_mask=attention_mask)
            )
            return run_controlled_attention(
                self, hidden_states, rotary_emb, ctrl, rotary_fn=apply_rotary_emb
            )

    class _RefinerBlock(nn.Module):
        def __init__(self, dim: int, heads: int, h_dim: int, inner_dim: int, idx: int) -> None:
            super().__init__()
            self.norm1 = nn.RMSNorm(dim, eps=1e-6)
            self.attn = _SplitAttention(dim, heads, h_dim, idx)
            self.norm2 = nn.RMSNorm(dim, eps=1e-6)
            self.ff = _FeedForward(dim, inner_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.norm1(x))
            return x + self.ff(self.norm2(x))

    class _TokenRefiner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.refiner_blocks = nn.ModuleList(
                [
                    _RefinerBlock(hidden_size, num_heads, head_dim, ffn_inner_dim, i)
                    for i in range(num_refiner_blocks)
                ]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for blk in self.refiner_blocks:
                x = blk(x)
            return x

    class _MainBlock(nn.Module):
        def __init__(self, idx: int) -> None:
            super().__init__()
            self.adaln_proj = nn.Linear(hidden_size, 6 * MODALITY_NUM * hidden_size)
            self.norm1 = nn.RMSNorm(hidden_size, eps=1e-6)
            self.attn = _SplitAttention(hidden_size, num_heads, head_dim, idx)
            self.norm2 = nn.RMSNorm(hidden_size, eps=1e-6)
            self.ff = _FeedForward(hidden_size, ffn_inner_dim)

        def forward(
            self,
            hidden_states: torch.Tensor,
            temb: torch.Tensor,
            adaln_indices: torch.Tensor,
            rotary_emb: tuple[torch.Tensor, torch.Tensor],
            attention_control: Any = None,
        ) -> torch.Tensor:
            if fused_enabled():
                return _fused_block_forward(
                    self, hidden_states, temb, adaln_indices, rotary_emb, attention_control
                )
            table = self.adaln_proj(temb.to(_parameter_dtype(self.adaln_proj))).view(
                -1, MODALITY_NUM, 6, hidden_size
            )
            flat_table = table.reshape(-1, 6, hidden_size)
            params = flat_table.index_select(0, adaln_indices)  # [S, 6, D]
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = params.unbind(dim=1)
            norm1 = self.norm1(hidden_states) * (
                1.0 + scale_msa.unsqueeze(0)
            ) + shift_msa.unsqueeze(0)
            attn_out = self.attn(norm1.to(hidden_states.dtype), rotary_emb, attention_control)
            hidden_states = hidden_states + (gate_msa.unsqueeze(0) * attn_out).to(
                hidden_states.dtype
            )
            norm2 = self.norm2(hidden_states) * (
                1.0 + scale_mlp.unsqueeze(0)
            ) + shift_mlp.unsqueeze(0)
            ff_out = self.ff(norm2.to(hidden_states.dtype))
            return hidden_states + (gate_mlp.unsqueeze(0) * ff_out).to(hidden_states.dtype)

    class _SinusoidalTimeProj(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.dim = dim

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            half = self.dim // 2
            freqs = torch.exp(
                -math.log(10000.0)
                * torch.arange(0, half, device=t.device, dtype=torch.float32)
                / max(half, 1)
            )
            args = t.float().reshape(-1, 1) * 1000.0 * freqs.unsqueeze(0)
            return torch.cat((args.cos(), args.sin()), dim=-1)

    class _NormOut(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.proj = nn.Linear(dim, 2 * dim)

        def forward(
            self, x: torch.Tensor, temb: torch.Tensor, indices: torch.Tensor
        ) -> torch.Tensor:
            shift, scale = (
                self.proj(temb.to(_parameter_dtype(self.proj)))
                .index_select(0, indices)
                .chunk(2, dim=-1)
            )
            return (
                self.norm(x.float()) * (1.0 + scale.float().unsqueeze(0))
                + shift.float().unsqueeze(0)
            ).to(x.dtype)

    class SyntheticMiniMaxH3Model(AnyFlowConditioningMixin, nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gradient_checkpointing = False
            self.proj_in = nn.Linear(video_patch_dim, hidden_size)
            self.audio_proj_in = nn.Linear(audio_dim, hidden_size)
            self.context_embedder = nn.Linear(text_dim, hidden_size)
            self.token_refiner = _TokenRefiner()
            self.time_proj = _SinusoidalTimeProj(hidden_size)
            self.time_embedder = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size),
            )
            self.rope = _3DRoPE(head_dim)
            self.transformer_blocks = nn.ModuleList([_MainBlock(i) for i in range(num_main_blocks)])
            self.norm_out = _NormOut(hidden_size)
            self.proj_out = nn.Linear(hidden_size, video_patch_dim)
            self.audio_proj_out = nn.Linear(hidden_size, audio_dim)

        def enable_gradient_checkpointing(self) -> None:
            self.gradient_checkpointing = True

        def disable_gradient_checkpointing(self) -> None:
            self.gradient_checkpointing = False

        def forward(
            self,
            hidden_states: torch.Tensor,
            audio_hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            timestep_indices: torch.Tensor,
            token_tags: torch.Tensor,
            position_ids: torch.Tensor,
            video_indices: torch.Tensor,
            audio_indices: torch.Tensor,
            text_indices: torch.Tensor,
            return_dict: bool = True,
            *,
            r_timestep: torch.Tensor | None = None,
            attention_mask: Any = None,
            packed_sequence_parallel: bool | None = None,
            text_segment_lengths: tuple[int, ...] | None = None,
        ) -> Any:
            seq_len = int(position_ids.shape[0])
            sp_enabled = is_sequence_parallel_enabled()
            if (
                packed_sequence_parallel is not None
                and bool(packed_sequence_parallel) != sp_enabled
            ):
                raise RuntimeError("SP runtime mismatch")

            v_emb = self.proj_in(hidden_states.to(_parameter_dtype(self.proj_in)))
            a_emb = self.audio_proj_in(audio_hidden_states.to(_parameter_dtype(self.audio_proj_in)))
            t_proj = self.context_embedder(
                encoder_hidden_states.to(_parameter_dtype(self.context_embedder))
            )
            t_emb = _refine_text_segments(self.token_refiner, t_proj, text_segment_lengths)

            packed = t_emb.new_zeros((t_emb.shape[0], seq_len, t_emb.shape[-1]))
            packed = packed.index_copy(1, text_indices, t_emb)
            packed = packed.index_copy(1, video_indices, v_emb.to(t_emb.dtype))
            packed = packed.index_copy(1, audio_indices, a_emb.to(t_emb.dtype))

            temb = self._time_condition(timestep, r_timestep, parameter_dtype=_parameter_dtype)
            adaln_indices = timestep_indices * MODALITY_NUM + token_tags

            seq_lengths: tuple[int, ...] = ()
            if sp_enabled:
                shard = shard_packed_sequence(
                    hidden_states=packed,
                    position_ids=position_ids,
                    token_tags=token_tags,
                    timestep_indices=timestep_indices,
                )
                packed = shard.hidden_states
                position_ids = shard.position_ids
                token_tags = shard.token_tags
                timestep_indices = shard.timestep_indices
                adaln_indices = timestep_indices * MODALITY_NUM + token_tags
                seq_lengths = shard.sequence_lengths

            rotary_emb = self.rope(position_ids)
            control = (
                AttentionControl(
                    attention_mask=attention_mask,
                    sequence_lengths=seq_lengths,
                )
                if (isinstance(attention_mask, (SegmentPlan, PackedDocumentPlan)) or sp_enabled)
                else attention_mask
            )

            raw_stride = int(getattr(self, "_solar_video_ckpt_stride", 1) or 0)
            ckpt_on = torch.is_grad_enabled() and self.gradient_checkpointing and raw_stride >= 0
            ckpt_stride = max(1, raw_stride) if raw_stride > 0 else 1
            saved_blocks = int(getattr(self, "_solar_video_saved_attention_blocks", 0) or 0)
            no_ac_blocks = int(getattr(self, "_solar_video_no_ac_blocks", 0) or 0)

            packed = _run_block_sequence(
                self.transformer_blocks,
                packed,
                temb,
                adaln_indices,
                rotary_emb,
                control,
                ckpt_on=ckpt_on,
                ckpt_stride=ckpt_stride,
                saved_attention_blocks=saved_blocks,
                no_ac_blocks=no_ac_blocks,
            )

            packed = self.norm_out(packed, temb, timestep_indices).to(
                _parameter_dtype(self.proj_out)
            )
            v_out = self.proj_out(packed)
            a_out = self.audio_proj_out(packed)
            if sp_enabled:
                v_out = sequence_all_gather(v_out, dim=1)
                a_out = sequence_all_gather(a_out, dim=1)
            video_output = v_out.index_select(1, video_indices)
            audio_output = a_out.index_select(1, audio_indices)
            # Even a silent DP replica must visit the sharded audio head in backward.
            # An empty sum connects the graph without reading any audio values.
            if self.training and a_out.requires_grad and self.audio_proj_out.weight.requires_grad:
                video_output = video_output + a_out[:, :0].sum()
            if not return_dict:
                return video_output, audio_output
            return TransformerOutput(sample=video_output, audio_sample=audio_output)

    model = SyntheticMiniMaxH3Model().to(dtype=dtype)
    for fp32_mod in (
        model.proj_in,
        model.proj_out,
        model.audio_proj_in,
        model.audio_proj_out,
        model.time_embedder,
        model.norm_out,
    ):
        fp32_mod.float()
    return model


__all__ = [
    "MODALITY_NUM",
    "AttentionControl",
    "TransformerOutput",
    "apply_rotary_emb",
    "build_synthetic_minimax_h3_model",
    "configure_transformer_speedups",
    "run_controlled_attention",
    "wrap_diffusers_minimax_h3_class",
]
