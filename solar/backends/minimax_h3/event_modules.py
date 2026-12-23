"""Separate, detached E refinement with no learned time or type embeddings.

Follows SolarWM-Internal 593a42c, event_modules.py::project_and_refine_event:
reuse the C projection/refiner in a separate pass; onset belongs to visibility.
"""

from __future__ import annotations


def refine_event(*, model, hidden, prompt):
    import torch

    if hidden is not None and (
        hidden.ndim != 3
        or hidden.shape[0] != prompt.shape[0]
        or hidden.shape[1] == 0
        or hidden.shape[-1] != 5120
    ):
        raise ValueError("Event features must be nonempty [batch,L_E,5120]")
    # Event and replay DP ranks must enter the same FSDP module collectives.
    values = hidden if hidden is not None else prompt.new_zeros((prompt.shape[0], 1, 5120))
    from .diffusers_compat import patch_minimax_h3_parameter_dtype

    dtype = patch_minimax_h3_parameter_dtype()(model.context_embedder)
    with torch.no_grad():
        refined = model.token_refiner(model.context_embedder(values.to(dtype)))
    return refined if hidden is not None else None


def event_model_inputs(*, batch, device):
    event = getattr(batch, "event", None)
    if event is None:
        return None, None
    import torch

    from .distributed import broadcast_sp_tensor, is_sequence_parallel_enabled

    hidden = event.embeddings[None].to(device=device, dtype=torch.bfloat16)
    chunk = torch.tensor(
        [event.chunk_index(source_frames=batch.source_frame_indices.tolist(), frames_per_block=17)],
        device=device,
        dtype=torch.int64,
    )
    if is_sequence_parallel_enabled():
        broadcast_sp_tensor(hidden)
        broadcast_sp_tensor(chunk)
    return hidden, int(chunk.item())
