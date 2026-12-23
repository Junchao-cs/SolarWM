"""Optional, digest-bound Event sidecars on the ordinary H3 AV index.

An absent/null ``event`` means no Event. A present descriptor must bind the
separate Qwen layer-50 E span, its original C boundary and structured time.
The AV member/encoder identity remains unchanged when Event is disabled.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from solar.data.event import EventCondition, event_frame
from solar.errors import DataContractError


def read_event(*, row: Any, shards: Any, tensors: Mapping[str, Any]) -> EventCondition | None:
    descriptor = row.values.get("event")
    if descriptor is None:
        return None
    if isinstance(descriptor, Mapping) and descriptor.get("schema") == "solar.h3-event-time.v2":
        raise DataContractError(
            "Time-only Event data lacks semantic E features; re-encode Event sidecars"
        )
    required = {"schema", "member", "digest", "annotation", "qwen_hidden_layer", "c_prefix_tokens"}
    if not isinstance(descriptor, Mapping) or set(descriptor) != required:
        raise DataContractError("Event sidecar descriptor fields differ")
    if (
        descriptor["schema"] != "solar.h3-event.v1"
        or descriptor["qwen_hidden_layer"] != 50
        or type(descriptor["c_prefix_tokens"]) is not int
        or descriptor["c_prefix_tokens"] != tensors["prompt_embeds"].shape[0]
        or not isinstance(descriptor["annotation"], Mapping)
        or not isinstance(descriptor["member"], str)
        or not descriptor["member"].endswith(".event.safetensors")
    ):
        raise DataContractError("Event encoding does not match its H3 caption")
    payload = shards.read(row, descriptor["member"])
    identity = hashlib.blake2s(payload).hexdigest()
    if identity != descriptor["digest"]:
        raise DataContractError("Event sidecar differs from its index digest")
    import torch
    from safetensors.torch import load

    try:
        values = load(payload)
    except Exception as exc:
        raise DataContractError("Event sidecar is not valid safetensors") from exc
    if set(values) != {"event_embeds", "event_token_ids"}:
        raise DataContractError("Event sidecar tensor fields differ")
    hidden, tokens = values["event_embeds"], values["event_token_ids"]
    if (
        hidden.ndim != 2
        or hidden.shape[0] <= 0
        or hidden.shape[1] != 5120
        or hidden.dtype != torch.bfloat16
        or not bool(torch.isfinite(hidden).all())
        or tokens.shape != hidden.shape[:1]
        or tokens.dtype != torch.int64
        or bool((tokens < 0).any())
    ):
        raise DataContractError(
            "Event requires finite BF16 [L_E,5120] features and INT64 token ids"
        )
    event = EventCondition(
        embeddings=hidden.contiguous(),
        frame=event_frame(annotation=descriptor["annotation"]),
        identity=identity,
    )
    event.chunk_index(source_frames=tensors["source_frame_indices"].tolist(), frames_per_block=17)
    return event


def event_index_identity(*, rows: Any) -> str:
    """Bind mutable annotations and sidecar/main-member identities at exact resume."""
    from solar.config.loader import canonical_json

    digest = hashlib.blake2s(b"solar.h3-event-index.v1\n")
    for row in rows:
        digest.update(
            canonical_json(
                {
                    "sample_id": row.sample_id,
                    "shard": row.shard,
                    "tensor_digest": row.values.get("tensor_digest"),
                    "event": row.values.get("event"),
                }
            )
        )
    return digest.hexdigest()
