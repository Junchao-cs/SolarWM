"""The independent E sidecar and timing are bound to their original C/sample."""

from __future__ import annotations

import copy
import hashlib
from types import SimpleNamespace

import pytest

from solar.backends.minimax_h3.event_artifacts import event_index_identity, read_event
from solar.data.event import event_frame
from solar.errors import DataContractError


@pytest.mark.parametrize("mutation", [None, "digest", "prefix", "shape", "dtype", "frame"])
def test_event_sidecar_is_bound_to_its_sample(mutation):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save

    features = torch.ones(3, 5120, dtype=torch.bfloat16)
    if mutation == "shape":
        features = features[:, :5119].contiguous()
    elif mutation == "dtype":
        features = features.float()
    payload = save({"event_embeds": features, "event_token_ids": torch.arange(3)})
    descriptor = dict(
        schema="solar.h3-event.v1",
        member="sample.event.safetensors",
        digest=hashlib.blake2s(payload).hexdigest(),
        qwen_hidden_layer=50,
        c_prefix_tokens=5,
        annotation={"timing": {"primary_frame": 51}},
    )
    if mutation == "digest":
        descriptor["digest"] = "0" * 64
    elif mutation == "prefix":
        descriptor["c_prefix_tokens"] = 4
    elif mutation == "frame":
        descriptor["annotation"]["timing"]["primary_frame"] = 158
    row = SimpleNamespace(values={"event": descriptor})
    shards = SimpleNamespace(read=lambda *_: payload)
    tensors = dict(prompt_embeds=torch.zeros(5, 5120), source_frame_indices=torch.arange(158))
    if mutation:
        with pytest.raises(DataContractError):
            read_event(row=row, shards=shards, tensors=tensors)
    else:
        event = read_event(row=row, shards=shards, tensors=tensors)
        assert event.chunk_index(source_frames=list(range(158)), frames_per_block=17) == 3
        torch.testing.assert_close(event.embeddings, features, rtol=0, atol=0)
    assert read_event(row=SimpleNamespace(values={}), shards=None, tensors={}) is None
    assert read_event(row=SimpleNamespace(values={"event": None}), shards=None, tensors={}) is None


def test_resume_identity_covers_semantics_timing_and_membership():
    row = SimpleNamespace(
        sample_id="sample",
        shard="source.tar",
        values={
            "tensor_digest": "a" * 64,
            "event": {"digest": "b" * 64, "annotation": {"timing": {"primary_frame": 51}}},
        },
    )
    identity = event_index_identity(rows=[row])
    assert identity == event_index_identity(rows=[copy.deepcopy(row)])
    for field in ("digest", "annotation"):
        changed = copy.deepcopy(row)
        changed.values["event"][field] = None
        assert event_index_identity(rows=[changed]) != identity
    changed = copy.deepcopy(row)
    changed.values["event"] = None
    assert event_index_identity(rows=[changed]) != identity


def test_uncertain_onset_uses_left_bound_and_chunk_boundaries():
    from solar.data.event import EventCondition

    annotation = {
        "timing_precision": "onset_interval",
        "timing": {"onset_range_frames": [34, 60], "primary_frame": 55},
    }
    assert event_frame(annotation=annotation) == 34
    for frame, expected in ((0, 0), (16, 0), (17, 1), (152, 8), (153, 9), (157, 9)):
        event = EventCondition(None, frame, "digest")
        assert event.chunk_index(source_frames=list(range(158)), frames_per_block=17) == expected
