"""Memory mixtures own their global cursor independently of node-shard workers."""

from __future__ import annotations

import json

import pytest

from solar.backends.minimax_h3.artifacts import H3ArtifactBatch, h3_encoder_contract
from solar.backends.minimax_h3.memory_sampling import H3MemoryStream, MemoryMixtureSampler
from solar.data import IndexRow
from solar.errors import DataContractError
from solar.runtime import Topology


def reader_files(tmp_path, *, memory_count=2, replay_count=1):
    names = ("pano-static-60s", "sekai2-panoramic-60s")
    rows = [
        {
            "sample_id": f"{names[i % 2] if i < memory_count else 'audio'}/{i}",
            "key": f"sample-{i}",
            "shard": "samples.tar",
            "shard_size": 1024,
            "shard_generation": "1",
            "start_frame": 170,
            "members": {"tensors.safetensors": f"sample-{i}.safetensors"},
            "h3_preencoded_member": f"sample-{i}.safetensors",
            "h3_provenance_member": f"sample-{i}.provenance.json",
            "manifest_member": f"sample-{i}.manifest.json",
            "tensor_digest": "a" * 64,
            "encoder_contract_digest": "c" * 64,
            **({"memory": {"digest": "b" * 64}} if i < memory_count else {}),
        }
        for i in range(memory_count + replay_count)
    ]
    index = tmp_path / "index.jsonl"
    index.write_text("".join(json.dumps(row) + "\n" for row in rows))
    contract = tmp_path / "encoder-contract.json"
    contract.write_text(json.dumps(h3_encoder_contract().as_dict()))
    return dict(root=str(tmp_path), index=str(index), encoder_contract_path=str(contract), seed=42)


def fake_read(row, plan):
    return H3ArtifactBatch(row.sample_id, plan.start_frame, "", *([None] * 8))


def test_global_mixture_does_not_require_each_unused_node_worker_to_own_a_shard(tmp_path):
    files = reader_files(tmp_path)
    streams = []
    try:
        # A global mixture is valid even with fewer source shards than nodes/workers.
        for rank in (0, 1, 8):
            stream = H3MemoryStream(
                **files, topology=Topology(16, rank, 8, rank % 8, sp_size=2), num_workers=8
            )
            stream.read_artifact = fake_read
            streams.append(stream)
        first, peer, remote = streams
        for _ in range(5):
            assert first.next().sample_id == peer.next().sample_id
            remote.next()
            assert first.last_source == remote.last_source
        saved = first.state_dict()
        expected = [first.next().sample_id for _ in range(8)]
        peer.load_state_dict(saved)
        assert [peer.next().sample_id for _ in range(8)] == expected
        assert peer.cursor == 13
    finally:
        for stream in streams:
            stream.close()


@pytest.mark.parametrize("memory_count,replay_count", [(8, 1), (12, 7), (8, 0), (8, 100)])
def test_validation_selects_only_memory(tmp_path, memory_count, replay_count):
    stream = H3MemoryStream(
        **reader_files(tmp_path, memory_count=memory_count, replay_count=replay_count),
        topology=Topology(2, 0, 2, 0, sp_size=2),
        fixed_validation=True,
        fixed_validation_sample_count=8,
    )
    try:
        assert len(stream.rows) == 8
        assert len({row.sample_id for row in stream.rows}) == 8
        assert all(row.values.get("memory") is not None for row in stream.rows)
    finally:
        stream.close()


@pytest.mark.parametrize("memory_count", [0, 1, 7])
def test_validation_never_fills_missing_memory_with_av(tmp_path, memory_count):
    with pytest.raises(DataContractError, match="Memory"):
        H3MemoryStream(
            **reader_files(tmp_path, memory_count=memory_count, replay_count=8),
            topology=Topology(2, 0, 2, 0, sp_size=2),
            fixed_validation=True,
            fixed_validation_sample_count=8,
        )


def test_frozen_validation_ids_cannot_restore_nonmemory_samples(tmp_path):
    with pytest.raises(DataContractError, match="only Memory"):
        H3MemoryStream(
            **reader_files(tmp_path),
            topology=Topology(2, 0, 2, 0, sp_size=2),
            fixed_validation=True,
            fixed_validation_sample_count=2,
            fixed_validation_sample_ids=["pano-static-60s/0", "audio/2"],
        )


@pytest.mark.parametrize("dataset_field", [True, False])
def test_published_dataset_names_preserve_legacy_sampling_order(dataset_field):
    names = {
        "pano-static-60s": "memory-pano-static",
        "sekai2-panoramic-60s": "memory-sekai2-panoramic",
        "indomain-audio-24fps": "indomain-audio-24fps",
    }
    legacy, published = [], []
    for old, new in names.items():
        for index in range(8):
            base = dict(key=str(index), shard="samples.tar", memory={} if old != new else None)
            legacy.append(
                IndexRow.from_mapping(
                    len(legacy),
                    {
                        **base,
                        "sample_id": f"{old}/{index}",
                        **({"metadata": {"dataset": old}} if dataset_field else {}),
                    },
                )
            )
            published.append(
                IndexRow.from_mapping(
                    len(published),
                    {
                        **base,
                        "sample_id": f"{new}/{index}",
                        **({"metadata": {"dataset": new}} if dataset_field else {}),
                    },
                )
            )
    before = MemoryMixtureSampler(legacy, seed=42, dp_world_size=4)
    after = MemoryMixtureSampler(published, seed=42, dp_world_size=4)
    for cursor in range(32):
        for rank in range(4):
            old_source, old_row, count = before.selection(cursor, rank)
            new_source, new_row, new_count = after.selection(cursor, rank)
            old_name, old_index = old_row.sample_id.split("/")
            assert (new_source, new_count) == (old_source, count)
            assert new_row.sample_id == f"{names[old_name]}/{old_index}"
