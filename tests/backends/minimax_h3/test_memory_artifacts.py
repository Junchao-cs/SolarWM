"""Memory banks retain native history slots and stay bound to the AV query."""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from solar.backends.minimax_h3.memory_data import POSE_OFFSETS, read_memory
from solar.errors import DataContractError


def bank_record():
    tokens = [
        dict(
            native_block_index=0,
            slot=i,
            latent_index=i,
            native_block_rgb_range=[0, 17],
            pose_rgb_frame=offset,
        )
        for i, offset in enumerate(POSE_OFFSETS)
    ]
    return dict(
        schema="memory.fixed-latent.top5.v1",
        query_start=170,
        query_end=323,
        encoded_end=328,
        episode_rgb_origin=0,
        candidate_history_frame_range=[0, 170],
        candidate_latent_indices=list(range(5)),
        latent_table=tokens,
        memory_tokens=tokens * 9,
        memory_frames=list(POSE_OFFSETS) * 9,
        memory_latent_indices=list(range(5)) * 9,
        chunks=[
            dict(
                chunk=j,
                query_frame_range=[170 + 17 * j, 187 + 17 * j],
                query_latent_range=[5 * j, 5 * j + 5],
                memory_slots=list(range(5 * j, 5 * j + 5)),
                memory_tokens=tokens,
                memory_frames=list(POSE_OFFSETS),
                memory_latent_indices=list(range(5)),
                retrieval_query_pose_rgb_frame=183 + 17 * j,
            )
            for j in range(9)
        ],
    )


@pytest.mark.parametrize(
    "mutation", [None, "digest", "slot", "future", "camera", "audio", "shape", "wide"]
)
def test_memory_sidecar_rejects_corruption_leakage_and_av_misalignment(mutation):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save

    from solar.backends.minimax_h3.geometry import latent_aligned_pixel_indices

    record = bank_record()
    cameras = torch.eye(4).repeat(158, 1, 1)
    intrinsics = torch.tensor([[1.0, 0, 0.5], [0, 1.0, 0.5], [0, 0, 1.0]]).repeat(158, 1, 1)
    values = dict(
        memory_latents=torch.zeros(24, 45, 48, 84, dtype=torch.bfloat16),
        camera_c2w=cameras[:93].clone(),
        camera_K=intrinsics[:93].clone(),
        source_frame_indices=torch.tensor(
            [170, *record["memory_frames"], *(170 + latent_aligned_pixel_indices(158))]
        ),
        target_coverage=torch.ones(45, 48, 84, dtype=torch.bool),
    )
    valid = torch.cat((torch.ones(255), torch.zeros(8)))
    if mutation == "slot":
        record["memory_tokens"][0]["slot"] = 1
    elif mutation == "future":
        record["candidate_history_frame_range"][1] = 187
    elif mutation == "camera":
        values["camera_c2w"][46, 0, 3] = 1
    elif mutation == "wide":
        values["camera_c2w"][1, 0, 3] = 32.0
    elif mutation == "audio":
        valid[-1] = 1
    elif mutation == "shape":
        values["memory_latents"] = values["memory_latents"][:, :44].contiguous()
    payload, metadata = save(values), json.dumps(record).encode()
    descriptor = dict(
        schema=record["schema"],
        member="memory.safetensors",
        metadata_member="memory.json",
        digest=hashlib.blake2s(payload).hexdigest() if mutation != "digest" else "0" * 64,
        metadata_digest=hashlib.blake2s(metadata).hexdigest(),
        bank_frames=45,
        query_chunks=9,
        query_latents=45,
        audio_valid_latents=255,
    )
    arguments = dict(
        row=SimpleNamespace(values={"memory": descriptor}),
        shards=SimpleNamespace(
            read=lambda _, member: payload if member.endswith("safetensors") else metadata
        ),
        tensors=dict(
            camera_c2w=cameras,
            camera_K=intrinsics,
            source_frame_indices=torch.arange(170, 328),
            has_audio=torch.tensor([True]),
            audio_valid_fraction=valid,
        ),
    )
    if mutation == "wide":
        from solar.backends.minimax_h3.artifacts import H3CameraFilterError

        with pytest.raises(H3CameraFilterError):
            read_memory(**arguments)
        result = read_memory(
            **arguments, max_relative_translation=80.0, max_camera_absolute_value=80.0
        )
        assert result.views[1, 0, 3] == -32.0
    elif mutation:
        with pytest.raises(DataContractError):
            read_memory(**arguments)
    else:
        result = read_memory(**arguments)
        torch.testing.assert_close(result.latents, values["memory_latents"])
        torch.testing.assert_close(result.views, cameras[:93], rtol=0, atol=0)
        assert result.identity == descriptor["digest"]
        from solar.backends.minimax_h3.inference import camera_fingerprint

        batch = SimpleNamespace(
            camera_viewmats=cameras,
            camera_K=intrinsics,
            rollout_camera_viewmats=None,
            memory=result,
        )
        identity = camera_fingerprint(batch)
        batch.memory = replace(result, identity="different-bank")
        assert camera_fingerprint(batch) != identity
        moved = result.views.clone()
        moved[1, 0, 3] = 1
        batch.memory = replace(result, views=moved)
        assert camera_fingerprint(batch) != identity
    assert read_memory(row=SimpleNamespace(values={}), shards=None, tensors={}) is None
