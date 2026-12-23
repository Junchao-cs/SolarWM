"""Digest-bound native17 Memory sidecars on the standard AV WDS reader."""

import hashlib
import json
from dataclasses import dataclass

from solar.errors import DataContractError

POSE_OFFSETS = (0, 1, 5, 9, 13)


def validate_memory_bank(record):
    q = record["query_start"]
    lo, hi = record["candidate_history_frame_range"]
    origin = record["episode_rgb_origin"]
    if (
        not isinstance(q, int)
        or isinstance(q, bool)
        or q < 0
        or record["query_end"] != q + 153
        or record["encoded_end"] != q + 158
        or origin != q % 17
        or not 0 <= lo < hi <= q
        or len(record["chunks"]) != 9
        or len(record["memory_frames"]) != 45
        or len(record["memory_tokens"]) != 45
        or len(record["memory_latent_indices"]) != 45
    ):
        raise ValueError("Memory query/history/bank geometry differs")
    candidates = set(record["candidate_latent_indices"])
    table = {t["latent_index"]: t for t in record["latent_table"]}
    tokens = []
    for j, chunk in enumerate(record["chunks"]):
        part = chunk["memory_tokens"]
        if (
            chunk["chunk"] != j
            or chunk["query_frame_range"] != [q + 17 * j, q + 17 * (j + 1)]
            or chunk["query_latent_range"] != [5 * j, 5 * (j + 1)]
            or chunk["memory_slots"] != list(range(5 * j, 5 * j + 5))
            or len(part) != 5
            or len({t["latent_index"] for t in part}) != 5
            or chunk["retrieval_query_pose_rgb_frame"] != q + 17 * j + 13
            or chunk["memory_frames"] != [t["pose_rgb_frame"] for t in part]
            or chunk["memory_latent_indices"] != [t["latent_index"] for t in part]
        ):
            raise ValueError("Memory chunk ownership/retrieval query differs")
        for token in part:
            block, slot = token["native_block_index"], token["slot"]
            if any(isinstance(x, bool) or not isinstance(x, int) for x in (block, slot)):
                raise ValueError("Memory block/slot must be integers")
            start = origin + 17 * block
            if (
                block < 0
                or not 0 <= slot < 5
                or token["latent_index"] != 5 * block + slot
                or token["latent_index"] not in candidates
                or table.get(token["latent_index"]) != token
                or token["native_block_rgb_range"] != [start, start + 17]
                or token["pose_rgb_frame"] != start + POSE_OFFSETS[slot]
                or not lo <= start < start + 17 <= hi
            ):
                raise ValueError(
                    "Memory must use the recorded complete fixed history block and slot"
                )
        tokens.extend(part)
    if (
        tokens != record["memory_tokens"]
        or record["memory_frames"] != [t["pose_rgb_frame"] for t in tokens]
        or record["memory_latent_indices"] != [t["latent_index"] for t in tokens]
    ):
        raise ValueError("Memory flat bank must retain all 45 ordered logical slots")
    if "memory_supports" in record and record["memory_supports"] != [
        t["native_block_rgb_range"] for t in tokens
    ]:
        raise ValueError("Memory support must describe the recorded native block")
    return True


@dataclass(frozen=True)
class MemoryCondition:
    latents: object
    views: object
    intrinsics: object
    identity: str


def read_memory(
    *, row, shards, tensors, max_relative_translation=20.0, max_camera_absolute_value=20.0
):
    descriptor = row.values.get("memory")
    if descriptor is None:
        return None
    required = {
        "schema",
        "member",
        "metadata_member",
        "digest",
        "metadata_digest",
        "bank_frames",
        "query_chunks",
        "query_latents",
        "audio_valid_latents",
    }
    if (
        not isinstance(descriptor, dict)
        or set(descriptor) != required
        or any(
            descriptor[k] != v
            for k, v in {
                "schema": "memory.fixed-latent.top5.v1",
                "bank_frames": 45,
                "query_chunks": 9,
                "query_latents": 45,
                "audio_valid_latents": 255,
            }.items()
        )
    ):
        raise DataContractError("Memory sidecar descriptor differs")
    payload = shards.read(row, descriptor["member"])
    metadata = shards.read(row, descriptor["metadata_member"])
    if (
        hashlib.blake2s(payload).hexdigest() != descriptor["digest"]
        or hashlib.blake2s(metadata).hexdigest() != descriptor["metadata_digest"]
    ):
        raise DataContractError("Memory sidecar differs from its index digest")
    import torch
    from safetensors.torch import load

    from .camera import validate_absolute_c2w, validate_normalized_intrinsics
    from .geometry import latent_aligned_pixel_indices

    try:
        record = json.loads(metadata)
        validate_memory_bank(record)
        values = load(payload)
    except (KeyError, ValueError, TypeError) as exc:
        raise DataContractError("Invalid native17 Memory sidecar") from exc
    shapes = {
        "memory_latents": (24, 45, 48, 84),
        "camera_c2w": (93, 4, 4),
        "camera_K": (93, 3, 3),
        "source_frame_indices": (93,),
        "target_coverage": (45, 48, 84),
    }
    dtypes = {
        "memory_latents": torch.bfloat16,
        "camera_c2w": torch.float32,
        "camera_K": torch.float32,
        "source_frame_indices": torch.int64,
        "target_coverage": torch.bool,
    }
    if set(values) != set(shapes) or any(
        tuple(values[k].shape) != shape
        or values[k].dtype != dtypes[k]
        or not bool(torch.isfinite(values[k]).all())
        for k, shape in shapes.items()
    ):
        raise DataContractError("Memory sidecar tensor geometry/dtype/value differs")
    q = record["query_start"]
    aligned = torch.as_tensor(latent_aligned_pixel_indices(158), dtype=torch.long)
    expected = [q, *record["memory_frames"], *(q + aligned).tolist()]
    if (
        values["source_frame_indices"].tolist() != expected
        or tensors["source_frame_indices"].tolist() != list(range(q, q + 158))
        or record.get("schema") != "memory.fixed-latent.top5.v1"
    ):
        raise DataContractError("Memory/query source frame alignment differs")
    cameras, intrinsics = values["camera_c2w"], values["camera_K"]
    validate_absolute_c2w(cameras.numpy())
    validate_normalized_intrinsics(intrinsics.numpy())
    for k in ("camera_c2w", "camera_K"):
        main = tensors[k]
        main = main[aligned] if main.shape[0] == 158 else main
        if not torch.equal(values[k][46:], main) or not torch.equal(values[k][0], main[0]):
            raise DataContractError("Memory cameras disagree with the AV target")
    valid = tensors["audio_valid_fraction"]
    if (
        not bool(tensors["has_audio"].item())
        or not bool((valid[:255] == 1).all())
        or not bool((valid[255:] == 0).all())
    ):
        raise DataContractError("Memory audio must cover only the 153-frame query")

    def inverse_se3(value):
        inverse = torch.zeros_like(value)
        rotation = value[..., :3, :3].transpose(-1, -2)
        inverse[..., :3, :3] = rotation
        inverse[..., :3, 3] = -torch.einsum("...ij,...j->...i", rotation, value[..., :3, 3])
        inverse[..., 3, 3] = 1
        return inverse

    relative = inverse_se3(cameras[:1]) @ cameras
    relative[0] = torch.eye(4)
    views = inverse_se3(relative).contiguous()
    if (
        float(torch.linalg.vector_norm(views[:, :3, 3], dim=-1).max()) > max_relative_translation
        or float(views.abs().max()) > max_camera_absolute_value
    ):
        from .artifacts import H3CameraFilterError

        raise H3CameraFilterError("Memory camera exceeds the magnitude guards")
    return MemoryCondition(values["memory_latents"], views, intrinsics, descriptor["digest"])
