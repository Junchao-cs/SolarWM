"""Verified indexed reads of preencoded, split MAGI-2 WebDataset archives."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import random
import tarfile
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def member(stream, row, metadata=False):
    offset, size, expected, suffix = (
        (row["meta_offset"], row["meta_size"], row["meta_sha256"], ".json")
        if metadata
        else (row["offset"], row["size_bytes"], row["sha256"], ".magi2.safetensors")
    )
    if offset < 512 or offset % 512 or size <= 0:
        raise ValueError("invalid tar range")
    stream.seek(offset - 512)
    header = tarfile.TarInfo.frombuf(stream.read(512), "utf-8", "strict")
    if not header.isfile() or header.name != row["ori_id"] + suffix or header.size != size:
        raise ValueError("invalid tar member")
    payload = stream.read(size)
    if len(payload) != size or digest(payload) != expected:
        raise ValueError("invalid member digest")
    return payload


class Catalog:
    def __init__(self, root, seed):
        self.root = Path(root).resolve()
        ready = json.loads((self.root / "READY.json").read_bytes())
        if (
            ready["schema"] != "magi2-raw-v1"
            or ready["complete"] is not True
            or ready["scope"] != "all"
        ):
            raise ValueError("expected sealed magi2-raw-v1 data")

        def read(name):
            data = (self.root / name).read_bytes()
            if digest(data) != ready["manifests"][name]["sha256"]:
                raise ValueError("bad manifest digest")
            return data

        raw = read("samples.jsonl.gz")
        split = json.loads(read("split-v1.json"))
        if split["source_sha256"] != digest(raw) or split["counts"] != ready["split"]["sizes"]:
            raise ValueError("split mismatch")
        reserved = set()
        for name in ("validation", "validation_long", "test", "duplicate"):
            rows = split.get(name, [])
            if len(rows) != split["counts"].get(name, 0) or len(set(rows) - reserved) != len(rows):
                raise ValueError("invalid reserved split")
            reserved.update(rows)
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
            self.rows = [line for i, line in enumerate(f) if i not in reserved]
        if (
            len(self.rows) != split["counts"]["train"]
            or len(self.rows) + len(reserved) != split["counts"]["all"]
        ):
            raise ValueError("train partition size mismatch")
        self.seed = seed
        self.epoch = None
        self.fingerprint = digest(raw) + ":" + ready["manifests"]["split-v1.json"]["sha256"]

    def sample(self, position):
        import torch
        from safetensors.torch import load

        epoch, idx = divmod(position, len(self.rows))
        if epoch != self.epoch:
            self.order = list(range(len(self.rows)))
            random.Random(self.seed + epoch).shuffle(self.order)
            self.epoch = epoch
        row = json.loads(self.rows[self.order[idx]])
        path = (self.root / row["shard"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("unsafe sample path")
        with path.open("rb") as stream:
            data = load(member(stream, row))
            meta = json.loads(member(stream, row, True))
        if (
            meta["sample"] != row["ori_id"]
            or meta["source_sha256"] != row["source_sha256"]
            or meta["row"] != row["source_row"]
            or meta["schema"] != "magi2-raw-v1"
            or meta["video_fps"] != 25
            or meta["audio_rate_output"] != 44100
            or meta["text_layer"] != 61
        ):
            raise ValueError("invalid sample metadata")
        if set(data) != {"video", "audio", "text"} or any(
            list(v.shape) != row["shapes"][k] or v.dtype != torch.bfloat16 for k, v in data.items()
        ):
            raise ValueError("invalid latent shapes or dtype")
        return data, meta, epoch
