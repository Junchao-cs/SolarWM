"""Shared scene manifest validation and content identity; no model selection."""

import hashlib
import json
import re
from pathlib import Path


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_scenes(path):
    path = Path(path).resolve()
    rows = json.loads(path.read_text())
    rows = rows.get("items", []) if isinstance(rows, dict) else rows
    scenes = {}
    seen = set()
    for row in rows:
        row = dict(row)
        identity = row.get("scene_id", row.get("id"))
        if (
            not isinstance(identity, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", identity)
            or identity in seen
        ):
            raise ValueError("unique scene id required")
        seen.add(identity)
        row["scene_id"] = identity
        for key in ("path", "first"):
            if key in row:
                p = Path(row[key])
                row[key] = str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
        if "path" in row:
            digest = file_sha256(row["path"])
            if row.get("sha256", digest) != digest:
                raise ValueError("scene condition hash differs: " + identity)
            row["sha256"] = digest
        elif (
            not isinstance(row.get("prompt"), str)
            or not row["prompt"].strip()
            or not row.get("first")
            or not Path(row["first"]).is_file()
        ):
            raise ValueError("an image and nonempty prompt are required for " + identity)
        scenes[identity] = row
    if not scenes:
        raise ValueError("at least one image/prompt scene is required")
    return scenes
