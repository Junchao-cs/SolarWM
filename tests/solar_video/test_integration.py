"""Public recipes and the unified Solar CLI for camera-free training."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from solar.backends import load_backend
from solar.cli import main
from solar.config import load_config
from solar.errors import ConfigurationError
from tests.solar_video.recipes import H3_RECIPES, VIDEO_CONFIGS

FIRST = H3_RECIPES / "stage0p5-varlen-inversecfg-audio-lora384-sp2.yaml"


def test_video_recipes_are_grouped_by_backbone() -> None:
    assert not list(VIDEO_CONFIGS.glob("*.yaml"))


def test_minimax_h3_training_recipes() -> None:
    backend = load_backend("solar_video")
    actual = set()
    paths = sorted(H3_RECIPES.glob("*.yaml"))
    assert len(paths) == 7
    for path in paths:
        config = load_config(path).values
        backend.validate_config(config)
        train = config["train"]
        assert "-varlen-" in path.name
        assert config["action"] == "train"
        assert config["model"]["family"] == "solar_video"
        assert config["data"]["variable_length"] is True
        assert config["data"]["max_encoded_latents"] is None
        assert config["validation"]["match_sample_latents"] is True
        assert train["sequence_packing"]["enabled"] is True
        assert config["distributed"]["world_size"] == 256
        assert config["name"] == f"solar_video-{path.stem}"
        actual.add(
            (
                train["stage"],
                train.get("forcing_mode"),
                bool(train.get("inverse_cfg", {}).get("enabled")),
            )
        )
    assert actual == {
        ("stage0p5", None, False),
        ("stage0p5", None, True),
        ("stage1", "upgraded_df", False),
        ("stage1", "upgraded_df", True),
        ("stage1", "single_chunk_tf", True),
        ("stage1", "parallel_tf", True),
        ("stage1p5", "upgraded_df", True),
    }


def test_resolve_and_inspect_without_torch(tmp_path: Path) -> None:
    index = tmp_path / "index.jsonl"
    index.write_text(json.dumps({"key": "clip", "shard": "samples.tar", "encoded_latents": 12}))
    code = """
import sys
from solar.cli import main
for path in sys.argv[2:]:
    assert main(["config", "resolve", "--config", path]) == 0
assert main(["data", "inspect-video", sys.argv[1], "--max-tokens-per-rank", "50176"]) == 0
assert "torch" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", code, str(index), *map(str, VIDEO_CONFIGS.rglob("*.yaml"))],
        stdout=subprocess.DEVNULL,
        check=True,
    )


@pytest.mark.parametrize(
    "override", ["action=infer", "action=preencode", "data.variable_length=false"]
)
def test_invalid_routes(override: str) -> None:
    with pytest.raises(ConfigurationError, match="solar_video"):
        load_config(FIRST, [override])


@pytest.mark.parametrize(
    "override",
    [
        "train.global_batch_size=1",
        "model.camera_frames=1",
        "runtime.password=invalid",
        "runtime.label=hf_" + "x" * 24,
    ],
)
def test_invalid_settings_are_rejected_before_writing(override: str, tmp_path: Path) -> None:
    output = tmp_path / "resolved.json"
    assert (
        main(
            [
                "config",
                "resolve",
                "--config",
                str(FIRST),
                "--set",
                override,
                "--output",
                str(output),
            ]
        )
        == 2
    )
    assert not output.exists()


def test_renamed_config_uses_backend_and_launch_manifest(tmp_path: Path, monkeypatch) -> None:
    from solar.backends.solar_video import training

    path = tmp_path / "local.yaml"
    path.write_text(yaml.safe_dump(load_config(FIRST).values))
    seen = []
    monkeypatch.setattr(training, "run_training", lambda cfg: seen.append(cfg))
    out = tmp_path / "run"
    assert main(["train", "--config", str(path), "--set", f"runtime.output_dir={out}"]) == 0
    assert seen == [json.loads((out / "resolved-config.json").read_text())]
    assert json.loads((out / "launch-manifest.json").read_text())["route"].startswith(
        "solar_video:"
    )
    assert json.loads((out / "run-result.json").read_text())["status"] == "complete"
