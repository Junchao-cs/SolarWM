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
    assert len(paths) == 10
    assert len([p for p in paths if "lora384" in p.name]) == 7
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


@pytest.mark.parametrize("path", sorted(H3_RECIPES.glob("*.yaml")), ids=lambda p: p.stem)
def test_recipe_parallelism_follows_shot_mode(path: Path) -> None:
    from solar.backends.solar_video.config import validate_config

    single_sp = int(path.stem.rsplit("-sp", 1)[1])
    single = load_config(path).values
    assert single["distributed"]["sequence_parallel_size"] == single_sp
    assert single["train"]["global_batch_size"] == 256 // single_sp
    for mode in ("fixed", "variable"):
        resolved = load_config(
            path,
            ["data.shot_mode=multi", f"data.chunking.mode={mode}", "distributed.world_size=192"],
        )
        cfg = resolved.values
        contract = validate_config(cfg)
        assert cfg["distributed"]["sequence_parallel_size"] == contract.sequence_parallel_size == 8
        assert cfg["train"]["global_batch_size"] == 24
        assert contract.sequence_packing.max_sequence_tokens == (
            8 * cfg["train"]["sequence_packing"]["max_tokens_per_rank"]
        )
    raw = yaml.safe_load(path.read_text())
    raw["data"]["shot_mode"] = "multi"
    assert validate_config(raw).sequence_parallel_size == 8
    raw["data"]["shot_mode"] = "single"
    if raw["train"].get("whole_group_causal"):
        with pytest.raises(ConfigurationError, match="multi-shot"):
            validate_config(raw)
    else:
        assert validate_config(raw).sequence_parallel_size == single_sp


def test_explicit_sp_overrides_default_and_preserves_resolved_config(tmp_path: Path) -> None:
    opts = [
        "data.shot_mode=multi",
        "distributed.world_size=192",
        "train.gradient_accumulation_steps=2",
    ]
    resolved = load_config(FIRST, [*opts, "distributed.sequence_parallel_size=4"])
    assert resolved.values["distributed"]["sequence_parallel_size"] == 4
    assert resolved.values["train"]["global_batch_size"] == 96
    by_mode = load_config(FIRST, ["distributed.sequence_parallel_size.multi=4", *opts])
    assert by_mode.resolved_digest == resolved.resolved_digest
    assert load_config(FIRST, [*opts, "distributed.sequence_parallel_size=8"]).resolved_digest == (
        load_config(FIRST, opts).resolved_digest
    )
    saved = tmp_path / "resolved.json"
    saved.write_text(json.dumps(resolved.values))
    assert load_config(saved).resolved_digest == resolved.resolved_digest


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ("distributed.world_size=12", "divisible"),
        ("distributed.sequence_parallel_size=16", "attention heads"),
        ("distributed.sequence_parallel_size.multi=0", "positive integer"),
        ("distributed.sequence_parallel_size.single=true", "positive integer"),
        ("distributed.sequence_parallel_size={single: 2}", "single and multi"),
        ("train.global_batch_size=128", "global_batch_size"),
    ],
)
def test_invalid_multi_shot_parallel_settings(override: str, match: str) -> None:
    with pytest.raises(ConfigurationError, match=match):
        cfg = load_config(FIRST, ["data.shot_mode=multi", override])
        load_backend("solar_video").validate_config(cfg.values)


def test_multi_shot_train_records_effective_parallelism(tmp_path: Path, monkeypatch) -> None:
    from solar.backends.solar_video import training

    configs = []
    monkeypatch.setattr(training, "run_training", configs.append)
    out = tmp_path / "multi"
    args = ["train", "--config", str(FIRST)]
    for override in (
        "data.shot_mode=multi",
        "distributed.world_size=192",
        f"runtime.output_dir={out}",
    ):
        args.extend(["--set", override])
    assert main(args) == 0
    saved = json.loads((out / "resolved-config.json").read_text())
    assert configs == [saved]
    assert saved["distributed"]["sequence_parallel_size"] == 8
    assert saved["train"]["global_batch_size"] == 24
