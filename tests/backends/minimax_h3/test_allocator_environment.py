from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
MEMORY = "configs/solar_wm_audio/minimax_h3/memory-stage1-inversecfg-158f-audio-lora384-sp2.yaml"


@pytest.mark.parametrize(
    "action,config,override,expected",
    [
        ("train", MEMORY, None, "expandable_segments:True"),
        ("train", MEMORY, "expandable_segments:False", "expandable_segments:False"),
        ("train", MEMORY, "max_split_size_mb:128", "max_split_size_mb:128"),
        (
            "train",
            "configs/solar_wm_audio/minimax_h3/event-stage1-inversecfg-158f-audio-lora384-sp2.yaml",
            None,
            None,
        ),
        (
            "train",
            "configs/solar_wm_audio/minimax_h3/stage1-inversecfg-158f-audio-lora384-sp2.yaml",
            None,
            None,
        ),
        ("train", "configs/solar_wm/minimax_h3/stage1-158f-lora384-w6-sp2.yaml", None, None),
        ("infer", "configs/solar_wm/minimax_h3/infer-158f-lora384-sp2.yaml", None, None),
        ("preencode", "configs/solar_wm/minimax_h3/preencode-158f.yaml", None, None),
    ],
)
def test_allocator_environment_is_ready_before_torch_import(
    tmp_path: Path, action: str, config: str, override: str | None, expected: str | None
) -> None:
    # A fresh interpreter catches accidental early torch imports in the real CLI
    # path without requiring CUDA, model files, or the optional H3 dependencies.
    code = textwrap.dedent(
        """
        import importlib.abc
        import os
        import sys
        import types

        class TorchBoundaryReached(Exception):
            pass

        class TorchBoundary(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "torch":
                    assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == EXPECTED
                    raise TorchBoundaryReached

        sys.meta_path.insert(0, TorchBoundary())
        for name in ("diffusers", "transformers"):
            sys.modules[name] = types.ModuleType(name)

        from solar.cli import main

        try:
            main(sys.argv[1:])
        except TorchBoundaryReached:
            pass
        else:
            raise AssertionError("CLI did not reach the torch import boundary")
        """
    ).replace("EXPECTED", repr(expected))
    environment = {**os.environ, "PYTHONPATH": str(ROOT)}
    environment.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    if override is not None:
        environment["PYTORCH_CUDA_ALLOC_CONF"] = override
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            action,
            "--config",
            str(ROOT / config),
            "--set",
            f"runtime.output_dir={tmp_path / 'run'}",
            *(
                ["--set", f"validation.stage2_adapter.path={tmp_path / 'stage2'}"]
                if Path(config).name.startswith(("memory-stage1-", "event-stage1-"))
                else []
            ),
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
