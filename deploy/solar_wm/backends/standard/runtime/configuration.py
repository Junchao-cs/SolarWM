"""Validate standard deployment configuration; scene utilities are shared."""
import json
from pathlib import Path
from deploy.solar_wm.shared.configuration import file_sha256 as file_sha256, load_scenes as load_scenes


def load_config(path):
    path = Path(path).resolve(strict=True)
    data = json.loads(path.read_text())
    required = {"model_config", "silence", "scenes", "state_directory", "cache_directory"}
    if not required <= data.keys():
        raise ValueError("missing deployment fields: " + str(sorted(required - data.keys())))
    if data.get("operator_profile"):
        raise ValueError("external operator profiles are no longer supported; configure a fresh deployment")
    for name in required | ({"streamrender_weights"} & data.keys()):
        value = Path(data[name]).expanduser()
        data[name] = str((path.parent / value).resolve()) if not value.is_absolute() else str(value.resolve())
    for name in ("model_config", "silence", "scenes"):
        if not Path(data[name]).is_file():
            raise FileNotFoundError(data[name])
    data.setdefault("host", "127.0.0.1")
    data.setdefault("port", 8900)
    data.setdefault("media_port", 8901)
    data.setdefault("vae_backend", "current")
    data.setdefault("vae_ranks", 8)
    data.setdefault("graph_capacity", 2)
    data.setdefault("acceleration", "tuned")
    if data["acceleration"] != "tuned":
        raise ValueError("this Standard deployment requires tuned acceleration")
    if data["vae_backend"] not in ("current", "streamrender"):
        raise ValueError("unknown VAE")
    if data["vae_backend"] == "streamrender" and not data.get("streamrender_weights"):
        raise ValueError("streamrender_weights is required for StreamRender")
    if type(data["graph_capacity"]) is not int or data["graph_capacity"] < 1:
        raise ValueError("positive graph_capacity required")
    if data["vae_ranks"] not in (7, 8):
        raise ValueError("current VAE supports seven or eight ranks")
    if data["host"] not in ("127.0.0.1", "::1"):
        raise ValueError("use an authenticated reverse proxy for shared access")
    if data["port"] == data["media_port"]:
        raise ValueError("control and media ports must be separate")
    data["configuration_path"] = str(path)
    return data


def validate_prompt_length(length):
    if type(length) is not int or not 1000 <= length <= 1300:
        raise ValueError(f"Standard requires 1000..1300 actual conditioning tokens; got {length}.")
