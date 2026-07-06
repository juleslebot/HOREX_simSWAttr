"""Configuration helpers for the HOREX simSWAttr workflow.

The public configuration file is ``config/horex_config.toml`` at the repository
root. Users can point to another file with the ``HOREX_CONFIG`` environment
variable or with the ``--config`` option in the core scripts.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import os
from pathlib import Path
import tomllib
from typing import Any, Mapping


DEFAULT_CONFIG: dict[str, Any] = {
    "paths": {
        "run_root": "~/run_specfem2d",
        "output_root": "~/run_specfem2d",
        "specfem2d_root": "~/specfem2D",
    },
    "environment": {
        "mamba_env": "ftan",
    },
    "build": {
        "cc": "gcc",
        "fc": "gfortran",
        "mpifc": "mpif90",
        "mpi_include": "",
    },
    "prediction": {
        "refy": 0,
        "nbt": 50,
        "tmin": 0.05,
        "tmax": 5.0,
        "tlog": True,
        "resample_dz_km": 0.1,
    },
    "aftan": {
        "nbgauss": 50,
        "channel": "*",
        "vmin": 2.0,
        "vmax": 3.0,
        "tmin": 0.05,
        "tmax": 1.5,
    },
    "inversion": {
        "lambda_l": 1.0,
        "ignore_receiv": 0,
    },
    "plotting": {
        "nbind": 5,
    },
}


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return repository_root() / "config" / "horex_config.toml"


def _deep_update(base: dict[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load configuration, merging user values over stable defaults."""

    config = deepcopy(DEFAULT_CONFIG)
    selected = path or os.environ.get("HOREX_CONFIG") or default_config_path()
    selected_path = expand_path(selected)

    if selected_path.exists():
        with selected_path.open("rb") as handle:
            _deep_update(config, tomllib.load(handle))

    config["_config_path"] = str(selected_path)
    return config


def get_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Alias kept short for notebooks."""

    return load_config(path)


def get_value(config: Mapping[str, Any], dotted_key: str, default: Any = None) -> Any:
    """Read a nested config value with ``section.name`` syntax."""

    current: Any = config
    for part in dotted_key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return default
        current = current[part]
    return current


def expand_path(path: str | os.PathLike[str]) -> Path:
    """Expand ``~`` and environment variables without requiring the path to exist."""

    return Path(os.path.expandvars(os.path.expanduser(str(path))))


def get_path(name: str, config: Mapping[str, Any] | None = None) -> Path:
    """Return an expanded path from the ``[paths]`` section.

    ``name`` may be either ``"run_root"`` or a dotted key such as
    ``"paths.run_root"``.
    """

    cfg = config if config is not None else load_config()
    key = name if "." in name else f"paths.{name}"
    value = get_value(cfg, key)
    if value is None:
        raise KeyError(f"Missing path setting: {key}")
    return expand_path(value)


def run_directory(run_name: str, root: str | os.PathLike[str] | None = None, config: Mapping[str, Any] | None = None) -> Path:
    base = expand_path(root) if root is not None else get_path("run_root", config)
    return base / run_name


def output_directory(run_name: str, root: str | os.PathLike[str] | None = None, config: Mapping[str, Any] | None = None) -> Path:
    base = expand_path(root) if root is not None else get_path("output_root", config)
    return base / run_name


def _stringify(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Read values from HOREX simSWAttr TOML configuration.")
    parser.add_argument("kind", choices=("value", "path"))
    parser.add_argument("key", help="Dotted key, for example paths.run_root or prediction.nbt")
    parser.add_argument("--config", help="Path to horex_config.toml", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.kind == "path":
        key = args.key if "." in args.key else f"paths.{args.key}"
        value = get_value(cfg, key, "")
        print(expand_path(value) if value else "")
    else:
        print(_stringify(get_value(cfg, args.key, "")))


if __name__ == "__main__":
    _main()
