"""Load benchmark YAML configurations with recursive mapping overrides."""

from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _merge(base, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def _read(path, chain=()):
    path = path.resolve()
    if path in chain:
        raise ValueError(f"Circular configuration inheritance at {path}")
    with path.open() as stream:
        values = yaml.safe_load(stream)
    base = values.pop("_base_", None)
    if base is None:
        return values
    return _merge(_read(path.parent / base, (*chain, path)), values)


def _as_namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _as_namespace(child) for key, child in value.items()})
    return value


def load_config(path, data_root=None):
    values = _read(Path(path))
    for name in ("train_dataset", "test_dataset"):
        dataset = values[name]
        dataset["dataset_dir"] = str(
            Path(data_root).resolve() if data_root is not None else ROOT / dataset["dataset_dir"]
        )
    prior = values["pose_net"]["semantic_prior"]
    prior["path"] = str(ROOT / prior["path"])
    return _as_namespace(values)
