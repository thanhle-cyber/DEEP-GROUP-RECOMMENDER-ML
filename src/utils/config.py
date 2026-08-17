"""YAML configuration loading with dotted access and CLI overrides."""

from __future__ import annotations

import copy
from typing import Any, Iterable, Mapping

import yaml

from .paths import resolve


class Config(dict):
    """A ``dict`` with dotted ``get``/``set`` helpers (``"train_individual.lr"``)."""

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    def set_path(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node: Any = self
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                node[part] = {}
            node = node[part]
        node[parts[-1]] = value

    def copy(self) -> "Config":  # type: ignore[override]
        return Config(copy.deepcopy(dict(self)))


def _coerce(text: str) -> Any:
    """Parse a CLI override value using YAML semantics (int/float/bool/list)."""
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def deep_update(base: dict, extra: Mapping) -> dict:
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def load_config(
    path: str | None = None,
    overrides: Iterable[str] | None = None,
) -> Config:
    """Load a YAML config file and apply ``key.sub=value`` overrides.

    ``configs/default.yaml`` is always loaded first so that partial configs only
    need to state their differences.
    """
    default_file = resolve("configs/default.yaml")
    data: dict = {}
    if default_file.exists():
        with open(default_file, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    if path is not None:
        cfg_file = resolve(path)
        if not cfg_file.exists():
            raise FileNotFoundError(f"Config file not found: {cfg_file}")
        if cfg_file != default_file:
            with open(cfg_file, "r", encoding="utf-8") as fh:
                deep_update(data, yaml.safe_load(fh) or {})
    cfg = Config(data)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got: {item!r}")
        key, raw = item.split("=", 1)
        cfg.set_path(key.strip(), _coerce(raw.strip()))
    return cfg


def save_config(cfg: Mapping, path: str) -> None:
    from .paths import ensure_parent

    out = ensure_parent(path)
    with open(out, "w", encoding="utf-8") as fh:
        yaml.safe_dump(dict(cfg), fh, sort_keys=False, allow_unicode=True)
