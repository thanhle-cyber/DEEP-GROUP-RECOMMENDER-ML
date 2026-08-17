"""Checkpoint saving/loading with enough metadata to rebuild models blindly.

A checkpoint is a ``torch.save`` dict:

.. code-block:: python

    {
      "format": "dgr-ckpt-1",
      "model_type": "gmf" | "ncf" | "ggmf" | "gncf",
      "stage": "individual" | "group",
      "state_dict": {...},
      "arch": {...},          # everything needed by build_* factories
      "data": {...},          # n_users, n_items, rating range, dataset name
      "train": {...},         # hyper-parameters actually used
      "metrics": {...},       # best validation / test metrics
      "created_at": "ISO-8601",
      "versions": {"torch": ..., "project": ...},
    }

The GUI (``predict_gui.py``) only needs the file: :func:`load_model` fully
reconstructs the architecture from ``arch`` - no config file required.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any, Mapping

import torch

from .. import __version__ as PROJECT_VERSION
from ..utils.paths import ensure_parent, resolve
from .backbones import RatingBackbone, build_backbone
from .baselines import build_baseline
from .group_models import GroupModel, build_group_model

CKPT_FORMAT = "dgr-ckpt-1"
INDIVIDUAL_TYPES = ("gmf", "ncf")
GROUP_TYPES = ("ggmf", "gncf")
BACKBONE_OF = {"ggmf": "gmf", "gncf": "ncf"}


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    model_type: str,
    stage: str,
    arch: Mapping[str, Any],
    data_meta: Mapping[str, Any],
    train_meta: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    out = ensure_parent(path)
    blob = {
        "format": CKPT_FORMAT,
        "model_type": model_type,
        "stage": stage,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "arch": dict(arch),
        "data": dict(data_meta),
        "train": dict(train_meta or {}),
        "metrics": dict(metrics or {}),
        "created_at": _now(),
        "versions": {"torch": torch.__version__, "project": PROJECT_VERSION},
    }
    if extra:
        blob["extra"] = dict(extra)
    torch.save(blob, out)
    return out


def load_raw(path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    p = resolve(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    blob = torch.load(p, map_location=map_location, weights_only=False)
    if not isinstance(blob, dict) or "state_dict" not in blob:
        raise ValueError(f"{p} is not a recognised checkpoint")
    return blob


def describe(path: str | Path) -> dict:
    """Human-readable summary of a checkpoint (used by the GUI)."""
    blob = load_raw(path)
    return {
        "path": str(resolve(path)),
        "model_type": blob.get("model_type"),
        "stage": blob.get("stage"),
        "created_at": blob.get("created_at"),
        "n_users": blob.get("data", {}).get("n_users"),
        "n_items": blob.get("data", {}).get("n_items"),
        "factors": blob.get("arch", {}).get("factors"),
        "target": blob.get("train", {}).get("target"),
        "metrics": blob.get("metrics", {}),
    }


def build_from_arch(model_type: str, arch: Mapping[str, Any]) -> torch.nn.Module:
    """Instantiate a model (random weights) from an ``arch`` dict."""
    mt = model_type.lower()
    common = dict(
        n_users=int(arch["n_users"]),
        n_items=int(arch["n_items"]),
        factors=int(arch.get("factors", 8)),
        ncf_layers=list(arch.get("ncf_layers", [64, 32, 16, 8])),
        dropout=float(arch.get("dropout", 0.0)),
        output=str(arch.get("output", "linear")),
        rating_min=float(arch.get("rating_min", 1.0)),
        rating_max=float(arch.get("rating_max", 5.0)),
        init_std=float(arch.get("init_std", 0.1)),
        init_output_bias=bool(arch.get("init_output_bias", True)),
    )
    if mt in INDIVIDUAL_TYPES:
        return build_backbone(mt, **common)
    if mt in GROUP_TYPES:
        return build_group_model(
            BACKBONE_OF[mt],
            agg_layers=list(arch.get("agg_layers", [64, 32, 16, 8])),
            agg_activation=str(arch.get("agg_activation", "relu")),
            freeze_backbone=bool(arch.get("freeze_backbone", True)),
            agg_final_activation=bool(arch.get("agg_final_activation", False)),
            agg_normalize_input=bool(arch.get("agg_normalize_input", False)),
            **common,
        )
    raise ValueError(f"Unknown model_type {model_type!r}")


def load_model(
    path: str | Path,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> tuple[torch.nn.Module, dict]:
    """Load a checkpoint and return ``(model_in_eval_mode, metadata_blob)``."""
    blob = load_raw(path, map_location="cpu")
    model = build_from_arch(str(blob["model_type"]), blob["arch"])
    model.load_state_dict(blob["state_dict"], strict=strict)
    model.to(device)
    model.eval()
    return model, blob


def load_backbone(path: str | Path, device: str | torch.device = "cpu") -> tuple[RatingBackbone, dict]:
    """Load an individual checkpoint, raising if it is a group checkpoint."""
    model, blob = load_model(path, device=device)
    if not isinstance(model, RatingBackbone):
        raise ValueError(f"{path} holds a '{blob['model_type']}' model, not a GMF/NCF backbone")
    return model, blob


def load_group_model(path: str | Path, device: str | torch.device = "cpu") -> tuple[GroupModel, dict]:
    model, blob = load_model(path, device=device)
    if not isinstance(model, GroupModel):
        raise ValueError(f"{path} holds a '{blob['model_type']}' model, not a GGMF/GNCF model")
    return model, blob


def baseline_from_checkpoint(
    variant: str, path: str | Path, device: str | torch.device = "cpu"
):
    """Build ``IPA-*`` / ``MO-AVG-*`` from an individual backbone checkpoint."""
    backbone, blob = load_backbone(path, device=device)
    model = build_baseline(variant, backbone).to(device)
    model.eval()
    return model, blob


def default_checkpoint_name(model_type: str, target: str | None = None, tag: str | None = None) -> str:
    parts = [model_type]
    if model_type in GROUP_TYPES and target:
        parts.append(target)
    if tag:
        parts.append(tag)
    return "_".join(parts) + ".pt"


def list_checkpoints(directory: str | Path = "checkpoints") -> list[dict]:
    """Return descriptions of every readable checkpoint in *directory*."""
    root = resolve(directory)
    out: list[dict] = []
    if not root.exists():
        return out
    for p in sorted(root.rglob("*.pt")):
        try:
            out.append(describe(p))
        except Exception as exc:  # pragma: no cover - defensive for the GUI
            out.append({"path": str(p), "error": str(exc)})
    return out
