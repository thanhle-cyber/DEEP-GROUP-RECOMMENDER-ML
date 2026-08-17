"""Glue code shared by ``train.py``, ``evaluate.py`` and ``predict_gui.py``."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping

import torch

from .data.dataloader import group_loaders, individual_loaders
from .data.dataset import RatingData, build_rating_data
from .data.groups import GroupCollection, generate_group_splits
from .models.backbones import build_backbone
from .models.checkpoint import default_checkpoint_name
from .models.group_models import build_group_model
from .utils.config import Config
from .utils.paths import resolve

BACKBONE_KINDS = ("gmf", "ncf")
GROUP_OF = {"gmf": "ggmf", "ncf": "gncf"}


def prepare_data(cfg: Mapping) -> RatingData:
    """Build the individual rating splits described by *cfg*."""
    return build_rating_data(cfg)


def make_individual_loaders(cfg: Mapping, data: RatingData) -> Dict[str, torch.utils.data.DataLoader]:
    tcfg = dict(cfg.get("train_individual", {}))
    return individual_loaders(
        data,
        batch_size=int(tcfg.get("batch_size", 64)),
        seed=int(cfg.get("seed", 42)),
        num_workers=int(tcfg.get("num_workers", 0)),
    )


def make_group_data(cfg: Mapping, data: RatingData) -> Dict[str, GroupCollection]:
    return generate_group_splits(cfg, data)


def make_group_loaders(cfg: Mapping, groups: Dict[str, GroupCollection]):
    tcfg = dict(cfg.get("train_group", {}))
    return group_loaders(
        groups,
        batch_size=int(tcfg.get("batch_size", 64)),
        seed=int(cfg.get("seed", 42)),
        num_workers=int(tcfg.get("num_workers", 0)),
    )


def arch_dict(cfg: Mapping, data: RatingData, group: bool = False) -> dict:
    """Architecture metadata stored inside checkpoints."""
    mcfg = dict(cfg.get("model", {}))
    gcfg = dict(cfg.get("group", {}))
    arch = {
        "n_users": data.n_users,
        "n_items": data.n_items,
        "factors": int(mcfg.get("factors", 8)),
        "ncf_layers": list(mcfg.get("ncf_layers", [64, 32, 16, 8])),
        "dropout": float(mcfg.get("dropout", 0.0)),
        "output": str(mcfg.get("output", "linear")),
        "rating_min": data.rating_min,
        "rating_max": data.rating_max,
        "init_std": float(mcfg.get("init_std", 0.1)),
        "init_output_bias": bool(mcfg.get("init_output_bias", True)),
    }
    if group:
        arch.update(
            {
                "agg_layers": list(gcfg.get("agg_layers", [64, 32, 16, 8])),
                "agg_activation": str(gcfg.get("agg_activation", "relu")),
                "freeze_backbone": bool(gcfg.get("freeze_backbone", True)),
                "agg_final_activation": bool(gcfg.get("agg_final_activation", False)),
                "agg_normalize_input": bool(gcfg.get("agg_normalize_input", False)),
            }
        )
    return arch


def data_meta(cfg: Mapping, data: RatingData) -> dict:
    dcfg = dict(cfg.get("data", {}))
    meta = data.summary()
    meta.update({"dataset": dcfg.get("dataset", "ml-100k"), "synthetic": bool(dcfg.get("synthetic", False))})
    return meta


def new_backbone(cfg: Mapping, data: RatingData, kind: str):
    arch = arch_dict(cfg, data)
    return build_backbone(kind, **arch)


def new_group_model(cfg: Mapping, data: RatingData, kind: str, backbone=None):
    arch = arch_dict(cfg, data, group=True)
    return build_group_model(kind, backbone=backbone, **arch)


def checkpoints_dir(cfg: Mapping) -> Path:
    return resolve(dict(cfg.get("paths", {})).get("checkpoints_dir", "checkpoints"))


def outputs_dir(cfg: Mapping) -> Path:
    return resolve(dict(cfg.get("paths", {})).get("outputs_dir", "outputs"))


def individual_ckpt_path(cfg: Mapping, kind: str, tag: str | None = None) -> Path:
    return checkpoints_dir(cfg) / default_checkpoint_name(kind, tag=tag)


def group_ckpt_path(cfg: Mapping, kind: str, tag: str | None = None) -> Path:
    target = str(dict(cfg.get("group", {})).get("target", "mean"))
    return checkpoints_dir(cfg) / default_checkpoint_name(GROUP_OF[kind], target=target, tag=tag)


def resolve_model_kinds(spec: str) -> list[str]:
    spec = (spec or "both").lower()
    if spec in ("both", "all"):
        return list(BACKBONE_KINDS)
    if spec in BACKBONE_KINDS:
        return [spec]
    raise ValueError(f"--model must be gmf, ncf or both (got {spec!r})")


def apply_quick(cfg: Config) -> Config:
    """Shrink a config for a fast demo run without touching YAML files."""
    cfg = cfg.copy()
    cfg.set_path("data.max_ratings", min(int(cfg.get_path("data.max_ratings", 20000) or 20000), 20000))
    cfg.set_path("train_individual.epochs", 2)
    cfg.set_path("train_individual.batch_size", 256)
    cfg.set_path("train_individual.early_stopping.patience", 1)
    cfg.set_path("train_group.epochs", 2)
    cfg.set_path("train_group.batch_size", 256)
    cfg.set_path("train_group.early_stopping.patience", 1)
    cfg.set_path("group.n_groups_train", 2000)
    cfg.set_path("group.n_groups_val", 400)
    cfg.set_path("group.n_groups_test", 400)
    cfg.set_path("group.sizes", [3])
    return cfg
