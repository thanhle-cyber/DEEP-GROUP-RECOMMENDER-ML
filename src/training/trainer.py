"""Training loops for the individual backbones and the group aggregation MLP.

Both stages follow the paper's setup: **MAE loss**, **Adam**, **lr = 0.001**,
**batch size 64**, **early stopping** on the validation MAE. During the group
stage the individual backbone is frozen, so only the aggregation MLP receives
gradients.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..eval.evaluator import evaluate_groups, evaluate_individual
from ..utils.logging_utils import get_logger
from .early_stopping import EarlyStopping

LOGGER = get_logger("dgr.train")

LOSSES = {"mae": nn.L1Loss, "l1": nn.L1Loss, "mse": nn.MSELoss, "smooth_l1": nn.SmoothL1Loss}


@dataclass
class TrainResult:
    """Everything a caller needs after training."""

    model: nn.Module
    history: Dict[str, list] = field(default_factory=dict)
    best_epoch: int = -1
    best_monitor: float = float("nan")
    monitor: str = "val_mae"
    epochs_run: int = 0
    val_metrics: Dict[str, float] = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "best_epoch": self.best_epoch,
            "best_monitor": self.best_monitor,
            "monitor": self.monitor,
            "epochs_run": self.epochs_run,
            "val_metrics": self.val_metrics,
        }


def build_loss(name: str) -> nn.Module:
    key = (name or "mae").lower()
    if key not in LOSSES:
        raise ValueError(f"unknown loss {name!r}; options: {sorted(LOSSES)}")
    return LOSSES[key]()


def build_optimizer(params: Iterable[torch.nn.Parameter], cfg: Mapping) -> torch.optim.Optimizer:
    name = str(cfg.get("optimizer", "adam")).lower()
    lr = float(cfg.get("lr", 1e-3))
    wd = float(cfg.get("weight_decay", 0.0))
    params = list(params)
    if not params:
        raise ValueError("no trainable parameters found (is the whole model frozen?)")
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=float(cfg.get("momentum", 0.9)), weight_decay=wd)
    raise ValueError(f"unknown optimizer {name!r}")


def _early_stopper(cfg: Mapping) -> EarlyStopping:
    es_cfg = dict(cfg.get("early_stopping", {}) or {})
    return EarlyStopping(
        patience=int(es_cfg.get("patience", 5)),
        min_delta=float(es_cfg.get("min_delta", 1e-4)),
        mode=str(es_cfg.get("mode", "min")),
        restore_best=bool(es_cfg.get("restore_best", True)),
    )


def _monitor_key(cfg: Mapping) -> str:
    return str(dict(cfg.get("early_stopping", {}) or {}).get("monitor", "val_mae"))


def _pick_monitor(metrics: Mapping[str, float], monitor: str) -> float:
    key = monitor[4:] if monitor.startswith("val_") else monitor
    if key in metrics:
        return float(metrics[key])
    raise KeyError(f"monitor {monitor!r} not among available metrics {sorted(metrics)}")


# --------------------------------------------------------------------------- #
# Individual stage
# --------------------------------------------------------------------------- #
def train_individual(
    model: nn.Module,
    loaders: Mapping[str, DataLoader],
    cfg: Mapping,
    device: torch.device,
    log_every: int = 0,
) -> TrainResult:
    """Train a GMF/NCF backbone on individual ratings."""
    model.to(device)
    criterion = build_loss(cfg.get("loss", "mae"))
    optimizer = build_optimizer(model.parameters(), cfg)
    stopper = _early_stopper(cfg)
    monitor = _monitor_key(cfg)
    history: Dict[str, list] = {"train_loss": [], "val_mae": [], "val_rmse": []}
    epochs = int(cfg.get("epochs", 100))
    result = TrainResult(model=model, history=history, monitor=monitor)

    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for step, (users, items, ratings) in enumerate(loaders["train"], start=1):
            users, items = users.to(device), items.to(device)
            ratings = ratings.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(users, items), ratings)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * ratings.shape[0]
            seen += int(ratings.shape[0])
            if log_every and step % log_every == 0:
                LOGGER.info("epoch %d step %d loss %.4f", epoch, step, total / max(seen, 1))
        train_loss = total / max(seen, 1)
        val_metrics = evaluate_individual(model, loaders["val"], device)
        history["train_loss"].append(train_loss)
        history["val_mae"].append(val_metrics["mae"])
        history["val_rmse"].append(val_metrics["rmse"])
        value = _pick_monitor(val_metrics, monitor)
        improved = stopper.step(value, epoch=epoch, model=model)
        LOGGER.info(
            "[individual] epoch %d/%d train_%s=%.4f val_mae=%.4f val_rmse=%.4f%s",
            epoch, epochs, cfg.get("loss", "mae"), train_loss,
            val_metrics["mae"], val_metrics["rmse"], "  *" if improved else "",
        )
        result.epochs_run = epoch
        if stopper.should_stop:
            LOGGER.info("[individual] early stopping at epoch %d (best epoch %d)", epoch, stopper.best_epoch)
            break

    stopper.restore(model)
    result.best_epoch = stopper.best_epoch
    result.best_monitor = float(stopper.best if stopper.best is not None else float("nan"))
    result.val_metrics = evaluate_individual(model, loaders["val"], device)
    return result


# --------------------------------------------------------------------------- #
# Group stage
# --------------------------------------------------------------------------- #
def train_group(
    model: nn.Module,
    loaders: Mapping[str, DataLoader],
    cfg: Mapping,
    device: torch.device,
    log_every: int = 0,
) -> TrainResult:
    """Train the aggregation MLP of a GGMF/GNCF model (backbone frozen)."""
    model.to(device)
    criterion = build_loss(cfg.get("loss", "mae"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_optimizer(trainable, cfg)
    stopper = _early_stopper(cfg)
    monitor = _monitor_key(cfg)
    history: Dict[str, list] = {"train_loss": [], "val_mae": [], "val_group_mse_paper": []}
    epochs = int(cfg.get("epochs", 100))
    result = TrainResult(model=model, history=history, monitor=monitor)

    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for step, batch in enumerate(loaders["train"], start=1):
            multi_hot, items, targets = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(multi_hot, items), targets)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * targets.shape[0]
            seen += int(targets.shape[0])
            if log_every and step % log_every == 0:
                LOGGER.info("epoch %d step %d loss %.4f", epoch, step, total / max(seen, 1))
        train_loss = total / max(seen, 1)
        val_metrics = evaluate_groups(model, loaders["val"], device)
        history["train_loss"].append(train_loss)
        history["val_mae"].append(val_metrics["mae"])
        history["val_group_mse_paper"].append(val_metrics["group_mse_paper"])
        value = _pick_monitor(val_metrics, monitor)
        improved = stopper.step(value, epoch=epoch, model=model)
        LOGGER.info(
            "[group] epoch %d/%d train_%s=%.4f val_mae=%.4f val_group_mse_paper=%.4f%s",
            epoch, epochs, cfg.get("loss", "mae"), train_loss,
            val_metrics["mae"], val_metrics["group_mse_paper"], "  *" if improved else "",
        )
        result.epochs_run = epoch
        if stopper.should_stop:
            LOGGER.info("[group] early stopping at epoch %d (best epoch %d)", epoch, stopper.best_epoch)
            break

    stopper.restore(model)
    result.best_epoch = stopper.best_epoch
    result.best_monitor = float(stopper.best if stopper.best is not None else float("nan"))
    result.val_metrics = {
        k: v for k, v in evaluate_groups(model, loaders["val"], device).items()
        if isinstance(v, (int, float))
    }
    return result
