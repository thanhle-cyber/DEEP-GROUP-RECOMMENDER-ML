"""Inference helpers that turn models + loaders into metric dictionaries."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.dataset import multi_hot_from_members
from .metrics import group_metrics, individual_metrics, metrics_by_group_size


@torch.no_grad()
def predict_individual(model: torch.nn.Module, loader: DataLoader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, trues = [], []
    for users, items, ratings in loader:
        out = model(users.to(device), items.to(device))
        preds.append(out.detach().cpu().numpy())
        trues.append(ratings.numpy())
    return np.concatenate(preds), np.concatenate(trues)


def evaluate_individual(model: torch.nn.Module, loader: DataLoader, device) -> Dict[str, float]:
    pred, true = predict_individual(model, loader, device)
    return individual_metrics(pred, true)


@torch.no_grad()
def predict_groups(model: torch.nn.Module, loader: DataLoader, device):
    """Run a group model / baseline over a group loader.

    Returns ``(pred, target, member_ratings, member_mask)`` as numpy arrays.
    """
    model.eval()
    preds, targets, ratings, masks = [], [], [], []
    for multi_hot, items, target, member_ratings, member_mask, _members in loader:
        out = model(multi_hot.to(device), items.to(device))
        preds.append(out.detach().cpu().numpy())
        targets.append(target.numpy())
        ratings.append(member_ratings.numpy())
        masks.append(member_mask.numpy())
    return (
        np.concatenate(preds),
        np.concatenate(targets),
        np.concatenate(ratings),
        np.concatenate(masks),
    )


def evaluate_groups(
    model: torch.nn.Module, loader: DataLoader, device, by_size: bool = False
) -> Dict:
    pred, target, ratings, mask = predict_groups(model, loader, device)
    out: Dict = group_metrics(pred, target, ratings, mask)
    out["n_groups"] = int(pred.shape[0])
    if by_size:
        out["by_group_size"] = metrics_by_group_size(pred, target, ratings, mask)
    return out


@torch.no_grad()
def predict_single_group(
    model: torch.nn.Module,
    member_indices,
    item_indices,
    n_users: int,
    device="cpu",
) -> np.ndarray:
    """Predict a group's rating for one or many items (used by the GUI).

    ``member_indices`` and ``item_indices`` are **0-based tensor indices**.
    """
    model.eval()
    items = torch.as_tensor(list(item_indices), dtype=torch.long, device=device)
    vec = multi_hot_from_members(member_indices, n_users).to(device)
    batch = vec.unsqueeze(0).expand(items.shape[0], n_users)
    out = model(batch, items)
    return out.detach().cpu().numpy()


@torch.no_grad()
def top_n_items_for_group(
    model: torch.nn.Module,
    member_indices,
    n_users: int,
    n_items: int,
    top_n: int = 10,
    device="cpu",
    exclude_items=None,
    batch_size: int = 512,
) -> list[tuple[int, float]]:
    """Rank every item for a group; returns ``[(item_index, score), ...]``."""
    scores = np.empty(n_items, dtype=np.float64)
    for start in range(0, n_items, batch_size):
        stop = min(start + batch_size, n_items)
        idx = list(range(start, stop))
        scores[start:stop] = predict_single_group(
            model, member_indices, idx, n_users, device=device
        )
    if exclude_items:
        for it in exclude_items:
            if 0 <= int(it) < n_items:
                scores[int(it)] = -np.inf
    order = np.argsort(-scores)[: max(int(top_n), 1)]
    return [(int(i), float(scores[i])) for i in order]
