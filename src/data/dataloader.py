"""DataLoader factories for individual and group training."""

from __future__ import annotations

from typing import Dict

import torch
from torch.utils.data import DataLoader

from ..utils.seed import set_seed
from .dataset import GroupDataset, IndividualRatingDataset, RatingData
from .groups import GroupCollection


def _generator(seed: int) -> torch.Generator:
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return gen


def individual_loaders(
    data: RatingData,
    batch_size: int = 64,
    seed: int = 42,
    num_workers: int = 0,
    eval_batch_size: int | None = None,
) -> Dict[str, DataLoader]:
    """Return ``{'train','val','test'}`` loaders over individual ratings."""
    eval_bs = eval_batch_size or max(batch_size, 1024)
    loaders: Dict[str, DataLoader] = {}
    for name in ("train", "val", "test"):
        split = getattr(data, name)
        ds = IndividualRatingDataset(split)
        loaders[name] = DataLoader(
            ds,
            batch_size=batch_size if name == "train" else eval_bs,
            shuffle=(name == "train"),
            num_workers=num_workers,
            generator=_generator(seed) if name == "train" else None,
            drop_last=False,
        )
    return loaders


def group_loaders(
    groups: Dict[str, GroupCollection],
    batch_size: int = 64,
    seed: int = 42,
    num_workers: int = 0,
    eval_batch_size: int | None = None,
) -> Dict[str, DataLoader]:
    """Return loaders over multi-hot group samples."""
    eval_bs = eval_batch_size or max(batch_size, 512)
    loaders: Dict[str, DataLoader] = {}
    for name, coll in groups.items():
        ds = GroupDataset(coll)
        loaders[name] = DataLoader(
            ds,
            batch_size=batch_size if name == "train" else eval_bs,
            shuffle=(name == "train"),
            num_workers=num_workers,
            generator=_generator(seed) if name == "train" else None,
            drop_last=False,
        )
    return loaders


def seed_worker(worker_id: int) -> None:  # pragma: no cover - only with workers>0
    set_seed(worker_id)
