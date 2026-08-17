"""Shared pytest fixtures. Everything runs on tiny synthetic data (CPU only)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import build_rating_data  # noqa: E402
from src.data.groups import generate_groups  # noqa: E402
from src.utils.config import Config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


@pytest.fixture(autouse=True)
def _seeded():
    set_seed(1234)
    torch.set_num_threads(1)


@pytest.fixture
def tiny_config() -> Config:
    return Config(
        {
            "seed": 7,
            "device": "cpu",
            "data": {
                "synthetic": True,
                "synthetic_n_users": 40,
                "synthetic_n_items": 30,
                "synthetic_n_ratings": 1200,
                "val_ratio": 0.15,
                "test_ratio": 0.15,
                "rating_min": 1.0,
                "rating_max": 5.0,
            },
            "model": {"factors": 8, "ncf_layers": [16, 8], "dropout": 0.0, "output": "linear"},
            "group": {
                "agg_layers": [16, 8],
                "agg_activation": "relu",
                "freeze_backbone": True,
                "sizes": [2, 3],
                "n_groups_train": 120,
                "n_groups_val": 40,
                "n_groups_test": 40,
                "target": "mean",
                "split_aware": False,
            },
            "train_individual": {
                "epochs": 1, "batch_size": 128, "lr": 0.01, "optimizer": "adam", "loss": "mae",
                "early_stopping": {"patience": 1, "min_delta": 0.0, "monitor": "val_mae"},
            },
            "train_group": {
                "epochs": 1, "batch_size": 64, "lr": 0.01, "optimizer": "adam", "loss": "mae",
                "early_stopping": {"patience": 1, "min_delta": 0.0, "monitor": "val_mae"},
            },
            "paths": {"checkpoints_dir": "checkpoints", "outputs_dir": "outputs"},
        }
    )


@pytest.fixture
def tiny_data(tiny_config):
    return build_rating_data(tiny_config)


@pytest.fixture
def tiny_groups(tiny_data):
    return generate_groups(
        tiny_data.train.users,
        tiny_data.train.items,
        tiny_data.train.ratings,
        n_groups=60,
        sizes=[2, 3],
        target="mean",
        n_users=tiny_data.n_users,
        n_items=tiny_data.n_items,
        seed=3,
    )
