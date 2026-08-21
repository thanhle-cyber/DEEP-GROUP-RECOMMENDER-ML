"""Most Popular and classical biased Matrix Factorisation baselines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import IndividualRatingDataset, RatingSplit


class MostPopular:
    """Popularity baseline fitted only on training interactions.

    Scores use a Bayesian-smoothed positive-interaction rate so items with one
    lucky rating do not outrank consistently liked, well-observed films.
    """

    def __init__(self, n_items: int, positive_threshold: float = 4.0, prior_weight: float = 10.0):
        self.n_items = int(n_items)
        self.positive_threshold = float(positive_threshold)
        self.prior_weight = float(prior_weight)
        self.item_scores = np.zeros(self.n_items, dtype=np.float32)

    def fit(self, split: RatingSplit) -> "MostPopular":
        counts = np.bincount(split.items, minlength=self.n_items).astype(np.float64)
        positive = np.bincount(
            split.items,
            weights=(split.ratings >= self.positive_threshold).astype(np.float64),
            minlength=self.n_items,
        )
        global_rate = float((split.ratings >= self.positive_threshold).mean())
        self.item_scores = (
            (positive + self.prior_weight * global_rate) / (counts + self.prior_weight)
        ).astype(np.float32)
        return self

    def score(self, user_indices, item_indices) -> np.ndarray:
        items = np.asarray(item_indices, dtype=np.int64)
        return self.item_scores[items]


class MatrixFactorization(nn.Module):
    """Classical biased explicit-rating matrix factorisation."""

    kind = "mf"

    def __init__(
        self,
        n_users: int,
        n_items: int,
        factors: int = 32,
        rating_min: float = 1.0,
        rating_max: float = 5.0,
    ):
        super().__init__()
        self.n_users = int(n_users)
        self.n_items = int(n_items)
        self.factors = int(factors)
        self.rating_min = float(rating_min)
        self.rating_max = float(rating_max)
        self.user_embedding = nn.Embedding(self.n_users, self.factors)
        self.item_embedding = nn.Embedding(self.n_items, self.factors)
        self.user_bias = nn.Embedding(self.n_users, 1)
        self.item_bias = nn.Embedding(self.n_items, 1)
        self.global_bias = nn.Parameter(torch.tensor(0.0))
        nn.init.normal_(self.user_embedding.weight, std=0.05)
        nn.init.normal_(self.item_embedding.weight, std=0.05)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        dot = (self.user_embedding(users) * self.item_embedding(items)).sum(dim=-1)
        raw = dot + self.user_bias(users).squeeze(-1) + self.item_bias(items).squeeze(-1)
        raw = raw + self.global_bias
        return self.rating_min + (self.rating_max - self.rating_min) * torch.sigmoid(raw)

    @torch.no_grad()
    def score(self, user_indices, item_indices, device: str | torch.device = "cpu") -> np.ndarray:
        self.eval()
        users = torch.as_tensor(user_indices, dtype=torch.long, device=device)
        items = torch.as_tensor(item_indices, dtype=torch.long, device=device)
        return self(users, items).detach().cpu().numpy()


@dataclass
class MFTrainResult:
    train_loss: list[float]
    val_loss: list[float]
    best_epoch: int


def train_matrix_factorization(
    model: MatrixFactorization,
    train: RatingSplit,
    val: RatingSplit,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    patience: int = 3,
    seed: int = 42,
    device: str | torch.device = "cpu",
) -> MFTrainResult:
    """Train MF with validation-based early stopping and best-weight restore."""
    generator = torch.Generator().manual_seed(int(seed))
    loader = DataLoader(
        IndividualRatingDataset(train), batch_size=int(batch_size), shuffle=True, generator=generator
    )
    val_loader = DataLoader(IndividualRatingDataset(val), batch_size=int(batch_size), shuffle=False)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    criterion = nn.MSELoss()
    best_loss, best_epoch, stale, best_state = float("inf"), 0, 0, None
    train_history: list[float] = []
    val_history: list[float] = []
    for epoch in range(1, int(epochs) + 1):
        model.train()
        total, count = 0.0, 0
        for users, items, ratings in loader:
            users, items, ratings = users.to(device), items.to(device), ratings.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(users, items), ratings)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * ratings.shape[0]
            count += int(ratings.shape[0])
        train_history.append(total / max(count, 1))
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for users, items, ratings in val_loader:
                ratings = ratings.to(device)
                loss = criterion(model(users.to(device), items.to(device)), ratings)
                total += float(loss.item()) * ratings.shape[0]
                count += int(ratings.shape[0])
        current = total / max(count, 1)
        val_history.append(current)
        if current < best_loss - 1e-8:
            best_loss, best_epoch, stale = current, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= int(patience):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return MFTrainResult(train_history, val_history, best_epoch)
