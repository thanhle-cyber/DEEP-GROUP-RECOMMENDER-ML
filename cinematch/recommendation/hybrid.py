"""Hybrid Neural Collaborative Filtering model and training utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.data.dataset import RatingSplit


class HybridNCF(nn.Module):
    """NCF combining IDs, history, structured metadata and frozen text vectors."""

    kind = "hybrid_ncf"

    def __init__(
        self,
        n_users: int,
        n_items: int,
        history_dim: int,
        metadata_dim: int,
        text_dim: int,
        factors: int = 16,
        feature_dim: int = 16,
        layers: Sequence[int] = (128, 64, 32),
        dropout: float = 0.1,
        rating_min: float = 1.0,
        rating_max: float = 5.0,
    ):
        super().__init__()
        self.n_users, self.n_items = int(n_users), int(n_items)
        self.history_dim, self.metadata_dim, self.text_dim = int(history_dim), int(metadata_dim), int(text_dim)
        self.factors, self.feature_dim = int(factors), int(feature_dim)
        self.layers = [int(width) for width in layers]
        self.dropout = float(dropout)
        self.rating_min, self.rating_max = float(rating_min), float(rating_max)
        self.user_embedding = nn.Embedding(self.n_users, self.factors)
        self.item_embedding = nn.Embedding(self.n_items, self.factors)
        self.history_projection = nn.Linear(self.history_dim, self.feature_dim)
        self.metadata_projection = nn.Linear(self.metadata_dim, self.feature_dim)
        self.user_text_projection = nn.Linear(self.text_dim, self.feature_dim)
        self.movie_text_projection = nn.Linear(self.text_dim, self.feature_dim)
        input_dim = 2 * self.factors + 4 * self.feature_dim
        blocks: list[nn.Module] = []
        for width in self.layers:
            blocks.extend([nn.Linear(input_dim, width), nn.ReLU()])
            if self.dropout:
                blocks.append(nn.Dropout(self.dropout))
            input_dim = width
        self.mlp = nn.Sequential(*blocks)
        self.out = nn.Linear(input_dim, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.user_embedding.weight, std=0.05)
        nn.init.normal_(self.item_embedding.weight, std=0.05)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        users: torch.Tensor,
        items: torch.Tensor,
        user_history: torch.Tensor,
        user_text: torch.Tensor,
        movie_metadata: torch.Tensor,
        movie_text: torch.Tensor,
        known_user: torch.Tensor | None = None,
        known_item: torch.Tensor | None = None,
    ) -> torch.Tensor:
        user_id = self.user_embedding(users)
        item_id = self.item_embedding(items)
        if known_user is not None:
            user_id = user_id * known_user.float().reshape(-1, 1)
        if known_item is not None:
            item_id = item_id * known_item.float().reshape(-1, 1)
        features = torch.cat(
            [
                user_id,
                item_id,
                torch.relu(self.history_projection(user_history)),
                torch.relu(self.user_text_projection(user_text)),
                torch.relu(self.metadata_projection(movie_metadata)),
                torch.relu(self.movie_text_projection(movie_text)),
            ],
            dim=-1,
        )
        raw = self.out(self.mlp(features)).squeeze(-1)
        return self.rating_min + (self.rating_max - self.rating_min) * torch.sigmoid(raw)

    def config(self) -> dict:
        return {
            "kind": self.kind, "n_users": self.n_users, "n_items": self.n_items,
            "history_dim": self.history_dim, "metadata_dim": self.metadata_dim,
            "text_dim": self.text_dim, "factors": self.factors,
            "feature_dim": self.feature_dim, "layers": self.layers, "dropout": self.dropout,
            "rating_min": self.rating_min, "rating_max": self.rating_max,
        }


class HybridRatingDataset(Dataset):
    def __init__(
        self,
        split: RatingSplit,
        user_history: np.ndarray,
        user_text: np.ndarray,
        movie_metadata: np.ndarray,
        movie_text: np.ndarray,
    ):
        self.split = split
        self.user_history = torch.as_tensor(user_history, dtype=torch.float32)
        self.user_text = torch.as_tensor(user_text, dtype=torch.float32)
        self.movie_metadata = torch.as_tensor(movie_metadata, dtype=torch.float32)
        self.movie_text = torch.as_tensor(movie_text, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, index: int):
        user, item = int(self.split.users[index]), int(self.split.items[index])
        return (
            torch.tensor(user, dtype=torch.long), torch.tensor(item, dtype=torch.long),
            self.user_history[user], self.user_text[user],
            self.movie_metadata[item], self.movie_text[item],
            torch.tensor(float(self.split.ratings[index]), dtype=torch.float32),
        )


@dataclass
class HybridTrainResult:
    train_loss: list[float]
    val_loss: list[float]
    best_epoch: int


def train_hybrid_ncf(
    model: HybridNCF,
    train_dataset: HybridRatingDataset,
    val_dataset: HybridRatingDataset,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1e-3,
    patience: int = 3,
    seed: int = 42,
    device: str | torch.device = "cpu",
) -> HybridTrainResult:
    generator = torch.Generator().manual_seed(int(seed))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-5)
    criterion = nn.MSELoss()
    best, best_epoch, stale, best_state = float("inf"), 0, 0, None
    train_losses, val_losses = [], []
    for epoch in range(1, int(epochs) + 1):
        model.train()
        total, count = 0.0, 0
        for batch in train_loader:
            *inputs, ratings = [tensor.to(device) for tensor in batch]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(*inputs), ratings)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * ratings.shape[0]
            count += int(ratings.shape[0])
        train_losses.append(total / max(count, 1))
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                *inputs, ratings = [tensor.to(device) for tensor in batch]
                loss = criterion(model(*inputs), ratings)
                total += float(loss.item()) * ratings.shape[0]
                count += int(ratings.shape[0])
        current = total / max(count, 1)
        val_losses.append(current)
        if current < best - 1e-8:
            best, best_epoch, stale = current, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= int(patience):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return HybridTrainResult(train_losses, val_losses, best_epoch)


class HybridScorer:
    """Vectorised scorer adapter used by ranking and group recommendation."""

    def __init__(self, model, user_history, user_text, movie_metadata, movie_text, device="cpu"):
        self.model, self.device = model.to(device).eval(), torch.device(device)
        self.user_history = torch.as_tensor(user_history, dtype=torch.float32, device=self.device)
        self.user_text = torch.as_tensor(user_text, dtype=torch.float32, device=self.device)
        self.movie_metadata = torch.as_tensor(movie_metadata, dtype=torch.float32, device=self.device)
        self.movie_text = torch.as_tensor(movie_text, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def score(self, user_indices, item_indices) -> np.ndarray:
        users = torch.as_tensor(user_indices, dtype=torch.long, device=self.device)
        items = torch.as_tensor(item_indices, dtype=torch.long, device=self.device)
        return self.model(
            users, items, self.user_history[users], self.user_text[users],
            self.movie_metadata[items], self.movie_text[items],
        ).detach().cpu().numpy()
