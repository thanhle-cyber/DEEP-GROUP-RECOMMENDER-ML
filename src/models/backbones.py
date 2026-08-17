"""Individual rating-prediction backbones: GMF and NCF.

Both backbones expose two forward paths:

``forward(user_idx, item_idx)``
    classical individual prediction (embedding lookup);
``forward_from_user_latent(user_latent, item_idx)``
    the same head applied to an *externally supplied* user latent vector.

The second path is what makes group aggregation possible: the learned
aggregation MLP (or a simple embedding average) produces a vector living in the
user latent space, which is then pushed through the **frozen** backbone head.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class RatingBackbone(nn.Module):
    """Shared plumbing: embeddings, output activation, latent-space contract."""

    kind: str = "backbone"

    def __init__(
        self,
        n_users: int,
        n_items: int,
        factors: int = 8,
        output: str = "linear",
        rating_min: float = 1.0,
        rating_max: float = 5.0,
        init_std: float = 0.1,
        init_output_bias: bool = True,
    ):
        super().__init__()
        if n_users <= 0 or n_items <= 0:
            raise ValueError("n_users and n_items must be positive")
        if factors <= 0:
            raise ValueError("factors must be positive")
        self.n_users = int(n_users)
        self.n_items = int(n_items)
        self.factors = int(factors)
        self.output = str(output)
        self.rating_min = float(rating_min)
        self.rating_max = float(rating_max)
        self.init_std = float(init_std)
        self.init_output_bias = bool(init_output_bias)
        self.user_embedding = nn.Embedding(self.n_users, self.factors)
        self.item_embedding = nn.Embedding(self.n_items, self.factors)
        # std=0.1 (instead of the 0.01 often used for implicit-feedback NCF):
        # with a bilinear GMF head, std=0.01 makes the initial product ~1e-4 and
        # rating regression then converges extremely slowly.
        nn.init.normal_(self.user_embedding.weight, std=self.init_std)
        nn.init.normal_(self.item_embedding.weight, std=self.init_std)

    def _init_output_bias(self, layer: nn.Linear) -> None:
        """Start the regression head at the mid-point of the rating scale."""
        if self.init_output_bias and self.output != "sigmoid_scaled":
            nn.init.constant_(layer.bias, 0.5 * (self.rating_min + self.rating_max))
        else:
            nn.init.zeros_(layer.bias)

    # -- contract -----------------------------------------------------------
    @property
    def user_latent_dim(self) -> int:
        """Dimensionality expected by :meth:`forward_from_user_latent`."""
        return self.factors

    def _activate(self, score: torch.Tensor) -> torch.Tensor:
        if self.output == "sigmoid_scaled":
            return self.rating_min + (self.rating_max - self.rating_min) * torch.sigmoid(score)
        return score

    def head(self, user_latent: torch.Tensor, item_latent: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward_from_user_latent(
        self, user_latent: torch.Tensor, item_idx: torch.Tensor
    ) -> torch.Tensor:
        """Predict ratings for arbitrary user latent vectors. Returns ``(B,)``."""
        if user_latent.dim() != 2 or user_latent.shape[1] != self.user_latent_dim:
            raise ValueError(
                f"user_latent must have shape (B, {self.user_latent_dim}), "
                f"got {tuple(user_latent.shape)}"
            )
        item_latent = self.item_embedding(item_idx)
        return self._activate(self.head(user_latent, item_latent)).squeeze(-1)

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        """Individual prediction. Returns shape ``(B,)``."""
        return self.forward_from_user_latent(self.user_embedding(user_idx), item_idx)

    # -- metadata -----------------------------------------------------------
    def config(self) -> dict:
        return {
            "kind": self.kind,
            "n_users": self.n_users,
            "n_items": self.n_items,
            "factors": self.factors,
            "output": self.output,
            "rating_min": self.rating_min,
            "rating_max": self.rating_max,
            "init_std": self.init_std,
            "init_output_bias": self.init_output_bias,
        }


class GMF(RatingBackbone):
    """Generalised Matrix Factorisation: element-wise product + linear output."""

    kind = "gmf"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.out = nn.Linear(self.factors, 1)
        nn.init.xavier_uniform_(self.out.weight)
        self._init_output_bias(self.out)

    def head(self, user_latent: torch.Tensor, item_latent: torch.Tensor) -> torch.Tensor:
        return self.out(user_latent * item_latent)


class NCF(RatingBackbone):
    """Neural Collaborative Filtering: MLP tower over ``[user ; item]``."""

    kind = "ncf"

    def __init__(
        self,
        n_users: int,
        n_items: int,
        factors: int = 8,
        layers: Sequence[int] = (64, 32, 16, 8),
        dropout: float = 0.0,
        output: str = "linear",
        rating_min: float = 1.0,
        rating_max: float = 5.0,
        init_std: float = 0.1,
        init_output_bias: bool = True,
    ):
        super().__init__(
            n_users, n_items, factors=factors, output=output,
            rating_min=rating_min, rating_max=rating_max,
            init_std=init_std, init_output_bias=init_output_bias,
        )
        self.layers = [int(x) for x in layers]
        self.dropout = float(dropout)
        blocks: list[nn.Module] = []
        in_dim = 2 * self.factors
        for width in self.layers:
            blocks.append(nn.Linear(in_dim, width))
            blocks.append(nn.ReLU())
            if self.dropout > 0:
                blocks.append(nn.Dropout(self.dropout))
            in_dim = width
        self.mlp = nn.Sequential(*blocks)
        self.out = nn.Linear(in_dim, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        self._init_output_bias(self.out)

    def head(self, user_latent: torch.Tensor, item_latent: torch.Tensor) -> torch.Tensor:
        return self.out(self.mlp(torch.cat([user_latent, item_latent], dim=-1)))

    def config(self) -> dict:
        cfg = super().config()
        cfg.update({"layers": self.layers, "dropout": self.dropout})
        return cfg


BACKBONES = {"gmf": GMF, "ncf": NCF}


def build_backbone(
    kind: str,
    n_users: int,
    n_items: int,
    factors: int = 8,
    ncf_layers: Sequence[int] = (64, 32, 16, 8),
    dropout: float = 0.0,
    output: str = "linear",
    rating_min: float = 1.0,
    rating_max: float = 5.0,
    init_std: float = 0.1,
    init_output_bias: bool = True,
) -> RatingBackbone:
    """Factory used by training scripts, evaluation and the GUI."""
    key = (kind or "").lower()
    if key == "gmf":
        return GMF(
            n_users, n_items, factors=factors, output=output,
            rating_min=rating_min, rating_max=rating_max,
            init_std=init_std, init_output_bias=init_output_bias,
        )
    if key == "ncf":
        return NCF(
            n_users, n_items, factors=factors, layers=ncf_layers, dropout=dropout,
            output=output, rating_min=rating_min, rating_max=rating_max,
            init_std=init_std, init_output_bias=init_output_bias,
        )
    raise ValueError(f"Unknown backbone {kind!r}; expected 'gmf' or 'ncf'")
