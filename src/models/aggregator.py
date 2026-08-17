"""Learned group aggregation MLP.

The group ``G`` is represented as a **multi-hot vector** over all users
(943 for MovieLens 100K). A fully-connected network with ReLU activations,
``943 -> 64 -> 32 -> 16 -> 8``, projects that vector into the user latent space
of the (frozen) individual backbone.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

ACTIVATIONS = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "gelu": nn.GELU,
}


class GroupAggregationMLP(nn.Module):
    """Multi-hot group vector -> user latent vector.

    Parameters
    ----------
    n_users
        Input dimension (943 for MovieLens 100K).
    layers
        Widths of the MLP. The **last** width must equal the backbone latent
        dimension (paper: ``[64, 32, 16, 8]`` with ``factors = 8``).
    activation
        Hidden activation, ``relu`` in the paper.
    final_activation
        Whether to also apply the activation to the output layer. Default
        ``False``: a linear projection keeps the latent space unconstrained
        (ReLU would force non-negative latent factors and measurably hurt GMF).
    normalize_input
        If ``True`` the multi-hot vector is divided by the group size, which
        makes the input scale independent of ``|G|``. Default ``False`` (plain
        multi-hot, as described in the paper).
    """

    def __init__(
        self,
        n_users: int,
        layers: Sequence[int] = (64, 32, 16, 8),
        activation: str = "relu",
        dropout: float = 0.0,
        final_activation: bool = False,
        normalize_input: bool = False,
    ):
        super().__init__()
        layers = [int(x) for x in layers]
        if not layers:
            raise ValueError("aggregation layers must not be empty")
        act_key = (activation or "relu").lower()
        if act_key not in ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}; options: {sorted(ACTIVATIONS)}")
        self.n_users = int(n_users)
        self.layers = layers
        self.activation = act_key
        self.dropout = float(dropout)
        self.final_activation = bool(final_activation)
        self.normalize_input = bool(normalize_input)

        act_cls = ACTIVATIONS[act_key]
        blocks: list[nn.Module] = []
        in_dim = self.n_users
        for i, width in enumerate(layers):
            blocks.append(nn.Linear(in_dim, width))
            is_last = i == len(layers) - 1
            if not is_last or self.final_activation:
                blocks.append(act_cls())
                if self.dropout > 0:
                    blocks.append(nn.Dropout(self.dropout))
            in_dim = width
        self.net = nn.Sequential(*blocks)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    @property
    def out_dim(self) -> int:
        return self.layers[-1]

    def forward(self, multi_hot: torch.Tensor) -> torch.Tensor:
        """``(B, n_users)`` multi-hot -> ``(B, out_dim)`` latent vectors."""
        if multi_hot.dim() != 2 or multi_hot.shape[1] != self.n_users:
            raise ValueError(
                f"multi_hot must have shape (B, {self.n_users}), got {tuple(multi_hot.shape)}"
            )
        x = multi_hot.float()
        if self.normalize_input:
            x = x / x.sum(dim=1, keepdim=True).clamp(min=1.0)
        return self.net(x)

    def config(self) -> dict:
        return {
            "n_users": self.n_users,
            "layers": self.layers,
            "activation": self.activation,
            "dropout": self.dropout,
            "final_activation": self.final_activation,
            "normalize_input": self.normalize_input,
        }
