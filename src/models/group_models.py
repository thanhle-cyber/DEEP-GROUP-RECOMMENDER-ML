"""Proposed group models GGMF / GNCF and the multi-hot-average baseline model.

``GroupModel`` = learned aggregation MLP + frozen individual backbone.

* ``GGMF`` -> aggregation MLP + frozen :class:`~src.models.backbones.GMF`
* ``GNCF`` -> aggregation MLP + frozen :class:`~src.models.backbones.NCF`
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .aggregator import GroupAggregationMLP
from .backbones import RatingBackbone, build_backbone


class GroupModel(nn.Module):
    """Group recommender: multi-hot group -> latent -> frozen backbone head."""

    def __init__(
        self,
        backbone: RatingBackbone,
        aggregator: GroupAggregationMLP,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        if aggregator.out_dim != backbone.user_latent_dim:
            raise ValueError(
                f"aggregation output dim {aggregator.out_dim} != backbone latent dim "
                f"{backbone.user_latent_dim}; last entry of group.agg_layers must equal "
                f"model.factors"
            )
        if aggregator.n_users != backbone.n_users:
            raise ValueError(
                f"aggregator expects {aggregator.n_users} users but backbone has "
                f"{backbone.n_users}"
            )
        self.backbone = backbone
        self.aggregator = aggregator
        self.freeze_backbone = bool(freeze_backbone)
        if self.freeze_backbone:
            self.freeze()

    # -- freezing -----------------------------------------------------------
    def freeze(self) -> None:
        """Freeze every backbone parameter (paper: backbone is not fine-tuned)."""
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()
        self.freeze_backbone = True

    def unfreeze(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(True)
        self.freeze_backbone = False

    def train(self, mode: bool = True):  # keep the frozen backbone in eval mode
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def trainable_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)

    # -- forward ------------------------------------------------------------
    def group_latent(self, multi_hot: torch.Tensor) -> torch.Tensor:
        return self.aggregator(multi_hot)

    def forward(self, multi_hot: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        """``(B, n_users)`` multi-hot + ``(B,)`` items -> ``(B,)`` group ratings."""
        return self.backbone.forward_from_user_latent(self.group_latent(multi_hot), item_idx)

    @property
    def name(self) -> str:
        return {"gmf": "ggmf", "ncf": "gncf"}.get(self.backbone.kind, f"g{self.backbone.kind}")

    def config(self) -> dict:
        return {
            "model": self.name,
            "backbone": self.backbone.config(),
            "aggregator": self.aggregator.config(),
            "freeze_backbone": self.freeze_backbone,
        }


def build_group_model(
    backbone_kind: str,
    n_users: int,
    n_items: int,
    factors: int = 8,
    ncf_layers: Sequence[int] = (64, 32, 16, 8),
    agg_layers: Sequence[int] = (64, 32, 16, 8),
    agg_activation: str = "relu",
    dropout: float = 0.0,
    output: str = "linear",
    rating_min: float = 1.0,
    rating_max: float = 5.0,
    init_std: float = 0.1,
    init_output_bias: bool = True,
    freeze_backbone: bool = True,
    backbone: RatingBackbone | None = None,
    agg_final_activation: bool = False,
    agg_normalize_input: bool = False,
) -> GroupModel:
    """Build GGMF (``backbone_kind='gmf'``) or GNCF (``backbone_kind='ncf'``)."""
    if backbone is None:
        backbone = build_backbone(
            backbone_kind, n_users, n_items, factors=factors, ncf_layers=ncf_layers,
            dropout=dropout, output=output, rating_min=rating_min, rating_max=rating_max,
            init_std=init_std, init_output_bias=init_output_bias,
        )
    agg = GroupAggregationMLP(
        n_users=n_users,
        layers=agg_layers,
        activation=agg_activation,
        dropout=dropout,
        final_activation=agg_final_activation,
        normalize_input=agg_normalize_input,
    )
    return GroupModel(backbone, agg, freeze_backbone=freeze_backbone)
