"""Group-recommendation baselines built on top of a trained individual backbone.

IPA (Individual Prediction Aggregation)
    Predict the rating of **every member** with the individual backbone and
    average the predictions:  ``r_G = (1/|G|) * sum_u f(u, i)``.
    Variants: ``IPA-GMF``, ``IPA-NCF``.

MO-AVG (Multi-hot / model-output average aggregation in latent space)
    Average the member **user embeddings** (equivalently: feed the multi-hot
    vector normalised by the group size through the embedding matrix) and push
    the resulting latent vector through the same backbone head used by the
    proposed models: ``r_G = f_head( (1/|G|) * sum_u p_u , q_i )``.
    Variants: ``MO-AVG-GMF``, ``MO-AVG-NCF``.

Neither baseline has trainable parameters of its own, so no group training is
required - they are pure inference wrappers, which keeps the comparison with
GGMF/GNCF fair (same backbone weights).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .backbones import RatingBackbone


class GroupBaseline(nn.Module):
    """Common interface: ``forward(multi_hot, item_idx) -> (B,)`` predictions."""

    variant: str = "baseline"

    def __init__(self, backbone: RatingBackbone):
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

    @property
    def name(self) -> str:
        return f"{self.variant}_{self.backbone.kind}"

    def config(self) -> dict:
        return {"model": self.name, "variant": self.variant, "backbone": self.backbone.config()}

    def forward(self, multi_hot: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class IPABaseline(GroupBaseline):
    """Average of the individual predictions of the group members."""

    variant = "ipa"

    def forward(self, multi_hot: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        mask = (multi_hot > 0)
        sizes = mask.sum(dim=1).clamp(min=1).to(multi_hot.dtype)      # (B,)
        # Only the (group, member) pairs that actually exist are evaluated.
        pairs = mask.nonzero(as_tuple=False)                           # (M, 2)
        if pairs.numel() == 0:
            return torch.zeros(multi_hot.shape[0], device=multi_hot.device)
        group_idx, user_idx = pairs[:, 0], pairs[:, 1]
        member_scores = self.backbone(user_idx, item_idx[group_idx])   # (M,)
        summed = torch.zeros(
            multi_hot.shape[0], dtype=member_scores.dtype, device=member_scores.device
        ).index_add_(0, group_idx, member_scores)
        return summed / sizes.to(member_scores.dtype)


class MultiHotAverageBaseline(GroupBaseline):
    """Mean of member embeddings pushed through the backbone head (MO-AVG)."""

    variant = "mo_avg"

    def forward(self, multi_hot: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        mask = (multi_hot > 0).float()
        sizes = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        latent = (mask @ self.backbone.user_embedding.weight) / sizes  # (B, k)
        return self.backbone.forward_from_user_latent(latent, item_idx)


BASELINES = {"ipa": IPABaseline, "mo_avg": MultiHotAverageBaseline}


def build_baseline(variant: str, backbone: RatingBackbone) -> GroupBaseline:
    key = (variant or "").lower().replace("-", "_")
    if key not in BASELINES:
        raise ValueError(f"Unknown baseline {variant!r}; expected one of {sorted(BASELINES)}")
    return BASELINES[key](backbone)
