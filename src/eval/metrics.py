"""Metric definitions.

Individual level
---------------
``mae``, ``mse``, ``rmse`` between predicted and true individual ratings.

Group level - two different references, kept strictly separate
-------------------------------------------------------------
**A. Paper-style group error (reference = every member rating).**
Following the paper (Sec. 4, p.10-11), ``group_mse_paper`` is the mean **over
groups** of the *per-group mean* squared deviation between the single group
prediction and each member's own rating -- i.e. every group counts equally,
regardless of ``|G|``:

.. math::
    \\mathrm{MSE}_{paper} = \\frac{1}{N_G} \\sum_g \\frac{1}{|G_g|}
        \\sum_{u \\in G_g} \\bigl(\\hat r_{G_g,i_g} - r_{u,i_g}\\bigr)^2

``group_rmse_paper`` is its square root and ``member_mae`` is the same
group-averaged mean with ``|.|`` instead of ``(.)^2``. Note this differs from a
weighted mean over all ``(group, member)`` pairs whenever group sizes are mixed;
for a single fixed ``|G|`` the two coincide. This is the metric the paper reports: it does
not depend on the choice of target aggregation function, so it is comparable
across ``min``/``max``/``mean``/``median``/``mode`` runs.

**B. Target-referenced error (reference = the aggregated group target).**
``mse``, ``rmse``, ``mae`` between the group prediction and the aggregated
target used for training. These allow the "comparison between measures"
requested for the study, but they *do* depend on the aggregation function.

**C. Fairness / worst-member.**
``worst_member_mae``  - mean over groups of ``max_u |pred - r_u|`` (the most
dissatisfied member; lower is fairer).
``member_error_spread`` - mean over groups of ``max_u |e_u| - min_u |e_u|``,
i.e. how unevenly the error is distributed inside a group.
``member_error_std`` - mean over groups of the standard deviation of ``|e_u|``.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

INDIVIDUAL_METRICS = ("mae", "mse", "rmse")
GROUP_METRICS = (
    "group_mse_paper",
    "group_rmse_paper",
    "mse",
    "rmse",
    "mae",
    "member_mae",
    "worst_member_mae",
    "member_error_spread",
    "member_error_std",
)
LOWER_IS_BETTER = set(GROUP_METRICS) | set(INDIVIDUAL_METRICS)


def _flat(a) -> np.ndarray:
    return np.asarray(a, dtype=np.float64).reshape(-1)


def mae(pred, true) -> float:
    p, t = _flat(pred), _flat(true)
    return float(np.abs(p - t).mean())


def mse(pred, true) -> float:
    p, t = _flat(pred), _flat(true)
    return float(((p - t) ** 2).mean())


def rmse(pred, true) -> float:
    return float(np.sqrt(mse(pred, true)))


def individual_metrics(pred, true) -> Dict[str, float]:
    return {"mae": mae(pred, true), "mse": mse(pred, true), "rmse": rmse(pred, true)}


def group_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    member_ratings: np.ndarray,
    member_mask: np.ndarray,
) -> Dict[str, float]:
    """Compute every group metric.

    Parameters
    ----------
    pred : ``(n_groups,)`` group predictions
    target : ``(n_groups,)`` aggregated ground truth
    member_ratings : ``(n_groups, max_size)`` padded individual ratings
    member_mask : ``(n_groups, max_size)`` 1 for real members, 0 for padding
    """
    pred = _flat(pred)
    target = _flat(target)
    ratings = np.asarray(member_ratings, dtype=np.float64)
    mask = np.asarray(member_mask, dtype=np.float64)
    if ratings.shape != mask.shape:
        raise ValueError("member_ratings and member_mask must share a shape")
    if pred.shape[0] != ratings.shape[0]:
        raise ValueError("pred and member_ratings disagree on the number of groups")

    err = (pred[:, None] - ratings) * mask          # padded entries -> 0
    abs_err = np.abs(err)
    if mask.sum() <= 0:
        raise ValueError("member_mask selects no members at all")
    sizes = mask.sum(axis=1)
    if np.any(sizes <= 0):
        raise ValueError("every group must contain at least one member")

    # Paper formula: mean over groups of the per-group mean member error, so
    # each group weighs the same even when |G| varies.
    group_mse_paper = float(((err ** 2).sum(axis=1) / sizes).mean())
    member_mae = float((abs_err.sum(axis=1) / sizes).mean())

    big = np.where(mask > 0, abs_err, np.inf)
    small = np.where(mask > 0, abs_err, -np.inf)
    worst = small.max(axis=1)
    best = big.min(axis=1)
    per_group_mean = abs_err.sum(axis=1) / np.maximum(sizes, 1.0)
    var = ((abs_err - per_group_mean[:, None]) ** 2 * mask).sum(axis=1) / np.maximum(sizes, 1.0)

    return {
        "group_mse_paper": group_mse_paper,
        "group_rmse_paper": float(np.sqrt(group_mse_paper)),
        "mse": mse(pred, target),
        "rmse": rmse(pred, target),
        "mae": mae(pred, target),
        "member_mae": member_mae,
        "worst_member_mae": float(worst.mean()),
        "member_error_spread": float((worst - best).mean()),
        "member_error_std": float(np.sqrt(var).mean()),
    }


def metrics_by_group_size(
    pred: np.ndarray,
    target: np.ndarray,
    member_ratings: np.ndarray,
    member_mask: np.ndarray,
) -> Dict[int, Dict[str, float]]:
    """Break the group metrics down per group size ``|G|``."""
    mask = np.asarray(member_mask, dtype=np.float64)
    sizes = mask.sum(axis=1).astype(int)
    out: Dict[int, Dict[str, float]] = {}
    for size in sorted(set(sizes.tolist())):
        sel = sizes == size
        out[int(size)] = group_metrics(
            np.asarray(pred)[sel],
            np.asarray(target)[sel],
            np.asarray(member_ratings)[sel],
            mask[sel],
        )
        out[int(size)]["n_groups"] = int(sel.sum())
    return out
