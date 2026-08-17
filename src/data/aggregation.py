"""Target aggregation functions for group ratings.

The paper evaluates a group recommender against an *aggregated* rating of the
group members. We support the five classical social-choice style aggregations:

======  ====================================================================
name    definition on the multiset of member ratings ``r_1..r_G``
======  ====================================================================
min     least misery: ``min(r)``
max     most pleasure: ``max(r)``
mean    average (paper default): ``sum(r)/G``
median  50th percentile; for even ``G`` the average of the two central values
mode    most frequent value; ties are broken by the **smallest** value so the
        function is deterministic and order independent
======  ====================================================================
"""

from __future__ import annotations

from collections import Counter
from typing import Callable, Iterable, Sequence

import numpy as np

TARGETS: tuple[str, ...] = ("min", "max", "mean", "median", "mode")


def _as_array(ratings: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(ratings), dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("ratings must be a non-empty 1-D sequence")
    return arr


def agg_min(ratings: Iterable[float]) -> float:
    return float(_as_array(ratings).min())


def agg_max(ratings: Iterable[float]) -> float:
    return float(_as_array(ratings).max())


def agg_mean(ratings: Iterable[float]) -> float:
    return float(_as_array(ratings).mean())


def agg_median(ratings: Iterable[float]) -> float:
    return float(np.median(_as_array(ratings)))


def agg_mode(ratings: Iterable[float]) -> float:
    """Most frequent rating; ties broken by the smallest value (deterministic)."""
    arr = _as_array(ratings)
    counts = Counter(arr.tolist())
    best_count = max(counts.values())
    return float(min(v for v, c in counts.items() if c == best_count))


_REGISTRY: dict[str, Callable[[Iterable[float]], float]] = {
    "min": agg_min,
    "max": agg_max,
    "mean": agg_mean,
    "median": agg_median,
    "mode": agg_mode,
}


def get_aggregation(name: str) -> Callable[[Iterable[float]], float]:
    """Return the aggregation callable registered under *name*."""
    key = (name or "").strip().lower()
    if key not in _REGISTRY:
        raise ValueError(f"Unknown target aggregation {name!r}; expected one of {TARGETS}")
    return _REGISTRY[key]


def aggregate(ratings: Iterable[float], name: str = "mean") -> float:
    """Aggregate a single group's member ratings with the named function."""
    return get_aggregation(name)(ratings)


def aggregate_matrix(
    ratings: Sequence[Sequence[float]] | np.ndarray,
    name: str = "mean",
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorised-ish aggregation of a ``(n_groups, group_size)`` rating matrix.

    ``mask`` (same shape, boolean) marks valid entries, which allows ragged
    groups stored in a padded array.
    """
    mat = np.asarray(ratings, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError("ratings must be a 2-D array of shape (n_groups, group_size)")
    fn = get_aggregation(name)
    out = np.empty(mat.shape[0], dtype=np.float64)
    for i in range(mat.shape[0]):
        row = mat[i] if mask is None else mat[i][mask[i].astype(bool)]
        out[i] = fn(row)
    return out
