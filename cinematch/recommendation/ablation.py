"""Leakage-safe cohort helpers for cold-start ablation."""

from __future__ import annotations

import numpy as np

from src.data.dataset import RatingSplit


def choose_cold_start_cohort(
    train: RatingSplit,
    n_users: int,
    observed_ratings: int = 5,
    fraction: float = 0.2,
    seed: int = 42,
) -> np.ndarray:
    counts = np.bincount(train.users, minlength=n_users)
    eligible = np.flatnonzero(counts > int(observed_ratings))
    if eligible.size == 0:
        raise ValueError("no users have enough interactions for the cold-start cohort")
    size = max(1, int(round(eligible.size * float(fraction))))
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(eligible, size=min(size, eligible.size), replace=False))


def restrict_cohort_history(
    train: RatingSplit,
    cohort: np.ndarray,
    observed_ratings: int = 5,
) -> RatingSplit:
    """Keep only the first N already-time-ordered ratings for cohort users."""
    cohort_set = {int(value) for value in cohort}
    seen: dict[int, int] = {user: 0 for user in cohort_set}
    keep = np.ones(len(train), dtype=bool)
    for index, user in enumerate(train.users):
        user = int(user)
        if user in cohort_set:
            keep[index] = seen[user] < int(observed_ratings)
            seen[user] += 1
    return RatingSplit(train.users[keep], train.items[keep], train.ratings[keep])
