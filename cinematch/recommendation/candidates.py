"""Shared candidate generation for fair top-k model comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from src.data.dataset import RatingSplit


def seen_items_by_user(split: RatingSplit, n_users: int) -> list[set[int]]:
    """Index items observed for every user in a rating split."""
    seen = [set() for _ in range(int(n_users))]
    for user, item in zip(split.users, split.items):
        if 0 <= int(user) < n_users:
            seen[int(user)].add(int(item))
    return seen


def relevant_items_by_user(
    split: RatingSplit,
    n_users: int,
    threshold: float = 4.0,
) -> list[set[int]]:
    """Index held-out items whose explicit rating meets ``threshold``."""
    relevant = [set() for _ in range(int(n_users))]
    for user, item, rating in zip(split.users, split.items, split.ratings):
        if float(rating) >= float(threshold) and 0 <= int(user) < n_users:
            relevant[int(user)].add(int(item))
    return relevant


@dataclass(frozen=True)
class CandidateProtocol:
    """Deterministic candidate policy shared by every evaluated model."""

    n_items: int
    negatives_per_user: int | None = None
    seed: int = 42

    def candidates(
        self,
        user_index: int,
        seen_train: Iterable[int],
        relevant: Iterable[int],
    ) -> np.ndarray:
        seen = {int(item) for item in seen_train}
        positives = {int(item) for item in relevant}
        available = np.asarray(
            [item for item in range(self.n_items) if item not in seen and item not in positives],
            dtype=np.int64,
        )
        if self.negatives_per_user is not None and available.size > self.negatives_per_user:
            rng = np.random.default_rng(self.seed + 1_000_003 * int(user_index))
            available = np.sort(
                rng.choice(available, size=int(self.negatives_per_user), replace=False)
            )
        return np.asarray(sorted(positives) + available.tolist(), dtype=np.int64)
