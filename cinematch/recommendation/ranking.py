"""Top-k ranking metrics and a model-agnostic evaluation protocol."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import torch

from src.data.dataset import RatingSplit

from .candidates import CandidateProtocol, relevant_items_by_user, seen_items_by_user


def recall_at_k(ranked: list[int], relevant: set[int], k: int = 10) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def hit_rate_at_k(ranked: list[int], relevant: set[int], k: int = 10) -> float:
    return float(bool(set(ranked[:k]) & relevant))


def ndcg_at_k(ranked: list[int], relevant: set[int], k: int = 10) -> float:
    if not relevant:
        return 0.0
    dcg = sum(
        1.0 / np.log2(rank + 2.0)
        for rank, item in enumerate(ranked[:k])
        if item in relevant
    )
    ideal_hits = min(len(relevant), int(k))
    idcg = sum(1.0 / np.log2(rank + 2.0) for rank in range(ideal_hits))
    return float(dcg / idcg) if idcg else 0.0


@dataclass(frozen=True)
class RankingReport:
    recall_at_k: float
    ndcg_at_k: float
    hit_rate_at_k: float
    coverage: float
    users_evaluated: int
    k: int
    relevance_threshold: float
    negatives_per_user: int | None

    def as_dict(self) -> dict:
        return asdict(self)


class TorchModelScorer:
    """Adapter exposing any ``model(users, items)`` as a NumPy score function."""

    def __init__(self, model: torch.nn.Module, device: str | torch.device = "cpu"):
        self.model = model.to(device).eval()
        self.device = torch.device(device)

    @torch.no_grad()
    def score(self, user_indices, item_indices) -> np.ndarray:
        users = torch.as_tensor(user_indices, dtype=torch.long, device=self.device)
        items = torch.as_tensor(item_indices, dtype=torch.long, device=self.device)
        return self.model(users, items).detach().cpu().numpy()


def evaluate_ranking(
    score_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    train: RatingSplit,
    test: RatingSplit,
    n_users: int,
    n_items: int,
    k: int = 10,
    relevance_threshold: float = 4.0,
    negatives_per_user: int | None = None,
    seed: int = 42,
    user_indices: list[int] | np.ndarray | None = None,
) -> RankingReport:
    """Evaluate a scorer on one deterministic candidate protocol.

    ``score_fn`` receives parallel arrays of user/item indices. Training items
    are excluded. Users without a relevant held-out item are omitted and the
    report records the exact denominator.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    seen = seen_items_by_user(train, n_users)
    relevant = relevant_items_by_user(test, n_users, relevance_threshold)
    protocol = CandidateProtocol(n_items, negatives_per_user, seed)
    recalls, ndcgs, hits = [], [], []
    recommended_items: set[int] = set()
    users_to_evaluate = range(n_users) if user_indices is None else [int(value) for value in user_indices]
    for user in users_to_evaluate:
        if not 0 <= user < n_users:
            raise ValueError(f"user index {user} outside [0, {n_users})")
        positives = relevant[user] - seen[user]
        if not positives:
            continue
        candidates = protocol.candidates(user, seen[user], positives)
        users = np.full(candidates.shape, user, dtype=np.int64)
        scores = np.asarray(score_fn(users, candidates), dtype=np.float64)
        if scores.shape != candidates.shape:
            raise ValueError("score_fn must return one score per candidate")
        scores = np.nan_to_num(scores, nan=-np.inf)
        order = np.lexsort((candidates, -scores))
        ranked = candidates[order].tolist()
        top = ranked[:k]
        recommended_items.update(top)
        recalls.append(recall_at_k(ranked, positives, k))
        ndcgs.append(ndcg_at_k(ranked, positives, k))
        hits.append(hit_rate_at_k(ranked, positives, k))
    count = len(recalls)
    return RankingReport(
        recall_at_k=float(np.mean(recalls)) if count else 0.0,
        ndcg_at_k=float(np.mean(ndcgs)) if count else 0.0,
        hit_rate_at_k=float(np.mean(hits)) if count else 0.0,
        coverage=len(recommended_items) / max(int(n_items), 1),
        users_evaluated=count,
        k=int(k),
        relevance_threshold=float(relevance_threshold),
        negatives_per_user=negatives_per_user,
    )
