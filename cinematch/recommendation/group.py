"""Constraint filtering, group aggregation and grounded explanations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable, Protocol, Sequence

import numpy as np

from .metadata import MovieCatalog


class Scorer(Protocol):
    def score(self, user_indices, item_indices) -> np.ndarray: ...


@dataclass(frozen=True)
class GroupConstraints:
    preferred_genres: tuple[str, ...] = ()
    excluded_genres: tuple[str, ...] = ()
    max_runtime: float | None = None
    min_year_z: float | None = None
    excluded_items: tuple[int, ...] = ()


@dataclass(frozen=True)
class RecommendationItem:
    movie_index: int
    movie_id: int
    title: str
    rank: int
    group_score: float
    minimum_score: float
    disagreement: float
    member_scores: tuple[float, ...]
    reasons: tuple[str, ...]

    def as_dict(self) -> dict:
        data = asdict(self)
        data["member_scores"] = list(self.member_scores)
        data["reasons"] = list(self.reasons)
        return data


@dataclass(frozen=True)
class GroupRecommendationResult:
    strategy: str
    threshold: float
    candidate_count_before_filter: int
    candidate_count_after_filter: int
    items: tuple[RecommendationItem, ...]
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "threshold": self.threshold,
            "candidate_count_before_filter": self.candidate_count_before_filter,
            "candidate_count_after_filter": self.candidate_count_after_filter,
            "items": [item.as_dict() for item in self.items],
            "warnings": list(self.warnings),
        }


def aggregate_scores(
    member_scores: np.ndarray,
    strategy: str = "average_without_misery",
    threshold: float = 2.5,
    alpha: float = 0.25,
    beta: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Return group scores and a boolean eligibility mask for each item."""
    scores = np.asarray(member_scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] < 1:
        raise ValueError("member_scores must have shape (members, items)")
    key = str(strategy).strip().lower()
    average = scores.mean(axis=0)
    minimum = scores.min(axis=0)
    disagreement = scores.std(axis=0)
    eligible = np.ones(scores.shape[1], dtype=bool)
    if key == "average":
        group = average
    elif key in {"least_misery", "minimum"}:
        group = minimum
    elif key in {"average_without_misery", "awm"}:
        eligible = minimum >= float(threshold)
        group = average
    elif key in {"fairness", "fairness_aware"}:
        group = average - float(alpha) * disagreement + float(beta) * minimum
    else:
        raise ValueError(
            "strategy must be average, least_misery, average_without_misery or fairness_aware"
        )
    return np.asarray(group, dtype=np.float64), eligible


def filter_candidates(catalog: MovieCatalog, constraints: GroupConstraints) -> np.ndarray:
    mask = np.ones(catalog.n_items, dtype=bool)
    excluded_items = {int(item) for item in constraints.excluded_items}
    for item in excluded_items:
        if 0 <= item < catalog.n_items:
            mask[item] = False
    genre_lookup = {name.lower(): index for index, name in enumerate(catalog.genre_names)}
    for name in constraints.excluded_genres:
        index = genre_lookup.get(str(name).lower())
        if index is not None:
            mask &= catalog.genres[:, index] <= 0
    if constraints.max_runtime is not None:
        # Runtime 0 means missing, not a confirmed violation.
        mask &= (catalog.runtimes <= float(constraints.max_runtime)) | (catalog.runtimes <= 0)
    if constraints.min_year_z is not None:
        mask &= catalog.years >= float(constraints.min_year_z)
    return np.flatnonzero(mask).astype(np.int64)


def _explain(
    item: int,
    catalog: MovieCatalog,
    constraints: GroupConstraints,
    minimum_score: float,
    disagreement: float,
) -> tuple[str, ...]:
    reasons: list[str] = []
    preferred = {str(value).lower() for value in constraints.preferred_genres}
    matches = [
        name for index, name in enumerate(catalog.genre_names)
        if catalog.genres[item, index] > 0 and name.lower() in preferred
    ]
    if matches:
        reasons.append("Phù hợp thể loại nhóm ưu tiên: " + ", ".join(matches[:3]))
    runtime = float(catalog.runtimes[item])
    if constraints.max_runtime is not None and runtime > 0:
        reasons.append(f"Thời lượng {runtime:.0f} phút nằm trong giới hạn của nhóm")
    if minimum_score >= 3.5:
        reasons.append(f"Không thành viên nào có điểm dự đoán dưới {minimum_score:.1f}/5")
    elif disagreement <= 0.5:
        reasons.append("Điểm dự đoán giữa các thành viên khá đồng đều")
    if not reasons:
        reasons.append("Có điểm phù hợp nhóm cao trong tập ứng viên hợp lệ")
    if len(reasons) < 2:
        reasons.append("Đã vượt qua toàn bộ ràng buộc cứng của phòng")
    return tuple(reasons[:2])


class GroupRecommender:
    def __init__(
        self,
        scorer: Scorer,
        catalog: MovieCatalog,
        seen_by_user: Sequence[set[int]] | None = None,
        model_version: str = "unversioned",
    ):
        self.scorer = scorer
        self.catalog = catalog
        self.seen_by_user = list(seen_by_user) if seen_by_user is not None else None
        self.model_version = str(model_version)

    def recommend(
        self,
        member_indices: Sequence[int],
        constraints: GroupConstraints | None = None,
        strategy: str = "average_without_misery",
        threshold: float = 2.5,
        top_k: int = 10,
        exclude_seen_by_any_member: bool = True,
    ) -> GroupRecommendationResult:
        members = [int(user) for user in member_indices]
        if not 2 <= len(members) <= 5:
            raise ValueError("a CineMatch room must contain 2-5 members")
        if len(set(members)) != len(members):
            raise ValueError("room members must be unique")
        constraints = constraints or GroupConstraints()
        candidates = filter_candidates(self.catalog, constraints)
        before = self.catalog.n_items
        if exclude_seen_by_any_member and self.seen_by_user is not None:
            seen = set().union(*(self.seen_by_user[user] for user in members))
            candidates = np.asarray([item for item in candidates if int(item) not in seen], dtype=np.int64)
        after_hard_filter = int(candidates.size)
        if candidates.size == 0:
            return GroupRecommendationResult(
                strategy, float(threshold), before, 0, (),
                ("Không còn phim sau khi áp dụng ràng buộc; hãy nới điều kiện.",),
            )
        matrix = np.vstack(
            [
                np.asarray(
                    self.scorer.score(
                        np.full(candidates.shape, user, dtype=np.int64), candidates
                    ),
                    dtype=np.float64,
                )
                for user in members
            ]
        )
        group_scores, eligible = aggregate_scores(matrix, strategy, threshold)
        candidates, matrix, group_scores = candidates[eligible], matrix[:, eligible], group_scores[eligible]
        if candidates.size == 0:
            return GroupRecommendationResult(
                strategy, float(threshold), before, after_hard_filter, (),
                ("Không phim nào đạt ngưỡng hài lòng tối thiểu; hãy giảm threshold.",),
            )
        minimum = matrix.min(axis=0)
        disagreement = matrix.std(axis=0)
        order = np.lexsort((candidates, disagreement, -minimum, -group_scores))[: max(int(top_k), 1)]
        items = []
        for rank, position in enumerate(order, start=1):
            movie_index = int(candidates[position])
            items.append(
                RecommendationItem(
                    movie_index=movie_index,
                    movie_id=int(self.catalog.movie_ids[movie_index]),
                    title=self.catalog.titles[movie_index],
                    rank=rank,
                    group_score=float(group_scores[position]),
                    minimum_score=float(minimum[position]),
                    disagreement=float(disagreement[position]),
                    member_scores=tuple(float(value) for value in matrix[:, position]),
                    reasons=_explain(
                        movie_index, self.catalog, constraints,
                        float(minimum[position]), float(disagreement[position]),
                    ),
                )
            )
        return GroupRecommendationResult(
            strategy, float(threshold), before, after_hard_filter, tuple(items), ()
        )


def group_satisfaction(member_scores: np.ndarray) -> dict[str, float]:
    scores = np.asarray(member_scores, dtype=np.float64)
    if scores.ndim != 2 or scores.size == 0:
        raise ValueError("member_scores must be a non-empty 2D matrix")
    per_item_mean = scores.mean(axis=0)
    per_item_minimum = scores.min(axis=0)
    return {
        "average_satisfaction": float(per_item_mean.mean()),
        "minimum_satisfaction": float(per_item_minimum.mean()),
        "disagreement": float(scores.std(axis=0).mean()),
    }


def evaluate_group_samples(
    predicted_members: Sequence[np.ndarray],
    actual_members: Sequence[np.ndarray],
    strategy: str,
    threshold: float = 2.5,
) -> dict[str, float]:
    """Evaluate one aggregation strategy on item-anchored group samples."""
    if len(predicted_members) != len(actual_members) or not predicted_members:
        raise ValueError("predicted and actual group samples must be non-empty and aligned")
    predicted_group, actual_mean, actual_min, actual_disagreement, kept = [], [], [], [], []
    for predicted, actual in zip(predicted_members, actual_members):
        predicted = np.asarray(predicted, dtype=np.float64)
        actual = np.asarray(actual, dtype=np.float64)
        if predicted.shape != actual.shape or predicted.ndim != 1 or predicted.size < 2:
            raise ValueError("each group sample must contain aligned 1-D member scores")
        group, eligible = aggregate_scores(predicted[:, None], strategy, threshold)
        if bool(eligible[0]):
            predicted_group.append(float(group[0])); actual_mean.append(float(actual.mean()))
            actual_min.append(float(actual.min())); actual_disagreement.append(float(actual.std())); kept.append(True)
        else:
            kept.append(False)
    target = actual_min if str(strategy).lower() in {"least_misery", "minimum"} else actual_mean
    mae = float(np.mean(np.abs(np.asarray(predicted_group) - np.asarray(target)))) if target else 0.0
    return {
        "aggregation_mae": mae,
        "average_satisfaction": float(np.mean(actual_mean)) if actual_mean else 0.0,
        "minimum_satisfaction": float(np.mean(actual_min)) if actual_min else 0.0,
        "disagreement": float(np.mean(actual_disagreement)) if actual_disagreement else 0.0,
        "retained_rate": float(np.mean(kept)),
        "groups_evaluated": float(sum(kept)),
    }
