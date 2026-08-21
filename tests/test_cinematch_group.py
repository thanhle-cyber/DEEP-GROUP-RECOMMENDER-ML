"""Group constraints, aggregation and recommendation tests."""

from __future__ import annotations

import numpy as np
import pytest

from cinematch.recommendation.group import (
    GroupConstraints,
    GroupRecommender,
    aggregate_scores,
    filter_candidates,
    evaluate_group_samples,
    group_satisfaction,
)
from cinematch.recommendation.metadata import catalog_from_records


class TableScorer:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=np.float32)

    def score(self, users, items):
        return self.scores[np.asarray(users), np.asarray(items)]


@pytest.fixture
def catalog():
    return catalog_from_records(
        [101, 205, 999, 1001],
        ["Action", "Comedy", "Horror", "Long Movie"],
        np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=np.float32),
        years=[0.1, 0.2, 0.3, 0.4], runtimes=[90, 100, 95, 180],
        genre_names=["Action", "Comedy", "Horror"],
    )


def test_aggregation_strategies_and_awm_threshold():
    scores = np.asarray([[5, 5, 2], [3, 4, 5]], dtype=np.float32)
    average, eligible = aggregate_scores(scores, "average")
    assert np.allclose(average, [4, 4.5, 3.5]) and eligible.all()
    minimum, _ = aggregate_scores(scores, "least_misery")
    assert np.allclose(minimum, [3, 4, 2])
    _, eligible = aggregate_scores(scores, "average_without_misery", threshold=3)
    assert eligible.tolist() == [True, True, False]


def test_hard_constraints_filter_genre_runtime_and_items(catalog):
    constraints = GroupConstraints(excluded_genres=("Horror",), max_runtime=120, excluded_items=(0,))
    assert filter_candidates(catalog, constraints).tolist() == [1]


def test_group_recommender_returns_grounded_top_k(catalog):
    scorer = TableScorer([[4.8, 4.1, 1.0, 4.5], [4.2, 4.6, 1.2, 2.0]])
    recommender = GroupRecommender(scorer, catalog, model_version="test")
    result = recommender.recommend(
        [0, 1], GroupConstraints(preferred_genres=("Comedy",), excluded_genres=("Horror",), max_runtime=120),
        strategy="average_without_misery", threshold=2.5, top_k=10,
    )
    assert [item.movie_id for item in result.items] == [101, 205]
    assert result.items[1].member_scores == pytest.approx((4.1, 4.6))
    assert result.items[1].reasons[0].startswith("Phù hợp thể loại")
    assert all(item.movie_id != 999 for item in result.items)


def test_group_recommender_validates_room_size(catalog):
    recommender = GroupRecommender(TableScorer(np.ones((2, 4))), catalog)
    with pytest.raises(ValueError, match="2-5"):
        recommender.recommend([0])


def test_group_satisfaction_closed_form():
    metrics = group_satisfaction(np.asarray([[5, 3], [3, 3]], dtype=np.float32))
    assert metrics == pytest.approx(
        {"average_satisfaction": 3.5, "minimum_satisfaction": 3.0, "disagreement": 0.5}
    )


def test_group_sample_evaluation_reports_awm_retention():
    predicted = [np.asarray([4.0, 4.5]), np.asarray([4.5, 2.0])]
    actual = [np.asarray([5.0, 4.0]), np.asarray([4.0, 2.0])]
    report = evaluate_group_samples(predicted, actual, "average_without_misery", threshold=2.5)
    assert report["retained_rate"] == 0.5
    assert report["groups_evaluated"] == 1
    assert report["minimum_satisfaction"] == 4.0
