"""Unit tests for the metric definitions."""

from __future__ import annotations

import numpy as np
import pytest

from src.eval.metrics import (
    group_metrics,
    individual_metrics,
    mae,
    metrics_by_group_size,
    mse,
    rmse,
)


def test_individual_metrics_known_values():
    pred = [1.0, 2.0, 3.0]
    true = [1.0, 4.0, 3.0]
    assert mae(pred, true) == pytest.approx(2.0 / 3.0)
    assert mse(pred, true) == pytest.approx(4.0 / 3.0)
    assert rmse(pred, true) == pytest.approx(np.sqrt(4.0 / 3.0))
    m = individual_metrics(pred, true)
    assert m["rmse"] == pytest.approx(np.sqrt(m["mse"]))


def test_perfect_prediction_is_zero_everywhere():
    ratings = np.array([[3.0, 3.0], [4.0, 4.0]])
    mask = np.ones_like(ratings)
    target = ratings.mean(axis=1)
    m = group_metrics(target, target, ratings, mask)
    for key, value in m.items():
        assert value == pytest.approx(0.0), key


def test_paper_group_mse_is_mean_over_groups_of_per_group_means():
    # 2 groups of 2 members. Predictions 3.0 and 4.0.
    pred = np.array([3.0, 4.0])
    ratings = np.array([[2.0, 4.0], [5.0, 3.0]])
    mask = np.ones_like(ratings)
    target = ratings.mean(axis=1)          # [3.0, 4.0] -> target error is zero
    m = group_metrics(pred, target, ratings, mask)
    # per-group means: [((3-2)^2 + (3-4)^2)/2, ((4-5)^2 + (4-3)^2)/2] = [1, 1]
    assert m["group_mse_paper"] == pytest.approx(1.0)
    assert m["group_rmse_paper"] == pytest.approx(1.0)
    assert m["member_mae"] == pytest.approx(1.0)
    assert m["mse"] == pytest.approx(0.0)  # target-referenced error
    assert m["mae"] == pytest.approx(0.0)


def test_paper_metric_weighs_every_group_equally_with_mixed_sizes():
    """Each group counts once, not once per member (paper Sec. 4, p.10-11)."""
    # group A: |G| = 2, per-member squared errors 1 and 1  -> per-group mean 1
    # group B: |G| = 4, per-member squared errors 4,4,4,4   -> per-group mean 4
    pred = np.array([3.0, 5.0])
    ratings = np.array(
        [[2.0, 4.0, 0.0, 0.0],
         [3.0, 3.0, 3.0, 3.0]]
    )
    mask = np.array(
        [[1.0, 1.0, 0.0, 0.0],
         [1.0, 1.0, 1.0, 1.0]]
    )
    m = group_metrics(pred, np.array([3.0, 3.0]), ratings, mask)
    # mean over groups of per-group means = (1 + 4) / 2 = 2.5
    assert m["group_mse_paper"] == pytest.approx(2.5)
    # a pair-weighted mean would instead give (2*1 + 4*4) / 6 = 3.0
    assert m["group_mse_paper"] != pytest.approx(3.0)
    # member_mae: per-group means |e| = 1 and 2 -> (1 + 2) / 2 = 1.5
    assert m["member_mae"] == pytest.approx(1.5)


def test_paper_metric_matches_pair_mean_for_a_single_fixed_size():
    rng = np.random.default_rng(7)
    ratings = rng.integers(1, 6, size=(25, 4)).astype(float)
    mask = np.ones_like(ratings)
    pred = rng.uniform(1.0, 5.0, size=25)
    m = group_metrics(pred, ratings.mean(axis=1), ratings, mask)
    pair_mean = float((((pred[:, None] - ratings) ** 2)).mean())
    assert m["group_mse_paper"] == pytest.approx(pair_mean)


def test_padding_is_ignored():
    pred = np.array([3.0])
    ratings = np.array([[2.0, 4.0, 99.0]])
    mask = np.array([[1.0, 1.0, 0.0]])
    m = group_metrics(pred, np.array([3.0]), ratings, mask)
    assert m["group_mse_paper"] == pytest.approx(1.0)
    assert m["worst_member_mae"] == pytest.approx(1.0)


def test_worst_member_and_spread():
    pred = np.array([3.0])
    ratings = np.array([[3.0, 4.0, 5.0]])
    mask = np.ones_like(ratings)
    m = group_metrics(pred, np.array([4.0]), ratings, mask)
    assert m["worst_member_mae"] == pytest.approx(2.0)   # |3-5|
    assert m["member_error_spread"] == pytest.approx(2.0)  # 2 - 0
    assert m["member_mae"] == pytest.approx(1.0)         # (0+1+2)/3
    assert m["member_error_std"] == pytest.approx(np.std([0.0, 1.0, 2.0]))
    assert m["mae"] == pytest.approx(1.0)                # |3-4| vs target


def test_target_metrics_use_the_aggregated_target_only():
    pred = np.array([5.0])
    ratings = np.array([[1.0, 1.0]])
    m = group_metrics(pred, np.array([1.0]), ratings, np.ones((1, 2)))
    assert m["mse"] == pytest.approx(16.0)
    assert m["rmse"] == pytest.approx(4.0)
    assert m["group_mse_paper"] == pytest.approx(16.0)


def test_shape_validation():
    with pytest.raises(ValueError):
        group_metrics(np.array([1.0]), np.array([1.0]), np.zeros((1, 2)), np.zeros((1, 3)))
    with pytest.raises(ValueError):
        group_metrics(np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.zeros((1, 2)), np.zeros((1, 2)))
    with pytest.raises(ValueError):
        group_metrics(np.array([1.0]), np.array([1.0]), np.zeros((1, 2)), np.zeros((1, 2)))


def test_metrics_by_group_size_splits_correctly():
    pred = np.array([3.0, 4.0])
    ratings = np.array([[2.0, 4.0, 0.0], [5.0, 3.0, 4.0]])
    mask = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    per_size = metrics_by_group_size(pred, np.array([3.0, 4.0]), ratings, mask)
    assert set(per_size) == {2, 3}
    assert per_size[2]["n_groups"] == 1 and per_size[3]["n_groups"] == 1
    assert per_size[2]["group_mse_paper"] == pytest.approx(1.0)
