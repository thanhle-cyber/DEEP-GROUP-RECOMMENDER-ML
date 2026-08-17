"""Unit tests for the target aggregation functions."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.aggregation import TARGETS, aggregate, aggregate_matrix, get_aggregation


def test_all_targets_registered():
    assert set(TARGETS) == {"min", "max", "mean", "median", "mode"}
    for name in TARGETS:
        assert callable(get_aggregation(name))


def test_known_values():
    r = [1.0, 2.0, 4.0, 4.0, 5.0]
    assert aggregate(r, "min") == 1.0
    assert aggregate(r, "max") == 5.0
    assert aggregate(r, "mean") == pytest.approx(3.2)
    assert aggregate(r, "median") == 4.0
    assert aggregate(r, "mode") == 4.0


def test_median_even_length_averages_middle():
    assert aggregate([1.0, 2.0, 3.0, 4.0], "median") == pytest.approx(2.5)


def test_mode_tie_breaks_to_smallest_and_is_order_invariant():
    assert aggregate([5.0, 5.0, 2.0, 2.0], "mode") == 2.0
    assert aggregate([2.0, 5.0, 2.0, 5.0], "mode") == 2.0


def test_single_member_group_returns_that_rating():
    for name in TARGETS:
        assert aggregate([3.0], name) == 3.0


def test_permutation_invariance():
    rng = np.random.default_rng(0)
    r = rng.integers(1, 6, size=9).astype(float)
    for name in TARGETS:
        base = aggregate(r, name)
        for _ in range(5):
            assert aggregate(rng.permutation(r), name) == pytest.approx(base)


def test_bounds_are_respected():
    rng = np.random.default_rng(1)
    r = rng.integers(1, 6, size=7).astype(float)
    for name in TARGETS:
        value = aggregate(r, name)
        assert r.min() <= value <= r.max()


def test_unknown_target_raises():
    with pytest.raises(ValueError):
        aggregate([1.0, 2.0], "average")


def test_empty_input_raises():
    with pytest.raises(ValueError):
        aggregate([], "mean")


def test_aggregate_matrix_matches_rowwise():
    mat = np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 1.0]])
    for name in TARGETS:
        expected = np.array([aggregate(row, name) for row in mat])
        assert np.allclose(aggregate_matrix(mat, name), expected)


def test_aggregate_matrix_honours_mask():
    mat = np.array([[1.0, 5.0, 0.0]])
    mask = np.array([[1.0, 1.0, 0.0]])
    assert aggregate_matrix(mat, "mean", mask=mask)[0] == pytest.approx(3.0)
    assert aggregate_matrix(mat, "min", mask=mask)[0] == 1.0
