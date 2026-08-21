"""Cold-start cohort protocol tests."""

from __future__ import annotations

import numpy as np

from cinematch.recommendation.ablation import choose_cold_start_cohort, restrict_cohort_history


def test_cold_start_cohort_is_deterministic_and_restricted(tiny_data):
    cohort_a = choose_cold_start_cohort(tiny_data.train, tiny_data.n_users, 5, fraction=0.3, seed=9)
    cohort_b = choose_cold_start_cohort(tiny_data.train, tiny_data.n_users, 5, fraction=0.3, seed=9)
    assert np.array_equal(cohort_a, cohort_b)
    restricted = restrict_cohort_history(tiny_data.train, cohort_a, 5)
    counts = np.bincount(restricted.users, minlength=tiny_data.n_users)
    assert np.all(counts[cohort_a] == 5)
    outside = np.setdiff1d(np.arange(tiny_data.n_users), cohort_a)
    original_counts = np.bincount(tiny_data.train.users, minlength=tiny_data.n_users)
    assert np.array_equal(counts[outside], original_counts[outside])
