"""Tests for CineMatch baselines, candidates and ranking metrics."""

from __future__ import annotations

import numpy as np
import torch

from cinematch.recommendation.baselines import (
    MatrixFactorization,
    MostPopular,
    train_matrix_factorization,
)
from cinematch.recommendation.candidates import CandidateProtocol
from cinematch.recommendation.ranking import (
    evaluate_ranking,
    hit_rate_at_k,
    ndcg_at_k,
    recall_at_k,
)


def test_closed_form_ranking_metrics():
    ranked = [9, 3, 5, 1]
    relevant = {3, 5}
    assert recall_at_k(ranked, relevant, 2) == 0.5
    assert hit_rate_at_k(ranked, relevant, 1) == 0.0
    expected = (1 / np.log2(3)) / (1 + 1 / np.log2(3))
    assert np.isclose(ndcg_at_k(ranked, relevant, 2), expected)


def test_candidate_protocol_excludes_seen_and_is_reproducible():
    protocol = CandidateProtocol(n_items=20, negatives_per_user=5, seed=7)
    a = protocol.candidates(3, {0, 1, 2}, {4, 5})
    b = protocol.candidates(3, {0, 1, 2}, {4, 5})
    assert np.array_equal(a, b)
    assert {4, 5}.issubset(set(a))
    assert not {0, 1, 2} & set(a)
    assert len(a) == 7


def test_most_popular_fits_training_only(tiny_data):
    model = MostPopular(tiny_data.n_items).fit(tiny_data.train)
    scores = model.score(np.array([0, 1]), np.array([2, 2]))
    assert scores.shape == (2,)
    assert scores[0] == scores[1]
    assert np.isfinite(scores).all()


def test_matrix_factorization_output_and_training(tiny_data):
    model = MatrixFactorization(tiny_data.n_users, tiny_data.n_items, factors=4)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    result = train_matrix_factorization(
        model, tiny_data.train, tiny_data.val, epochs=2, batch_size=128, lr=0.01, patience=2
    )
    scores = model.score([0, 1], [0, 1])
    assert scores.shape == (2,)
    assert np.all((scores >= 1.0) & (scores <= 5.0))
    assert result.best_epoch >= 1
    assert any(not torch.equal(before[key], value) for key, value in model.state_dict().items())


def test_evaluate_ranking_uses_shared_protocol(tiny_data):
    model = MostPopular(tiny_data.n_items).fit(tiny_data.train)
    report = evaluate_ranking(
        model.score,
        tiny_data.train,
        tiny_data.test,
        tiny_data.n_users,
        tiny_data.n_items,
        k=5,
        negatives_per_user=10,
    )
    assert report.users_evaluated > 0
    assert 0 <= report.recall_at_k <= 1
    assert 0 <= report.ndcg_at_k <= 1
    assert 0 <= report.hit_rate_at_k <= 1
    assert 0 <= report.coverage <= 1
