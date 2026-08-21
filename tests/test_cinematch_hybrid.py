"""Metadata, text and Hybrid NCF tests."""

from __future__ import annotations

import numpy as np
import torch

from cinematch.recommendation.hybrid import HybridNCF, HybridRatingDataset, train_hybrid_ncf
from cinematch.recommendation.artifacts import load_hybrid_artifact, save_hybrid_artifact
from cinematch.recommendation.metadata import build_user_history_features, catalog_from_records
from cinematch.recommendation.text import HashingTextEncoder


def test_hashing_encoder_is_deterministic_and_normalized():
    encoder = HashingTextEncoder(16)
    a = encoder.encode(["phim hài hành động", ""])
    b = encoder.encode(["phim hài hành động", ""])
    assert np.array_equal(a, b)
    assert np.isclose(np.linalg.norm(a[0]), 1.0)
    assert np.all(a[1] == 0)


def test_catalog_and_history_use_aligned_features(tiny_data):
    genres = np.eye(tiny_data.n_items, 4, dtype=np.float32)
    catalog = catalog_from_records(
        tiny_data.item_ids, [f"Movie {i}" for i in tiny_data.item_ids], genres
    )
    history = build_user_history_features(tiny_data.train, catalog.metadata_matrix, tiny_data.n_users)
    assert catalog.metadata_matrix.shape == (tiny_data.n_items, 6)
    assert history.shape == (tiny_data.n_users, 6)
    assert np.isfinite(history).all()


def test_hybrid_forward_supports_cold_start_masks(tiny_data):
    model = HybridNCF(tiny_data.n_users, tiny_data.n_items, 6, 6, 8, factors=4, feature_dim=4, layers=[8])
    batch = 3
    output = model(
        torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2]),
        torch.zeros(batch, 6), torch.zeros(batch, 8),
        torch.zeros(batch, 6), torch.zeros(batch, 8),
        known_user=torch.tensor([1, 0, 1]), known_item=torch.tensor([1, 1, 0]),
    )
    assert output.shape == (batch,)
    assert torch.all((output >= 1.0) & (output <= 5.0))


def test_hybrid_training_smoke(tiny_data):
    metadata = np.random.default_rng(1).normal(size=(tiny_data.n_items, 6)).astype(np.float32)
    history = build_user_history_features(tiny_data.train, metadata, tiny_data.n_users)
    user_text = np.zeros((tiny_data.n_users, 8), dtype=np.float32)
    movie_text = np.zeros((tiny_data.n_items, 8), dtype=np.float32)
    train_ds = HybridRatingDataset(tiny_data.train, history, user_text, metadata, movie_text)
    val_ds = HybridRatingDataset(tiny_data.val, history, user_text, metadata, movie_text)
    model = HybridNCF(tiny_data.n_users, tiny_data.n_items, 6, 6, 8, factors=4, feature_dim=4, layers=[16, 8])
    result = train_hybrid_ncf(model, train_ds, val_ds, epochs=1, batch_size=128, lr=0.01)
    assert result.best_epoch == 1
    assert np.isfinite(result.val_loss).all()


def test_hybrid_artifact_round_trip(tiny_data, tmp_path):
    genres = np.eye(tiny_data.n_items, 4, dtype=np.float32)
    catalog = catalog_from_records(
        tiny_data.item_ids, [f"Movie {value}" for value in tiny_data.item_ids], genres
    )
    metadata = catalog.metadata_matrix
    history = build_user_history_features(tiny_data.train, metadata, tiny_data.n_users)
    user_text = np.zeros((tiny_data.n_users, 8), dtype=np.float32)
    movie_text = np.zeros((tiny_data.n_items, 8), dtype=np.float32)
    model = HybridNCF(
        tiny_data.n_users, tiny_data.n_items, metadata.shape[1], metadata.shape[1], 8,
        factors=4, feature_dim=4, layers=[8],
    )
    path = save_hybrid_artifact(
        tmp_path / "hybrid.pt", model, catalog, tiny_data.user_ids, history,
        user_text, movie_text, "test-encoder", "synthetic-v1",
    )
    loaded = load_hybrid_artifact(path)
    assert loaded["format"] == "cinematch-hybrid-v1"
    assert loaded["catalog_object"].movie_ids.tolist() == tiny_data.item_ids.tolist()
    scores = loaded["scorer"].score([0, 1], [0, 1])
    assert scores.shape == (2,)
