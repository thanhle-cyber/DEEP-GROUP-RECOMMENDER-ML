"""Dataset, ID-mapping, split and dataloader tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.dataloader import group_loaders, individual_loaders
from src.data.dataset import (
    IndividualRatingDataset,
    build_rating_data,
    build_id_mapping,
    load_ml100k_frame,
    make_synthetic_frame,
    multi_hot_from_members,
    save_processed,
    split_frame,
)
from src.utils.config import load_config
from src.utils.paths import project_root, resolve


def test_project_root_has_expected_layout():
    root = project_root()
    for rel in ("configs/default.yaml", "train.py", "evaluate.py", "predict_gui.py", "src"):
        assert (root / rel).exists(), rel


def test_default_config_matches_paper_hyperparameters():
    cfg = load_config("configs/default.yaml")
    assert cfg.get_path("data.n_users") == 943
    assert cfg.get_path("data.n_items") == 1682
    assert cfg.get_path("train_individual.lr") == 0.001
    assert cfg.get_path("train_individual.batch_size") == 64
    assert cfg.get_path("train_individual.loss") == "mae"
    assert cfg.get_path("train_group.lr") == 0.001
    assert cfg.get_path("train_group.batch_size") == 64
    assert cfg.get_path("group.agg_layers") == [64, 32, 16, 8]
    assert cfg.get_path("group.target") == "mean"
    assert cfg.get_path("model.factors") == cfg.get_path("group.agg_layers")[-1]


def test_config_override_parsing():
    cfg = load_config("configs/default.yaml", ["train_group.epochs=3", "group.sizes=[2,4]"])
    assert cfg.get_path("train_group.epochs") == 3
    assert cfg.get_path("group.sizes") == [2, 4]


def test_synthetic_frame_is_movielens_shaped():
    df = make_synthetic_frame(n_users=20, n_items=15, n_ratings=200, seed=0)
    assert list(df.columns) == ["user_id", "item_id", "rating", "timestamp"]
    assert df["user_id"].min() == 1 and df["user_id"].max() == 20
    assert df["item_id"].min() == 1 and df["item_id"].max() == 15
    assert df["rating"].between(1, 5).all()


def test_id_mapping_is_one_based_to_zero_based(tiny_data):
    assert tiny_data.user_index(1) == 0
    assert tiny_data.item_index(1) == 0
    assert tiny_data.user_index(tiny_data.n_users) == tiny_data.n_users - 1
    assert tiny_data.train.users.min() >= 0
    assert tiny_data.train.users.max() <= tiny_data.n_users - 1
    assert tiny_data.train.items.max() <= tiny_data.n_items - 1
    with pytest.raises(KeyError):
        tiny_data.user_index(tiny_data.n_users + 1)


def test_split_sizes_and_disjointness():
    df = make_synthetic_frame(n_users=30, n_items=20, n_ratings=500, seed=1)
    train, val, test = split_frame(df, val_ratio=0.2, test_ratio=0.2, seed=5)
    assert len(train) + len(val) + len(test) == len(df)
    assert abs(len(val) - 100) <= 1 and abs(len(test) - 100) <= 1
    key = lambda d: set(zip(d["user_id"], d["item_id"], d["timestamp"]))  # noqa: E731
    assert not key(train) & key(val)
    assert not key(train) & key(test)
    assert not key(val) & key(test)


def test_split_is_reproducible():
    df = make_synthetic_frame(n_users=20, n_items=20, n_ratings=300, seed=2)
    a = split_frame(df, seed=9)[0]
    b = split_frame(df, seed=9)[0]
    assert a.equals(b)


def test_temporal_split_keeps_newest_interactions_for_test():
    df = make_synthetic_frame(n_users=20, n_items=20, n_ratings=300, seed=2)
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    train, val, test = split_frame(
        shuffled, val_ratio=0.2, test_ratio=0.2, strategy="temporal"
    )
    assert train["timestamp"].max() <= val["timestamp"].min()
    assert val["timestamp"].max() <= test["timestamp"].min()
    assert len(train) + len(val) + len(test) == len(df)


def test_temporal_split_requires_timestamp():
    df = make_synthetic_frame(n_users=10, n_items=10, n_ratings=50, seed=1)
    with pytest.raises(ValueError, match="timestamp"):
        split_frame(df.drop(columns="timestamp"), strategy="temporal")


def test_unknown_split_strategy_raises():
    df = make_synthetic_frame(n_users=10, n_items=10, n_ratings=50, seed=1)
    with pytest.raises(ValueError, match="strategy"):
        split_frame(df, strategy="future")


def test_user_temporal_split_keeps_each_users_newest_interactions():
    df = make_synthetic_frame(n_users=12, n_items=20, n_ratings=180, seed=5)
    train, val, test = split_frame(
        df.sample(frac=1, random_state=3), val_ratio=0.2, test_ratio=0.2,
        strategy="user_temporal",
    )
    assert len(train) + len(val) + len(test) == len(df)
    for user_id, user_train in train.groupby("user_id"):
        user_val = val[val["user_id"] == user_id]
        user_test = test[test["user_id"] == user_id]
        if not user_val.empty:
            assert user_train["timestamp"].max() <= user_val["timestamp"].min()
        if not user_test.empty:
            previous = user_val if not user_val.empty else user_train
            assert previous["timestamp"].max() <= user_test["timestamp"].min()


def test_non_contiguous_ids_map_to_contiguous_indices():
    ids, mapping = build_id_mapping([9001, 42, 9001, 107])
    assert ids.tolist() == [42, 107, 9001]
    assert mapping == {42: 0, 107: 1, 9001: 2}


def test_invalid_ratios_raise():
    df = make_synthetic_frame(n_users=10, n_items=10, n_ratings=100, seed=3)
    with pytest.raises(ValueError):
        split_frame(df, val_ratio=0.6, test_ratio=0.5)


def test_individual_dataset_items():
    df = make_synthetic_frame(n_users=10, n_items=10, n_ratings=100, seed=4)
    train, _, _ = split_frame(df, seed=1)
    from src.data.dataset import _to_split  # noqa: PLC0415

    ds = IndividualRatingDataset(_to_split(train))
    user, item, rating = ds[0]
    assert user.dtype == torch.long and item.dtype == torch.long
    assert rating.dtype == torch.float32
    assert len(ds) == len(train)


def test_individual_loaders_batch_shapes(tiny_config, tiny_data):
    loaders = individual_loaders(tiny_data, batch_size=16, seed=0)
    assert set(loaders) == {"train", "val", "test"}
    users, items, ratings = next(iter(loaders["train"]))
    assert users.shape == items.shape == ratings.shape
    assert users.shape[0] <= 16


def test_group_loaders_batch_shapes(tiny_groups):
    loaders = group_loaders({"train": tiny_groups, "val": tiny_groups}, batch_size=8, seed=0)
    multi_hot, items, targets, ratings, mask, members = next(iter(loaders["train"]))
    b = multi_hot.shape[0]
    assert multi_hot.shape == (b, tiny_groups.n_users)
    assert items.shape == targets.shape == (b,)
    assert ratings.shape == mask.shape == (b, tiny_groups.members.shape[1])
    assert torch.allclose(multi_hot.sum(dim=1), mask.sum(dim=1))


def test_multi_hot_from_members_validates_range():
    vec = multi_hot_from_members([0, 2, -1], 5)
    assert vec.tolist() == [1.0, 0.0, 1.0, 0.0, 0.0]
    with pytest.raises(IndexError):
        multi_hot_from_members([5], 5)


def test_save_processed_writes_csvs(tiny_data, tmp_path):
    out = save_processed(tiny_data, tmp_path / "processed")
    for name in ("train", "val", "test"):
        assert (out / f"{name}.csv").exists()
    assert (out / "summary.json").exists()
    assert (out / "id_mappings.json").exists()


def test_missing_movielens_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError) as exc:
        load_ml100k_frame(tmp_path / "nope")
    assert "download_data.py" in str(exc.value)


@pytest.mark.skipif(
    not any(resolve("data/raw").rglob("u.data")) if resolve("data/raw").exists() else True,
    reason="MovieLens 100K not downloaded",
)
def test_real_ml100k_cardinalities():
    df = load_ml100k_frame("data/raw")
    assert len(df) == 100000
    assert df["user_id"].max() == 943
    assert df["item_id"].max() == 1682
    cfg = load_config("configs/default.yaml")
    data = build_rating_data(cfg)
    assert data.n_users == 943 and data.n_items == 1682
    assert np.isclose(len(data.train) + len(data.val) + len(data.test), 100000)


def test_synthetic_frame_caps_at_full_matrix_and_terminates():
    # Requesting more ratings than user x item pairs must not loop forever.
    df = make_synthetic_frame(n_users=6, n_items=5, n_ratings=10_000, seed=0)
    assert len(df) == 30
    assert df.duplicated(subset=["user_id", "item_id"]).sum() == 0
    dense = make_synthetic_frame(n_users=60, n_items=40, n_ratings=2500, seed=0)
    assert len(dense) == 2400
