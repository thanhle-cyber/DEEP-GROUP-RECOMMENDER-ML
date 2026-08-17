"""Unit tests for synthetic group generation and the group dataset."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.aggregation import aggregate
from src.data.dataset import GroupDataset, build_rating_data
from src.data.groups import GroupCollection, generate_group_splits, generate_groups


def _rating_table():
    """5 items x 6 users, dense enough for groups of size 2..6."""
    users, items, ratings = [], [], []
    rng = np.random.default_rng(0)
    for item in range(5):
        for user in range(6):
            users.append(user)
            items.append(item)
            ratings.append(float(rng.integers(1, 6)))
    return np.array(users), np.array(items), np.array(ratings, dtype=np.float32)


def test_members_all_rated_the_same_item():
    users, items, ratings = _rating_table()
    lookup = {(int(u), int(i)): float(r) for u, i, r in zip(users, items, ratings)}
    coll = generate_groups(users, items, ratings, n_groups=25, sizes=[2, 3, 4], seed=1)
    for rec in coll.to_records():
        for user, rating in zip(rec["members"], rec["individual_ratings"]):
            assert (user, rec["item"]) in lookup
            assert lookup[(user, rec["item"])] == pytest.approx(rating)


def test_group_sizes_within_request_and_members_unique():
    users, items, ratings = _rating_table()
    coll = generate_groups(users, items, ratings, n_groups=30, sizes=[2, 5], seed=2)
    for rec in coll.to_records():
        assert len(rec["members"]) in (2, 5)
        assert len(set(rec["members"])) == len(rec["members"])


@pytest.mark.parametrize("target", ["min", "max", "mean", "median", "mode"])
def test_target_matches_aggregation(target):
    users, items, ratings = _rating_table()
    coll = generate_groups(users, items, ratings, n_groups=20, sizes=[3], target=target, seed=3)
    for rec in coll.to_records():
        assert rec["target"] == pytest.approx(aggregate(rec["individual_ratings"], target))
        assert rec["target_name"] == target


def test_supports_sizes_two_to_ten():
    # 12 users rated every one of 3 items -> groups up to size 10 are possible.
    users = np.repeat(np.arange(12), 3)
    items = np.tile(np.arange(3), 12)
    ratings = np.full(users.shape, 3.0, dtype=np.float32)
    coll = generate_groups(users, items, ratings, n_groups=40, sizes=list(range(2, 11)), seed=4)
    assert set(coll.group_sizes.tolist()).issubset(set(range(2, 11)))
    assert coll.members.shape[1] == max(coll.group_sizes.tolist())


def test_size_out_of_range_rejected():
    users, items, ratings = _rating_table()
    with pytest.raises(ValueError):
        generate_groups(users, items, ratings, n_groups=5, sizes=[11], seed=5)
    with pytest.raises(ValueError):
        generate_groups(users, items, ratings, n_groups=5, sizes=[1], seed=5)


def test_impossible_size_raises():
    users = np.array([0, 1])
    items = np.array([0, 1])
    ratings = np.array([3.0, 4.0], dtype=np.float32)
    with pytest.raises(ValueError):
        generate_groups(users, items, ratings, n_groups=5, sizes=[4], seed=6)


def test_generation_is_reproducible_and_seed_sensitive():
    users, items, ratings = _rating_table()
    a = generate_groups(users, items, ratings, n_groups=20, sizes=[3], seed=11)
    b = generate_groups(users, items, ratings, n_groups=20, sizes=[3], seed=11)
    c = generate_groups(users, items, ratings, n_groups=20, sizes=[3], seed=12)
    assert np.array_equal(a.members, b.members) and np.array_equal(a.items, b.items)
    assert not (np.array_equal(a.members, c.members) and np.array_equal(a.items, c.items))


def test_padding_and_mask_consistency():
    users = np.repeat(np.arange(8), 2)
    items = np.tile(np.arange(2), 8)
    ratings = np.full(users.shape, 4.0, dtype=np.float32)
    coll = generate_groups(users, items, ratings, n_groups=25, sizes=[2, 5], seed=7)
    sizes = coll.group_sizes
    for g in range(len(coll)):
        assert (coll.members[g] >= 0).sum() == sizes[g]
        assert coll.member_mask[g].sum() == sizes[g]
        assert np.all(coll.members[g][sizes[g]:] == -1)


def test_json_round_trip(tmp_path):
    users, items, ratings = _rating_table()
    coll = generate_groups(users, items, ratings, n_groups=15, sizes=[3], target="median", seed=8)
    path = coll.save_json(tmp_path / "groups.json")
    again = GroupCollection.load_json(path)
    assert np.array_equal(coll.members, again.members)
    assert np.allclose(coll.targets, again.targets)
    assert again.target_name == "median"


def test_split_aware_generation_uses_each_split(tiny_config):
    data = build_rating_data(tiny_config)
    cfg = tiny_config.copy()
    cfg.set_path("group.split_aware", True)
    cfg.set_path("group.sizes", [2])
    cfg.set_path("group.n_groups_train", 30)
    cfg.set_path("group.n_groups_val", 10)
    cfg.set_path("group.n_groups_test", 10)
    splits = generate_group_splits(cfg, data)
    assert set(splits) == {"train", "val", "test"}
    for name, coll in splits.items():
        pairs = {
            (int(u), int(i))
            for u, i in zip(getattr(data, name).users, getattr(data, name).items)
        }
        for rec in coll.to_records():
            for member in rec["members"]:
                assert (member, rec["item"]) in pairs


def test_group_dataset_multi_hot(tiny_groups):
    ds = GroupDataset(tiny_groups)
    multi_hot, item, target, ratings, mask, members = ds[0]
    assert multi_hot.shape == (tiny_groups.n_users,)
    assert multi_hot.sum().item() == mask.sum().item()
    assert torch.all(multi_hot[members[members >= 0]] == 1.0)
    assert item.dtype == torch.long
    assert target.dtype == torch.float32
    assert ratings.shape == mask.shape
