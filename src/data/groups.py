"""Synthetic group generation, following the paper's protocol.

Protocol
--------
1. pick an item ``i`` that has at least ``G`` ratings in the current split;
2. sample ``G`` distinct users that **all rated** ``i``;
3. store the members, the item, their individual ratings and the aggregated
   target (``min``/``max``/``mean``/``median``/``mode``).

Because all members rated the same item, the group has a ground-truth
"consensus" rating for that item, which is exactly what the group model has to
predict. Groups for the train/val/test group sets are generated from the
corresponding individual split (``split_aware: true``), so no rating used to
build a test group was seen while training the backbone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np

from ..utils.paths import ensure_parent, resolve
from .aggregation import TARGETS, get_aggregation

PAD = -1
MIN_GROUP_SIZE = 2
MAX_GROUP_SIZE = 10


@dataclass
class GroupCollection:
    """A padded collection of generated groups.

    Attributes
    ----------
    members : ``(n_groups, max_size)`` int64, 0-based user indices, ``-1`` padded
    items : ``(n_groups,)`` int64, 0-based item indices
    member_ratings : ``(n_groups, max_size)`` float32, ``0`` on padding
    member_mask : ``(n_groups, max_size)`` float32, 1 for real members
    targets : ``(n_groups,)`` float32, aggregated ground truth
    """

    members: np.ndarray
    items: np.ndarray
    member_ratings: np.ndarray
    member_mask: np.ndarray
    targets: np.ndarray
    n_users: int
    n_items: int
    target_name: str = "mean"
    sizes: tuple[int, ...] = ()

    def __len__(self) -> int:
        return int(self.items.shape[0])

    @property
    def group_sizes(self) -> np.ndarray:
        return self.member_mask.sum(axis=1).astype(np.int64)

    def to_records(self) -> List[dict]:
        out = []
        for g in range(len(self)):
            mask = self.member_mask[g] > 0
            out.append(
                {
                    "members": [int(u) for u in self.members[g][mask]],
                    "item": int(self.items[g]),
                    "individual_ratings": [float(r) for r in self.member_ratings[g][mask]],
                    "target": float(self.targets[g]),
                    "target_name": self.target_name,
                }
            )
        return out

    def save_json(self, path: str | Path) -> Path:
        out = ensure_parent(path)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "n_users": self.n_users,
                    "n_items": self.n_items,
                    "target": self.target_name,
                    "sizes": list(self.sizes),
                    "groups": self.to_records(),
                },
                fh,
            )
        return out

    @staticmethod
    def load_json(path: str | Path) -> "GroupCollection":
        with open(resolve(path), "r", encoding="utf-8") as fh:
            blob = json.load(fh)
        records = blob["groups"]
        return build_from_records(
            records,
            n_users=int(blob["n_users"]),
            n_items=int(blob["n_items"]),
            target_name=blob.get("target", "mean"),
            sizes=tuple(blob.get("sizes", ())),
        )


def build_from_records(
    records: Sequence[dict],
    n_users: int,
    n_items: int,
    target_name: str = "mean",
    sizes: Iterable[int] = (),
) -> GroupCollection:
    """Assemble a padded :class:`GroupCollection` from plain dict records."""
    if not records:
        raise ValueError("no group records supplied")
    max_size = max(len(r["members"]) for r in records)
    n = len(records)
    members = np.full((n, max_size), PAD, dtype=np.int64)
    items = np.zeros(n, dtype=np.int64)
    ratings = np.zeros((n, max_size), dtype=np.float32)
    mask = np.zeros((n, max_size), dtype=np.float32)
    targets = np.zeros(n, dtype=np.float32)
    for g, rec in enumerate(records):
        m = list(rec["members"])
        r = list(rec["individual_ratings"])
        members[g, : len(m)] = m
        ratings[g, : len(r)] = r
        mask[g, : len(m)] = 1.0
        items[g] = int(rec["item"])
        targets[g] = float(rec["target"])
    return GroupCollection(
        members=members,
        items=items,
        member_ratings=ratings,
        member_mask=mask,
        targets=targets,
        n_users=n_users,
        n_items=n_items,
        target_name=target_name,
        sizes=tuple(sorted(set(sizes))) if sizes else tuple(sorted({len(r["members"]) for r in records})),
    )


def build_item_to_raters(
    users: np.ndarray, items: np.ndarray, ratings: np.ndarray
) -> Dict[int, tuple[np.ndarray, np.ndarray]]:
    """Index ``item_index -> (user_indices, ratings)`` for group sampling."""
    order = np.argsort(items, kind="stable")
    items_sorted = items[order]
    users_sorted = users[order]
    ratings_sorted = ratings[order]
    boundaries = np.flatnonzero(np.diff(items_sorted)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [items_sorted.size]))
    index: Dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for s, e in zip(starts, ends):
        index[int(items_sorted[s])] = (users_sorted[s:e], ratings_sorted[s:e])
    return index


def validate_sizes(sizes: Sequence[int], min_size: int = MIN_GROUP_SIZE, max_size: int = MAX_GROUP_SIZE):
    sizes = [int(s) for s in sizes]
    if not sizes:
        raise ValueError("group sizes must not be empty")
    bad = [s for s in sizes if not (min_size <= s <= max_size)]
    if bad:
        raise ValueError(f"group sizes {bad} outside supported range [{min_size}, {max_size}]")
    return sizes


def generate_groups(
    users: np.ndarray,
    items: np.ndarray,
    ratings: np.ndarray,
    n_groups: int,
    sizes: Sequence[int] = (3, 4, 5),
    target: str = "mean",
    n_users: int | None = None,
    n_items: int | None = None,
    seed: int = 42,
    min_size: int = MIN_GROUP_SIZE,
    max_size: int = MAX_GROUP_SIZE,
    unique: bool = True,
) -> GroupCollection:
    """Generate ``n_groups`` synthetic groups from a rating split.

    Parameters
    ----------
    users, items, ratings
        Parallel arrays of a rating split (0-based indices).
    n_groups
        Number of groups to draw. If the split cannot supply that many unique
        groups, fewer groups are returned (a warning-free best effort).
    sizes
        Allowed group sizes; each group draws one uniformly at random.
    target
        Aggregation name for the ground-truth group rating.
    unique
        Avoid duplicate ``(item, frozenset(members))`` groups.
    """
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; expected one of {TARGETS}")
    sizes = validate_sizes(sizes, min_size=min_size, max_size=max_size)
    if n_groups <= 0:
        raise ValueError("n_groups must be positive")

    users = np.asarray(users, dtype=np.int64)
    items = np.asarray(items, dtype=np.int64)
    ratings = np.asarray(ratings, dtype=np.float32)
    n_users = int(n_users if n_users is not None else users.max() + 1)
    n_items = int(n_items if n_items is not None else items.max() + 1)

    index = build_item_to_raters(users, items, ratings)
    agg = get_aggregation(target)
    rng = np.random.default_rng(seed)

    # Candidate items per size: item must have >= size raters.
    candidates: Dict[int, np.ndarray] = {}
    for size in sorted(set(sizes)):
        eligible = np.array(
            [it for it, (u, _) in index.items() if u.size >= size], dtype=np.int64
        )
        if eligible.size:
            candidates[size] = eligible
    if not candidates:
        raise ValueError(
            "No item has enough raters to build a group of the requested sizes; "
            "reduce `group.sizes` or use a denser split."
        )

    usable_sizes = np.array(sorted(candidates.keys()), dtype=np.int64)
    seen: set[tuple[int, frozenset]] = set()
    records: List[dict] = []
    max_attempts = max(50 * n_groups, 1000)
    attempts = 0
    while len(records) < n_groups and attempts < max_attempts:
        attempts += 1
        size = int(rng.choice(usable_sizes))
        pool = candidates[size]
        item = int(pool[rng.integers(pool.size)])
        raters, item_ratings = index[item]
        pick = rng.choice(raters.size, size=size, replace=False)
        members = raters[pick].astype(np.int64)
        member_ratings = item_ratings[pick].astype(np.float32)
        key = (item, frozenset(int(m) for m in members))
        if unique and key in seen:
            continue
        seen.add(key)
        records.append(
            {
                "members": [int(m) for m in members],
                "item": item,
                "individual_ratings": [float(r) for r in member_ratings],
                "target": float(agg(member_ratings)),
            }
        )
    if not records:
        raise RuntimeError("group generation produced no groups")
    return build_from_records(
        records, n_users=n_users, n_items=n_items, target_name=target, sizes=sizes
    )


def generate_group_splits(cfg, data, seed: int | None = None) -> Dict[str, GroupCollection]:
    """Generate train/val/test group collections from a :class:`RatingData`."""
    gcfg = dict(cfg.get("group", {}))
    seed = int(cfg.get("seed", 42)) if seed is None else int(seed)
    sizes = gcfg.get("sizes", [3, 4, 5])
    target = str(gcfg.get("target", "mean"))
    split_aware = bool(gcfg.get("split_aware", True))
    counts = {
        "train": int(gcfg.get("n_groups_train", 20000)),
        "val": int(gcfg.get("n_groups_val", 2500)),
        "test": int(gcfg.get("n_groups_test", 2500)),
    }
    out: Dict[str, GroupCollection] = {}
    for offset, (name, count) in enumerate(counts.items()):
        source = getattr(data, name) if split_aware else data.train
        out[name] = generate_groups(
            source.users,
            source.items,
            source.ratings,
            n_groups=count,
            sizes=sizes,
            target=target,
            n_users=data.n_users,
            n_items=data.n_items,
            seed=seed + 1000 * (offset + 1),
            min_size=int(gcfg.get("min_size", MIN_GROUP_SIZE)),
            max_size=int(gcfg.get("max_size", MAX_GROUP_SIZE)),
        )
    return out
