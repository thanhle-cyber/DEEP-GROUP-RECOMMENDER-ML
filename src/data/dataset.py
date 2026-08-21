"""MovieLens 100K loading, ID mapping, splitting and PyTorch datasets.

ID mapping
----------
External user and item ids are mapped to contiguous, 0-based tensor indices.
MovieLens happens to use consecutive 1-based ids, but the explicit mapping also
supports filtered datasets and application/database ids with gaps.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..utils.paths import ensure_parent, resolve

ML100K_SEP = "\t"
ML100K_COLUMNS = ["user_id", "item_id", "rating", "timestamp"]


# --------------------------------------------------------------------------- #
# Containers
# --------------------------------------------------------------------------- #
@dataclass
class RatingSplit:
    """A set of individual ratings with 0-based tensor indices."""

    users: np.ndarray  # int64, 0-based
    items: np.ndarray  # int64, 0-based
    ratings: np.ndarray  # float32

    def __len__(self) -> int:
        return int(self.users.shape[0])

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"user_index": self.users, "item_index": self.items, "rating": self.ratings}
        )


@dataclass
class RatingData:
    """Full dataset: splits plus cardinalities and id mappings."""

    train: RatingSplit
    val: RatingSplit
    test: RatingSplit
    n_users: int
    n_items: int
    rating_min: float = 1.0
    rating_max: float = 5.0
    user_ids: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    item_ids: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))

    # -- external id <-> 0-based tensor index helpers ---------------------
    @property
    def user_id_to_index(self) -> Dict[int, int]:
        return {int(uid): i for i, uid in enumerate(self.user_ids)}

    @property
    def item_id_to_index(self) -> Dict[int, int]:
        return {int(iid): i for i, iid in enumerate(self.item_ids)}

    def user_index(self, user_id: int) -> int:
        idx = self.user_id_to_index.get(int(user_id))
        if idx is None:
            raise KeyError(f"Unknown user id {user_id}")
        return idx

    def item_index(self, item_id: int) -> int:
        idx = self.item_id_to_index.get(int(item_id))
        if idx is None:
            raise KeyError(f"Unknown item id {item_id}")
        return idx

    def summary(self) -> dict:
        return {
            "n_users": self.n_users,
            "n_items": self.n_items,
            "n_train": len(self.train),
            "n_val": len(self.val),
            "n_test": len(self.test),
            "rating_min": self.rating_min,
            "rating_max": self.rating_max,
        }


# --------------------------------------------------------------------------- #
# Raw loading
# --------------------------------------------------------------------------- #
def find_ratings_file(raw_dir: str | Path = "data/raw") -> Path:
    """Locate ``u.data`` inside the raw data directory (any nesting depth)."""
    root = resolve(raw_dir)
    direct = root / "ml-100k" / "u.data"
    if direct.exists():
        return direct
    if (root / "u.data").exists():
        return root / "u.data"
    matches = sorted(root.rglob("u.data")) if root.exists() else []
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"MovieLens 100K 'u.data' not found under {root}. "
        "Run: python scripts/download_data.py"
    )


def load_ml100k_frame(raw_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Read ``u.data`` into a DataFrame with the original 1-based ids."""
    path = find_ratings_file(raw_dir)
    df = pd.read_csv(path, sep=ML100K_SEP, names=ML100K_COLUMNS, engine="python")
    df = df.astype({"user_id": "int64", "item_id": "int64", "rating": "float32"})
    return df


def make_synthetic_frame(
    n_users: int = 60,
    n_items: int = 80,
    n_ratings: int = 3000,
    seed: int = 0,
) -> pd.DataFrame:
    """Generate a MovieLens-shaped synthetic rating table (1-based ids).

    Ratings follow a low-rank latent model, discretised to ``{1..5}``, so a
    factorisation model can actually learn something during smoke tests.
    """
    if n_users < 1 or n_items < 1:
        raise ValueError("n_users and n_items must be >= 1")
    rng = np.random.default_rng(seed)
    # A dataset can never hold more than n_users * n_items distinct ratings.
    n_ratings = int(min(int(n_ratings), n_users * n_items))
    k = 4
    pu = rng.normal(0.0, 1.0, size=(n_users, k))
    qi = rng.normal(0.0, 1.0, size=(n_items, k))
    pairs: set[tuple[int, int]] = set()
    # Guarantee every user and every item appears at least once.
    for u in range(n_users):
        pairs.add((u, int(rng.integers(n_items))))
    for i in range(n_items):
        pairs.add((int(rng.integers(n_users)), i))
    # Fill up with random pairs, then fall back to an exhaustive scan when the
    # requested density approaches the full matrix (rejection sampling stalls).
    attempts, max_attempts = 0, 20 * max(n_ratings, 1) + 1000
    while len(pairs) < n_ratings and attempts < max_attempts:
        attempts += 1
        pairs.add((int(rng.integers(n_users)), int(rng.integers(n_items))))
    if len(pairs) < n_ratings:
        for u in range(n_users):
            for i in range(n_items):
                if len(pairs) >= n_ratings:
                    break
                pairs.add((u, i))
            if len(pairs) >= n_ratings:
                break
    users, items = zip(*sorted(pairs))
    users_arr = np.asarray(users, dtype=np.int64)
    items_arr = np.asarray(items, dtype=np.int64)
    raw = (pu[users_arr] * qi[items_arr]).sum(axis=1)
    raw = 3.0 + raw / (np.abs(raw).max() + 1e-9) * 2.0
    ratings = np.clip(np.rint(raw + rng.normal(0, 0.3, size=raw.shape)), 1, 5)
    return pd.DataFrame(
        {
            "user_id": users_arr + 1,  # 1-based, like MovieLens
            "item_id": items_arr + 1,
            "rating": ratings.astype("float32"),
            "timestamp": np.arange(len(ratings), dtype="int64"),
        }
    )


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def split_frame(
    df: pd.DataFrame,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    strategy: str = "random",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split ratings into train/validation/test.

    ``random`` preserves the seeded protocol used by the original research
    reproduction. ``temporal`` uses one global time boundary. ``user_temporal``
    reserves each user's newest interactions and is the primary CineMatch
    ranking protocol because every sufficiently active user remains evaluable.
    """
    if not (0.0 <= val_ratio < 1.0 and 0.0 <= test_ratio < 1.0):
        raise ValueError("val_ratio and test_ratio must be in [0, 1)")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be < 1")
    strategy = str(strategy).strip().lower()
    if strategy not in {"random", "temporal", "user_temporal"}:
        raise ValueError("strategy must be 'random', 'temporal' or 'user_temporal'")
    n_val = int(round(len(df) * val_ratio))
    n_test = int(round(len(df) * test_ratio))
    if strategy == "random":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(df))
        test_idx = perm[:n_test]
        val_idx = perm[n_test : n_test + n_val]
        train_idx = perm[n_test + n_val :]
        take = lambda idx: df.iloc[np.sort(idx)].reset_index(drop=True)  # noqa: E731
        return take(train_idx), take(val_idx), take(test_idx)

    if "timestamp" not in df.columns:
        raise ValueError("temporal split requires a 'timestamp' column")
    if strategy == "user_temporal":
        train_parts, val_parts, test_parts = [], [], []
        for _, user_frame in df.groupby("user_id", sort=True):
            ordered_user = user_frame.sort_values(
                ["timestamp", "item_id"], kind="stable"
            ).reset_index(drop=True)
            size = len(ordered_user)
            if size < 2:
                train_parts.append(ordered_user)
                continue
            user_test = max(1, int(round(size * test_ratio))) if test_ratio > 0 else 0
            user_val = max(1, int(round(size * val_ratio))) if val_ratio > 0 and size >= 3 else 0
            overflow = max(user_test + user_val - (size - 1), 0)
            reduce_val = min(user_val, overflow)
            user_val -= reduce_val
            overflow -= reduce_val
            user_test -= min(user_test, overflow)
            boundary = size - user_test - user_val
            train_parts.append(ordered_user.iloc[:boundary])
            if user_val:
                val_parts.append(ordered_user.iloc[boundary : boundary + user_val])
            if user_test:
                test_parts.append(ordered_user.iloc[boundary + user_val :])
        empty = df.iloc[:0].copy()
        combine = lambda parts: pd.concat(parts, ignore_index=True) if parts else empty.copy()  # noqa: E731
        return combine(train_parts), combine(val_parts), combine(test_parts)
    ordered = df.sort_values(
        ["timestamp", "user_id", "item_id"], kind="stable"
    ).reset_index(drop=True)
    n_train = len(ordered) - n_val - n_test
    train = ordered.iloc[:n_train].reset_index(drop=True)
    val = ordered.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test = ordered.iloc[n_train + n_val :].reset_index(drop=True)
    return train, val, test


def build_id_mapping(values: Iterable[int]) -> tuple[np.ndarray, Dict[int, int]]:
    """Return sorted external ids and their contiguous tensor indices."""
    ids = np.asarray(sorted({int(value) for value in values}), dtype=np.int64)
    if ids.size == 0:
        raise ValueError("cannot build an id mapping from an empty collection")
    return ids, {int(value): index for index, value in enumerate(ids)}


def _to_split(
    df: pd.DataFrame,
    user_id_to_index: Dict[int, int] | None = None,
    item_id_to_index: Dict[int, int] | None = None,
) -> RatingSplit:
    if user_id_to_index is None:
        _, user_id_to_index = build_id_mapping(df["user_id"])
    if item_id_to_index is None:
        _, item_id_to_index = build_id_mapping(df["item_id"])

    try:
        users = df["user_id"].map(user_id_to_index).to_numpy(dtype=np.int64)
        items = df["item_id"].map(item_id_to_index).to_numpy(dtype=np.int64)
    except (TypeError, ValueError) as exc:
        raise ValueError("rating split contains an id missing from the mapping") from exc
    return RatingSplit(
        users=users,
        items=items,
        ratings=df["rating"].to_numpy(dtype=np.float32),
    )


def build_rating_data(cfg, seed: int | None = None) -> RatingData:
    """Build a :class:`RatingData` from a config mapping.

    Honours ``data.synthetic`` (unit tests / smoke test) and ``data.max_ratings``
    (quick mode subsampling).
    """
    data_cfg = dict(cfg.get("data", {}) if hasattr(cfg, "get") else {})
    seed = int(cfg.get("seed", 42)) if seed is None else int(seed)

    if data_cfg.get("synthetic", False):
        df = make_synthetic_frame(
            n_users=int(data_cfg.get("synthetic_n_users", 60)),
            n_items=int(data_cfg.get("synthetic_n_items", 80)),
            n_ratings=int(data_cfg.get("synthetic_n_ratings", 3000)),
            seed=seed,
        )
    else:
        df = load_ml100k_frame(data_cfg.get("raw_dir", "data/raw"))

    # Build mappings before quick-mode subsampling so model cardinalities remain
    # stable and every id from the source dataset can be served later.
    user_ids, user_id_to_index = build_id_mapping(df["user_id"])
    item_ids, item_id_to_index = build_id_mapping(df["item_id"])
    n_users = int(user_ids.size)
    n_items = int(item_ids.size)

    max_ratings = data_cfg.get("max_ratings")
    if max_ratings and len(df) > int(max_ratings):
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(df), size=int(max_ratings), replace=False))
        df = df.iloc[keep].reset_index(drop=True)

    train_df, val_df, test_df = split_frame(
        df,
        val_ratio=float(data_cfg.get("val_ratio", 0.1)),
        test_ratio=float(data_cfg.get("test_ratio", 0.1)),
        seed=seed,
        strategy=str(data_cfg.get("split_strategy", "random")),
    )
    return RatingData(
        train=_to_split(train_df, user_id_to_index, item_id_to_index),
        val=_to_split(val_df, user_id_to_index, item_id_to_index),
        test=_to_split(test_df, user_id_to_index, item_id_to_index),
        n_users=n_users,
        n_items=n_items,
        rating_min=float(data_cfg.get("rating_min", float(df["rating"].min()))),
        rating_max=float(data_cfg.get("rating_max", float(df["rating"].max()))),
        user_ids=user_ids,
        item_ids=item_ids,
    )


def save_processed(data: RatingData, processed_dir: str | Path = "data/processed") -> Path:
    """Persist the splits as CSV plus a small JSON summary (runtime artefacts)."""
    out_dir = resolve(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        getattr(data, name).as_frame().to_csv(out_dir / f"{name}.csv", index=False)
    meta = ensure_parent(out_dir / "summary.json")
    with open(meta, "w", encoding="utf-8") as fh:
        json.dump(data.summary(), fh, indent=2)
    mappings = ensure_parent(out_dir / "id_mappings.json")
    with open(mappings, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "user_ids": [int(value) for value in data.user_ids],
                "item_ids": [int(value) for value in data.item_ids],
            },
            fh,
            indent=2,
        )
    return out_dir


# --------------------------------------------------------------------------- #
# PyTorch datasets
# --------------------------------------------------------------------------- #
class IndividualRatingDataset(Dataset):
    """``(user_index, item_index) -> rating`` samples for the GMF/NCF backbones."""

    def __init__(self, split: RatingSplit):
        # np.array(..., copy=True) guarantees a writable buffer (pandas columns
        # can be read-only, which torch.as_tensor would warn about).
        self.users = torch.from_numpy(np.array(split.users, dtype=np.int64, copy=True))
        self.items = torch.from_numpy(np.array(split.items, dtype=np.int64, copy=True))
        self.ratings = torch.from_numpy(np.array(split.ratings, dtype=np.float32, copy=True))

    def __len__(self) -> int:
        return int(self.users.shape[0])

    def __getitem__(self, idx: int):
        return self.users[idx], self.items[idx], self.ratings[idx]


class GroupDataset(Dataset):
    """Groups encoded as multi-hot user vectors.

    Each sample is ``(multi_hot[n_users], item_index, target, member_ratings,
    member_mask)`` where ``member_ratings``/``member_mask`` are padded to the
    largest group in the collection so that member-level metrics stay available.
    """

    def __init__(self, groups: "GroupCollection"):
        self.groups = groups
        self.n_users = groups.n_users
        self.members = groups.members  # padded int64 (-1 = pad)
        self.items = torch.as_tensor(groups.items, dtype=torch.long)
        self.targets = torch.as_tensor(groups.targets, dtype=torch.float32)
        self.member_ratings = torch.as_tensor(groups.member_ratings, dtype=torch.float32)
        self.member_mask = torch.as_tensor(groups.member_mask, dtype=torch.float32)
        self.members_t = torch.as_tensor(groups.members, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.items.shape[0])

    def multi_hot(self, idx: int) -> torch.Tensor:
        vec = torch.zeros(self.n_users, dtype=torch.float32)
        members = self.members_t[idx]
        valid = members[members >= 0]
        vec[valid] = 1.0
        return vec

    def __getitem__(self, idx: int):
        return (
            self.multi_hot(idx),
            self.items[idx],
            self.targets[idx],
            self.member_ratings[idx],
            self.member_mask[idx],
            self.members_t[idx],
        )


def multi_hot_from_members(members: Iterable[int], n_users: int) -> torch.Tensor:
    """Build a single multi-hot vector from 0-based user indices."""
    vec = torch.zeros(n_users, dtype=torch.float32)
    for u in members:
        u = int(u)
        if u < 0:
            continue
        if not 0 <= u < n_users:
            raise IndexError(f"user index {u} out of range [0, {n_users})")
        vec[u] = 1.0
    return vec


# Imported late to avoid a circular import at module load time.
from .groups import GroupCollection  # noqa: E402  (re-export for typing)

__all__ = [
    "RatingSplit",
    "RatingData",
    "IndividualRatingDataset",
    "GroupDataset",
    "build_rating_data",
    "load_ml100k_frame",
    "make_synthetic_frame",
    "split_frame",
    "save_processed",
    "find_ratings_file",
    "multi_hot_from_members",
]
