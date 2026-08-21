"""Movie metadata loading and leakage-safe user-history features."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.data.dataset import RatingData, RatingSplit, find_ratings_file

ML100K_GENRES = [
    "unknown", "Action", "Adventure", "Animation", "Children", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


@dataclass(frozen=True)
class MovieCatalog:
    movie_ids: np.ndarray
    titles: list[str]
    genres: np.ndarray
    years: np.ndarray
    runtimes: np.ndarray
    overviews: list[str]
    genre_names: list[str]

    @property
    def n_items(self) -> int:
        return int(len(self.movie_ids))

    @property
    def metadata_matrix(self) -> np.ndarray:
        return np.concatenate(
            [self.genres.astype(np.float32), self.years[:, None], self.runtimes[:, None]], axis=1
        )


def _parse_year(release_dates: pd.Series) -> np.ndarray:
    years = pd.to_datetime(release_dates, format="%d-%b-%Y", errors="coerce").dt.year
    filled = years.fillna(years.median() if years.notna().any() else 1995).to_numpy(dtype=np.float32)
    mean, std = float(filled.mean()), float(filled.std()) or 1.0
    return ((filled - mean) / std).astype(np.float32)


def load_ml100k_catalog(data: RatingData, raw_dir: str | Path = "data/raw") -> MovieCatalog:
    """Load titles/genres/year from ``u.item`` and align to training item mapping."""
    item_path = find_ratings_file(raw_dir).with_name("u.item")
    if not item_path.exists():
        raise FileNotFoundError(f"MovieLens metadata not found: {item_path}")
    columns = ["movie_id", "title", "release_date", "video_release", "imdb_url", *ML100K_GENRES]
    frame = pd.read_csv(item_path, sep="|", names=columns, encoding="latin-1", engine="python")
    frame = frame.set_index("movie_id")
    aligned = frame.reindex(data.item_ids)
    coverage = float(aligned["title"].notna().mean())
    if coverage < 1.0:
        missing = data.item_ids[aligned["title"].isna().to_numpy()][:5].tolist()
        raise ValueError(f"metadata coverage {coverage:.2%}; missing item ids such as {missing}")
    genres = aligned[ML100K_GENRES].fillna(0).to_numpy(dtype=np.float32)
    return MovieCatalog(
        movie_ids=np.asarray(data.item_ids, dtype=np.int64),
        titles=aligned["title"].fillna("").astype(str).tolist(),
        genres=genres,
        years=_parse_year(aligned["release_date"]),
        runtimes=np.zeros(len(aligned), dtype=np.float32),
        overviews=["" for _ in range(len(aligned))],
        genre_names=list(ML100K_GENRES),
    )


def catalog_from_records(
    movie_ids: Sequence[int],
    titles: Sequence[str],
    genres: np.ndarray,
    years: Sequence[float] | None = None,
    runtimes: Sequence[float] | None = None,
    overviews: Sequence[str] | None = None,
    genre_names: Sequence[str] | None = None,
) -> MovieCatalog:
    """Build an aligned catalog from an external metadata ETL result."""
    ids = np.asarray(movie_ids, dtype=np.int64)
    genre_matrix = np.asarray(genres, dtype=np.float32)
    if genre_matrix.ndim != 2 or genre_matrix.shape[0] != len(ids):
        raise ValueError("genres must have shape (n_items, n_genres)")
    n = len(ids)
    return MovieCatalog(
        movie_ids=ids,
        titles=[str(value) for value in titles],
        genres=genre_matrix,
        years=np.asarray(years if years is not None else np.zeros(n), dtype=np.float32),
        runtimes=np.asarray(runtimes if runtimes is not None else np.zeros(n), dtype=np.float32),
        overviews=[str(value or "") for value in (overviews or [""] * n)],
        genre_names=list(genre_names or [f"genre_{i}" for i in range(genre_matrix.shape[1])]),
    )


def build_user_history_features(
    train: RatingSplit,
    movie_features: np.ndarray,
    n_users: int,
    rating_midpoint: float = 3.0,
) -> np.ndarray:
    """Aggregate movie features using training ratings only.

    Positive and negative deviations from the rating midpoint retain both liked
    and disliked genre/content signals. Users without history receive zeros.
    """
    features = np.asarray(movie_features, dtype=np.float32)
    sums = np.zeros((int(n_users), features.shape[1]), dtype=np.float32)
    weights = np.zeros(int(n_users), dtype=np.float32)
    for user, item, rating in zip(train.users, train.items, train.ratings):
        weight = float(rating) - float(rating_midpoint)
        sums[int(user)] += weight * features[int(item)]
        weights[int(user)] += abs(weight)
    nonzero = weights > 0
    sums[nonzero] /= weights[nonzero, None]
    return sums
