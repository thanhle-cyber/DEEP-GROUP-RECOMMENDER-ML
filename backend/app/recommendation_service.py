"""Application adapter from SQLite profiles to the group recommender."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from cinematch.recommendation.group import GroupConstraints, GroupRecommender
from cinematch.recommendation.artifacts import load_hybrid_artifact
from cinematch.recommendation.metadata import catalog_from_records
from cinematch.recommendation.text import HashingTextEncoder, SentenceTextEncoder

from .db import Database, json_list


class DemoProfileScorer:
    """Transparent cold-start fallback used until a Hybrid NCF artifact is loaded."""

    model_version = "demo-profile-fallback-v1"

    def __init__(self, db: Database, movie_rows):
        self.db = db
        self.movie_rows = list(movie_rows)
        self.movie_ids = [int(row["id"]) for row in self.movie_rows]
        self.genres = [set(json_list(row["genres_json"])) for row in self.movie_rows]
        ratings = db.query_all("SELECT user_id, movie_id, rating FROM ratings")
        self.user_ratings: dict[int, dict[int, float]] = defaultdict(dict)
        item_values: dict[int, list[float]] = defaultdict(list)
        for row in ratings:
            self.user_ratings[int(row["user_id"])][int(row["movie_id"])] = float(row["rating"])
            item_values[int(row["movie_id"])].append(float(row["rating"]))
        all_values = [value for values in item_values.values() for value in values]
        self.global_mean = float(np.mean(all_values)) if all_values else 3.0
        self.item_mean = {
            movie_id: float(np.mean(values)) for movie_id, values in item_values.items()
        }
        self.preferences = {
            int(row["id"]): str(row["preference_text"] or "").lower()
            for row in db.query_all("SELECT id, preference_text FROM users")
        }

    def score(self, users, items):
        output = []
        for user, item_index in zip(users, items):
            user, item_index = int(user), int(item_index)
            movie_id = self.movie_ids[item_index]
            values = list(self.user_ratings.get(user, {}).values())
            user_mean = float(np.mean(values)) if values else self.global_mean
            movie_mean = self.item_mean.get(movie_id, self.global_mean)
            text = self.preferences.get(user, "")
            genre_match = any(genre.lower() in text for genre in self.genres[item_index])
            content_score = 4.25 if genre_match else 3.0
            known = self.user_ratings.get(user, {}).get(movie_id)
            score = known if known is not None else 0.45 * user_mean + 0.35 * movie_mean + 0.20 * content_score
            output.append(float(np.clip(score, 1.0, 5.0)))
        return np.asarray(output, dtype=np.float32)


@lru_cache(maxsize=2)
def _artifact(path: str):
    return load_hybrid_artifact(path, device="cpu")


@lru_cache(maxsize=2)
def _encoder(model_name: str, dimension: int):
    if model_name == "hashing-test-fallback":
        return HashingTextEncoder(dimension)
    return SentenceTextEncoder(model_name, device="cpu")


class ArtifactColdStartScorer:
    """Score application users as true cold-start profiles with a Hybrid artifact."""

    def __init__(self, db: Database, artifact_path: str):
        import torch

        payload = _artifact(str(Path(artifact_path).resolve()))
        self.torch = torch
        self.model = payload["model"].eval()
        self.catalog = payload["catalog_object"]
        self.features = payload["features"]
        self.model_version = str(payload["model_version"])
        self.movie_id_to_index = {int(value): index for index, value in enumerate(self.catalog.movie_ids)}
        self.encoder = _encoder(
            str(payload["encoder_name"]), int(np.asarray(self.features["user_text"]).shape[1])
        )
        self.user_history: dict[int, np.ndarray] = {}
        self.user_text: dict[int, np.ndarray] = {}
        for row in db.query_all("SELECT id,preference_text FROM users"):
            self.user_text[int(row["id"])] = self.encoder.encode([str(row["preference_text"] or "")])[0]
        grouped: dict[int, list] = defaultdict(list)
        for row in db.query_all("SELECT user_id,movie_id,rating FROM ratings"):
            item = self.movie_id_to_index.get(int(row["movie_id"]))
            if item is not None:
                grouped[int(row["user_id"])].append((item, float(row["rating"])))
        metadata = np.asarray(self.features["movie_metadata"], dtype=np.float32)
        for user_id in self.user_text:
            vector = np.zeros(metadata.shape[1], dtype=np.float32)
            weight_sum = 0.0
            for item, rating in grouped.get(user_id, []):
                weight = rating - 3.0
                vector += weight * metadata[item]
                weight_sum += abs(weight)
            if weight_sum:
                vector /= weight_sum
            self.user_history[user_id] = vector

    def score(self, users, items):
        torch = self.torch
        users_np, items_np = np.asarray(users, dtype=np.int64), np.asarray(items, dtype=np.int64)
        count = len(users_np)
        history = np.vstack([self.user_history[int(user)] for user in users_np])
        user_text = np.vstack([self.user_text[int(user)] for user in users_np])
        item_tensor = torch.as_tensor(items_np, dtype=torch.long)
        with torch.no_grad():
            values = self.model(
                torch.zeros(count, dtype=torch.long), item_tensor,
                torch.as_tensor(history), torch.as_tensor(user_text),
                torch.as_tensor(self.features["movie_metadata"])[item_tensor],
                torch.as_tensor(self.features["movie_text"])[item_tensor],
                known_user=torch.zeros(count), known_item=torch.ones(count),
            )
        return values.detach().cpu().numpy()


def build_recommendations(
    db: Database,
    member_ids: list[int],
    constraints_row,
    strategy: str,
    threshold: float,
    top_k: int,
):
    movies = db.query_all("SELECT * FROM movies ORDER BY id")
    if not movies:
        raise ValueError("movie catalog is empty")
    all_genres = sorted({genre for row in movies for genre in json_list(row["genres_json"])})
    genre_index = {genre: index for index, genre in enumerate(all_genres)}
    matrix = np.zeros((len(movies), len(all_genres)), dtype=np.float32)
    for row_index, row in enumerate(movies):
        for genre in json_list(row["genres_json"]):
            matrix[row_index, genre_index[genre]] = 1.0
    years = np.asarray([float(row["year"] or 0) for row in movies], dtype=np.float32)
    if np.any(years):
        nonzero = years[years > 0]
        years = (years - float(nonzero.mean())) / (float(nonzero.std()) or 1.0)
    catalog = catalog_from_records(
        [row["id"] for row in movies], [row["title"] for row in movies], matrix,
        years=years, runtimes=[float(row["runtime"] or 0) for row in movies],
        overviews=[row["overview"] for row in movies], genre_names=all_genres,
    )
    artifact_path = os.getenv("CINEMATCH_ARTIFACT", "").strip()
    if artifact_path and Path(artifact_path).exists():
        scorer = ArtifactColdStartScorer(db, artifact_path)
        if scorer.catalog.movie_ids.tolist() != catalog.movie_ids.tolist():
            raise ValueError("database movie catalog does not match the configured Hybrid artifact")
    else:
        scorer = DemoProfileScorer(db, movies)
    seen = [set() for _ in range(max(member_ids) + 1)]
    for row in db.query_all("SELECT user_id, movie_id FROM ratings"):
        if int(row["user_id"]) < len(seen):
            try:
                seen[int(row["user_id"])].add(catalog.movie_ids.tolist().index(int(row["movie_id"])))
            except ValueError:
                pass
    excluded_ids = json_list(constraints_row["excluded_movie_ids_json"]) if constraints_row else []
    id_to_index = {int(movie_id): index for index, movie_id in enumerate(catalog.movie_ids)}
    constraints = GroupConstraints(
        preferred_genres=tuple(json_list(constraints_row["preferred_genres_json"])) if constraints_row else (),
        excluded_genres=tuple(json_list(constraints_row["excluded_genres_json"])) if constraints_row else (),
        max_runtime=float(constraints_row["max_runtime"]) if constraints_row and constraints_row["max_runtime"] else None,
        excluded_items=tuple(id_to_index[value] for value in excluded_ids if value in id_to_index),
    )
    recommender = GroupRecommender(scorer, catalog, seen, scorer.model_version)
    return recommender.recommend(
        member_ids, constraints, strategy=strategy, threshold=threshold, top_k=top_k
    ), scorer.model_version
