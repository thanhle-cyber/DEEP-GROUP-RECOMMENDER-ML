"""Versioned Hybrid NCF artifact persistence."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from .hybrid import HybridNCF, HybridScorer
from .metadata import MovieCatalog

ARTIFACT_FORMAT = "cinematch-hybrid-v1"


def save_hybrid_artifact(
    path: str | Path,
    model: HybridNCF,
    catalog: MovieCatalog,
    user_ids: np.ndarray,
    user_history: np.ndarray,
    user_text: np.ndarray,
    movie_text: np.ndarray,
    encoder_name: str,
    data_version: str,
    metrics: dict | None = None,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": ARTIFACT_FORMAT,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_version": output.stem,
        "model_config": model.config(),
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "catalog": {
            "movie_ids": catalog.movie_ids,
            "titles": catalog.titles,
            "genres": catalog.genres,
            "years": catalog.years,
            "runtimes": catalog.runtimes,
            "overviews": catalog.overviews,
            "genre_names": catalog.genre_names,
        },
        "features": {
            "user_ids": np.asarray(user_ids, dtype=np.int64),
            "user_history": np.asarray(user_history, dtype=np.float32),
            "user_text": np.asarray(user_text, dtype=np.float32),
            "movie_metadata": catalog.metadata_matrix.astype(np.float32),
            "movie_text": np.asarray(movie_text, dtype=np.float32),
        },
        "encoder_name": str(encoder_name),
        "data_version": str(data_version),
        "metrics": dict(metrics or {}),
    }
    torch.save(payload, output)
    return output


def load_hybrid_artifact(path: str | Path, device: str | torch.device = "cpu") -> dict:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != ARTIFACT_FORMAT:
        raise ValueError(f"Unsupported CineMatch artifact: {path}")
    model_config = dict(payload["model_config"])
    model_config.pop("kind", None)
    model = HybridNCF(**model_config)
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    raw = payload["catalog"]
    catalog = MovieCatalog(
        movie_ids=np.asarray(raw["movie_ids"], dtype=np.int64), titles=list(raw["titles"]),
        genres=np.asarray(raw["genres"], dtype=np.float32), years=np.asarray(raw["years"], dtype=np.float32),
        runtimes=np.asarray(raw["runtimes"], dtype=np.float32), overviews=list(raw["overviews"]),
        genre_names=list(raw["genre_names"]),
    )
    features = payload["features"]
    scorer = HybridScorer(
        model, features["user_history"], features["user_text"],
        features["movie_metadata"], features["movie_text"], device=device,
    )
    return {**payload, "model": model, "catalog_object": catalog, "scorer": scorer}
