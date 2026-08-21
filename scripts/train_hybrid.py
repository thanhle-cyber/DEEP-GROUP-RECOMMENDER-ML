#!/usr/bin/env python3
"""Train Hybrid NCF and save a self-contained, versioned serving artifact."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from cinematch.recommendation.artifacts import save_hybrid_artifact
from cinematch.recommendation.hybrid import HybridNCF, HybridRatingDataset, HybridScorer, train_hybrid_ncf
from cinematch.recommendation.metadata import build_user_history_features, load_ml100k_catalog
from cinematch.recommendation.ranking import evaluate_ranking
from cinematch.recommendation.text import HashingTextEncoder, SentenceTextEncoder
from src.data.dataset import build_rating_data
from src.utils.config import load_config
from src.utils.device import get_device
from src.utils.seed import set_seed


def user_preference_sentences(train, catalog, n_users: int) -> list[str]:
    """Create leakage-safe preference text from liked TRAIN genres for simulation."""
    counts = np.zeros((n_users, len(catalog.genre_names)), dtype=np.float32)
    for user, item, rating in zip(train.users, train.items, train.ratings):
        if float(rating) >= 4.0:
            counts[int(user)] += catalog.genres[int(item)]
    sentences = []
    for row in counts:
        best = np.argsort(-row)[:3]
        names = [catalog.genre_names[index] for index in best if row[index] > 0 and catalog.genre_names[index] != "unknown"]
        sentences.append("Thích phim thể loại " + ", ".join(names) if names else "")
    return sentences


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cinematch.yaml")
    parser.add_argument("--encoder", choices=["sentence-transformer", "hashing"], default="sentence-transformer")
    parser.add_argument("--without-text", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", default="artifacts/hybrid_ncf_v1.pt")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.quick:
        cfg.set_path("data.max_ratings", 20_000)
        cfg.set_path("train_individual.epochs", 2)
        cfg.set_path("cinematch.negatives_per_user", 30)
    set_seed(int(cfg.get("seed", 42)))
    device = get_device(str(cfg.get("device", "auto")))
    data = build_rating_data(cfg)
    catalog = load_ml100k_catalog(data, cfg.get_path("data.raw_dir", "data/raw"))
    metadata = catalog.metadata_matrix.astype(np.float32)
    history = build_user_history_features(data.train, metadata, data.n_users)
    if args.encoder == "sentence-transformer":
        encoder = SentenceTextEncoder(cfg.get_path("cinematch.text_encoder"), device=str(device))
    else:
        encoder = HashingTextEncoder(64)
    movie_texts = [f"{title}. {' '.join(name for index, name in enumerate(catalog.genre_names) if catalog.genres[row, index] > 0)}" for row, title in enumerate(catalog.titles)]
    movie_text = encoder.encode(movie_texts)
    user_text = encoder.encode(user_preference_sentences(data.train, catalog, data.n_users))
    if args.without_text:
        movie_text.fill(0); user_text.fill(0)
    ccfg = dict(cfg.get("cinematch", {}))
    model = HybridNCF(
        data.n_users, data.n_items, history.shape[1], metadata.shape[1], movie_text.shape[1],
        factors=int(cfg.get_path("model.factors", 32)), feature_dim=int(ccfg.get("hybrid_feature_dim", 16)),
        layers=ccfg.get("hybrid_layers", [128, 64, 32]), dropout=float(cfg.get_path("model.dropout", 0.1)),
        rating_min=data.rating_min, rating_max=data.rating_max,
    )
    train_ds = HybridRatingDataset(data.train, history, user_text, metadata, movie_text)
    val_ds = HybridRatingDataset(data.val, history, user_text, metadata, movie_text)
    result = train_hybrid_ncf(
        model, train_ds, val_ds, epochs=int(cfg.get_path("train_individual.epochs", 20)),
        batch_size=int(cfg.get_path("train_individual.batch_size", 256)),
        lr=float(cfg.get_path("train_individual.lr", 0.001)), patience=3,
        seed=int(cfg.get("seed", 42)), device=device,
    )
    scorer = HybridScorer(model, history, user_text, metadata, movie_text, device)
    ranking = evaluate_ranking(
        scorer.score, data.train, data.test, data.n_users, data.n_items,
        k=int(ccfg.get("top_k", 10)), relevance_threshold=float(ccfg.get("relevance_threshold", 4.0)),
        negatives_per_user=ccfg.get("negatives_per_user", 100), seed=int(cfg.get("seed", 42)),
    ).as_dict()
    output = save_hybrid_artifact(
        args.output, model, catalog, data.user_ids, history, user_text, movie_text,
        encoder_name=encoder.model_name, data_version="ml-100k-temporal-v1",
        metrics={"ranking": ranking, "best_epoch": result.best_epoch, "text_enabled": not args.without_text},
    )
    print(json.dumps(ranking, indent=2)); print(f"Saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
