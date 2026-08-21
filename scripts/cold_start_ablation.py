#!/usr/bin/env python3
"""Compare Hybrid NCF with/without text for users limited to 5–10 ratings."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from cinematch.recommendation.ablation import choose_cold_start_cohort, restrict_cohort_history
from cinematch.recommendation.hybrid import HybridNCF, HybridRatingDataset, HybridScorer, train_hybrid_ncf
from cinematch.recommendation.metadata import build_user_history_features, load_ml100k_catalog
from cinematch.recommendation.ranking import evaluate_ranking
from cinematch.recommendation.text import HashingTextEncoder, SentenceTextEncoder
from scripts.train_hybrid import user_preference_sentences
from src.data.dataset import build_rating_data
from src.utils.config import load_config
from src.utils.device import get_device
from src.utils.paths import ensure_parent
from src.utils.seed import set_seed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cinematch.yaml")
    parser.add_argument("--observed-ratings", type=int, choices=range(5, 11), default=5)
    parser.add_argument("--encoder", choices=["sentence-transformer", "hashing"], default="sentence-transformer")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", default="outputs/cinematch/cold_start_ablation.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.quick:
        cfg.set_path("data.max_ratings", 20_000)
        cfg.set_path("train_individual.epochs", 2)
        cfg.set_path("cinematch.negatives_per_user", 30)
    seed = int(cfg.get("seed", 42)); set_seed(seed)
    device = get_device(str(cfg.get("device", "auto")))
    data = build_rating_data(cfg)
    cohort = choose_cold_start_cohort(data.train, data.n_users, args.observed_ratings, seed=seed)
    restricted_train = restrict_cohort_history(data.train, cohort, args.observed_ratings)
    catalog = load_ml100k_catalog(data, cfg.get_path("data.raw_dir", "data/raw"))
    metadata = catalog.metadata_matrix.astype(np.float32)
    history = build_user_history_features(restricted_train, metadata, data.n_users)
    encoder = SentenceTextEncoder(cfg.get_path("cinematch.text_encoder"), device=str(device)) if args.encoder == "sentence-transformer" else HashingTextEncoder(64)
    movie_sentences = [f"{title}. {' '.join(name for index, name in enumerate(catalog.genre_names) if catalog.genres[row, index] > 0)}" for row, title in enumerate(catalog.titles)]
    movie_text = encoder.encode(movie_sentences)
    user_text = encoder.encode(user_preference_sentences(restricted_train, catalog, data.n_users))
    ccfg = dict(cfg.get("cinematch", {})); reports = {}
    for label, text_enabled in (("without_text", False), ("with_text", True)):
        active_user_text = user_text if text_enabled else np.zeros_like(user_text)
        active_movie_text = movie_text if text_enabled else np.zeros_like(movie_text)
        model = HybridNCF(
            data.n_users, data.n_items, history.shape[1], metadata.shape[1], movie_text.shape[1],
            factors=int(cfg.get_path("model.factors", 32)), feature_dim=int(ccfg.get("hybrid_feature_dim", 16)),
            layers=ccfg.get("hybrid_layers", [128, 64, 32]), dropout=float(cfg.get_path("model.dropout", 0.1)),
        )
        result = train_hybrid_ncf(
            model,
            HybridRatingDataset(restricted_train, history, active_user_text, metadata, active_movie_text),
            HybridRatingDataset(data.val, history, active_user_text, metadata, active_movie_text),
            epochs=int(cfg.get_path("train_individual.epochs", 20)), batch_size=int(cfg.get_path("train_individual.batch_size", 256)),
            lr=float(cfg.get_path("train_individual.lr", 0.001)), seed=seed, device=device,
        )
        scorer = HybridScorer(model, history, active_user_text, metadata, active_movie_text, device)
        report = evaluate_ranking(
            scorer.score, restricted_train, data.test, data.n_users, data.n_items,
            k=int(ccfg.get("top_k", 10)), relevance_threshold=float(ccfg.get("relevance_threshold", 4.0)),
            negatives_per_user=ccfg.get("negatives_per_user", 100), seed=seed, user_indices=cohort,
        ).as_dict()
        reports[label] = {**report, "best_epoch": result.best_epoch}
    payload = {
        "observed_ratings": args.observed_ratings, "cohort_size": int(len(cohort)),
        "encoder": encoder.model_name, "protocol": "per-user temporal; cohort history restricted before features/training",
        "models": reports,
    }
    output = ensure_parent(args.output)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2)); print(f"Saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
