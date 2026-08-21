#!/usr/bin/env python3
"""Train/evaluate Most Popular, MF, GMF and NCF on one ranking protocol."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from cinematch.recommendation.baselines import MatrixFactorization, MostPopular, train_matrix_factorization
from cinematch.recommendation.ranking import TorchModelScorer, evaluate_ranking
from src import pipeline
from src.models.checkpoint import save_checkpoint
from src.training.trainer import train_individual
from src.utils.config import load_config
from src.utils.device import get_device
from src.utils.paths import ensure_parent
from src.utils.seed import set_seed


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--config", default="configs/cinematch.yaml")
    result.add_argument("--quick", action="store_true")
    result.add_argument("--output", default="outputs/cinematch/ranking_metrics.json")
    return result


def main() -> int:
    args = parser().parse_args()
    cfg = load_config(args.config)
    if args.quick:
        cfg.set_path("data.max_ratings", 20_000)
        cfg.set_path("train_individual.epochs", 2)
        cfg.set_path("train_individual.batch_size", 256)
        cfg.set_path("cinematch.negatives_per_user", 30)
    set_seed(int(cfg.get("seed", 42)))
    device = get_device(str(cfg.get("device", "auto")))
    data = pipeline.prepare_data(cfg)
    ccfg = dict(cfg.get("cinematch", {}))
    common = dict(
        train=data.train, test=data.test, n_users=data.n_users, n_items=data.n_items,
        k=int(ccfg.get("top_k", 10)), relevance_threshold=float(ccfg.get("relevance_threshold", 4.0)),
        negatives_per_user=ccfg.get("negatives_per_user", 100), seed=int(cfg.get("seed", 42)),
    )
    reports: dict[str, dict] = {}
    popular = MostPopular(data.n_items, positive_threshold=common["relevance_threshold"]).fit(data.train)
    reports["most_popular"] = evaluate_ranking(popular.score, **common).as_dict()

    mf = MatrixFactorization(data.n_users, data.n_items, factors=int(ccfg.get("mf_factors", 32)))
    mf_result = train_matrix_factorization(
        mf, data.train, data.val, epochs=int(cfg.get_path("train_individual.epochs", 20)),
        batch_size=int(cfg.get_path("train_individual.batch_size", 256)),
        lr=float(cfg.get_path("train_individual.lr", 0.001)), seed=int(cfg.get("seed", 42)), device=device,
    )
    reports["matrix_factorization"] = evaluate_ranking(TorchModelScorer(mf, device).score, **common).as_dict()
    torch.save(
        {"format": "cinematch-mf-v1", "state_dict": mf.state_dict(), "config": {
            "n_users": data.n_users, "n_items": data.n_items, "factors": mf.factors,
            "rating_min": data.rating_min, "rating_max": data.rating_max,
        }, "user_ids": data.user_ids, "item_ids": data.item_ids, "best_epoch": mf_result.best_epoch},
        ensure_parent("artifacts/matrix_factorization.pt"),
    )

    loaders = pipeline.make_individual_loaders(cfg, data)
    train_cfg = dict(cfg.get("train_individual", {}))
    for kind in ("gmf", "ncf"):
        model = pipeline.new_backbone(cfg, data, kind).to(device)
        result = train_individual(model, loaders, train_cfg, device)
        report = evaluate_ranking(TorchModelScorer(model, device).score, **common).as_dict()
        reports[kind] = report
        save_checkpoint(
            f"artifacts/{kind}_cinematch.pt", model, kind, "individual",
            pipeline.arch_dict(cfg, data), pipeline.data_meta(cfg, data),
            train_meta={**train_cfg, "seed": cfg.get("seed", 42), **result.summary()},
            metrics={"ranking": report}, extra={"user_ids": data.user_ids, "item_ids": data.item_ids},
        )
    output = ensure_parent(args.output)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump({"protocol": common | {"train": "<RatingSplit>", "test": "<RatingSplit>"}, "models": reports}, handle, indent=2)
    print(json.dumps(reports, indent=2))
    print(f"Saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
