#!/usr/bin/env python3
"""Compare Average, Least Misery and AWM on held-out synthetic groups."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from cinematch.recommendation.artifacts import load_hybrid_artifact
from cinematch.recommendation.group import evaluate_group_samples
from src.data.dataset import build_rating_data
from src.data.groups import generate_groups
from src.utils.config import load_config
from src.utils.paths import ensure_parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cinematch.yaml")
    parser.add_argument("--artifact", default="artifacts/hybrid_ncf_v1.pt")
    parser.add_argument("--groups", type=int, default=2500)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--threshold", type=float, default=2.5)
    parser.add_argument("--output", default="outputs/cinematch/group_strategy_metrics.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data = build_rating_data(cfg)
    artifact = load_hybrid_artifact(args.artifact)
    if artifact["catalog_object"].movie_ids.tolist() != data.item_ids.tolist():
        raise ValueError("artifact and configured dataset use different movie mappings")
    groups = generate_groups(
        data.test.users, data.test.items, data.test.ratings, n_groups=args.groups,
        sizes=args.sizes, target="mean", n_users=data.n_users, n_items=data.n_items,
        seed=int(cfg.get("seed", 42)),
    )
    scorer = artifact["scorer"]
    predicted, actual = [], []
    for row in range(len(groups)):
        mask = groups.member_mask[row] > 0
        members = groups.members[row][mask]
        item = int(groups.items[row])
        predicted.append(scorer.score(members, np.full(members.shape, item, dtype=np.int64)))
        actual.append(groups.member_ratings[row][mask])
    reports = {
        strategy: evaluate_group_samples(predicted, actual, strategy, args.threshold)
        for strategy in ("average", "least_misery", "average_without_misery")
    }
    payload = {
        "artifact": str(args.artifact), "threshold": args.threshold,
        "requested_groups": args.groups, "generated_groups": len(groups),
        "sizes": args.sizes, "models": reports,
    }
    output = ensure_parent(args.output)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2)); print(f"Saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
