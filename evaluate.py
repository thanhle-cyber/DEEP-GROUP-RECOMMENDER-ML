#!/usr/bin/env python3
"""Evaluate and compare every group-recommendation model.

Models compared (all on the **same** group test split, same backbone weights):

* ``ipa_gmf``, ``ipa_ncf``      - average of the individual member predictions
* ``mo_avg_gmf``, ``mo_avg_ncf`` - average of the member embeddings (multi-hot
  average aggregation) pushed through the frozen backbone head
* ``ggmf``, ``gncf``           - proposed learned deep aggregation

Outputs
-------
* ``outputs/metrics.csv``  - one row per model, one column per metric
* ``outputs/metrics.json`` - same data + per-group-size breakdown + provenance
* ``outputs/plots/*.png``  - per-metric bar charts, a grouped model x metric
  chart and a "metric vs group size" line chart

Examples
--------
    python evaluate.py
    python evaluate.py --models ggmf gncf ipa_gmf --split test
    python evaluate.py --quick --synthetic
    python evaluate.py --target min --tag run1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from src import pipeline  # noqa: E402
from src.data.aggregation import TARGETS  # noqa: E402
from src.eval.evaluator import evaluate_groups  # noqa: E402
from src.eval.metrics import GROUP_METRICS  # noqa: E402
from src.eval.plots import bar_per_metric, grouped_bar_all_metrics, metric_by_group_size  # noqa: E402
from src.models.baselines import build_baseline  # noqa: E402
from src.models.checkpoint import load_backbone, load_group_model  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.device import device_report, get_device  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402
from src.utils.paths import ensure_parent  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

LOGGER = get_logger("dgr.eval")

ALL_MODELS = ("ipa_gmf", "ipa_ncf", "mo_avg_gmf", "mo_avg_ncf", "ggmf", "gncf")
PRETTY = {
    "ipa_gmf": "IPA-GMF",
    "ipa_ncf": "IPA-NCF",
    "mo_avg_gmf": "MO-AVG-GMF",
    "mo_avg_ncf": "MO-AVG-NCF",
    "ggmf": "GGMF",
    "gncf": "GNCF",
}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Compare group recommenders (paper-style metrics)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", nargs="+", default=None, choices=list(ALL_MODELS))
    ap.add_argument("--split", choices=["test", "val", "train"], default="test")
    ap.add_argument("--target", choices=list(TARGETS), default=None)
    ap.add_argument("--tag", default=None, help="checkpoint filename suffix used at training time")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--csv", default=None, help="override outputs CSV path")
    ap.add_argument("--json", dest="json_path", default=None)
    ap.add_argument("--plots-dir", default=None)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--skip-missing", action="store_true",
                    help="skip models whose checkpoint is absent instead of failing")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="key.sub=value")
    return ap


def load_evaluable(name: str, cfg, device, tag=None):
    """Return a callable model for one of the six comparison entries."""
    if name in ("ipa_gmf", "ipa_ncf", "mo_avg_gmf", "mo_avg_ncf"):
        variant, kind = name.rsplit("_", 1)
        ckpt = pipeline.individual_ckpt_path(cfg, kind, tag=tag)
        if tag and not ckpt.exists():
            # Backbones are shared across group-size / tagged group runs, so fall
            # back to the untagged individual checkpoint (e.g. per-size group
            # training with --tag g3 does not retrain gmf.pt).
            untagged = pipeline.individual_ckpt_path(cfg, kind, tag=None)
            if untagged.exists():
                LOGGER.info("no %s; using shared backbone %s", ckpt.name, untagged.name)
                ckpt = untagged
        backbone, blob = load_backbone(ckpt, device=device)
        model = build_baseline(variant, backbone).to(device)
        return model, ckpt, blob
    if name in ("ggmf", "gncf"):
        kind = "gmf" if name == "ggmf" else "ncf"
        ckpt = pipeline.group_ckpt_path(cfg, kind, tag=tag)
        model, blob = load_group_model(ckpt, device=device)
        return model, ckpt, blob
    raise ValueError(f"unknown model {name!r}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    if args.quick:
        cfg = pipeline.apply_quick(cfg)
    if args.synthetic:
        cfg.set_path("data.synthetic", True)
    if args.target:
        cfg.set_path("group.target", args.target)
    if args.seed is not None:
        cfg.set_path("seed", args.seed)
    if args.device:
        cfg.set_path("device", args.device)

    set_seed(int(cfg.get("seed", 42)))
    device = get_device(str(cfg.get("device", "auto")))
    LOGGER.info("device: %s", device_report(device))

    # Deterministic data + group regeneration: identical seed/config as training.
    data = pipeline.prepare_data(cfg)
    groups = pipeline.make_group_data(cfg, data)
    loaders = pipeline.make_group_loaders(cfg, groups)
    loader = loaders[args.split]
    LOGGER.info(
        "evaluating on the %s group split: %d groups, target=%s",
        args.split, len(groups[args.split]), groups[args.split].target_name,
    )

    names = args.models or list(cfg.get_path("evaluate.models", ALL_MODELS))
    results: dict[str, dict] = {}
    per_size: dict[str, dict] = {}
    provenance: dict[str, dict] = {}

    for name in names:
        try:
            model, ckpt, blob = load_evaluable(name, cfg, device, tag=args.tag)
        except FileNotFoundError as exc:
            if args.skip_missing:
                LOGGER.warning("skipping %s: %s", name, exc)
                continue
            LOGGER.error("%s", exc)
            LOGGER.error("Train the missing model first, or pass --skip-missing.")
            return 2
        metrics = evaluate_groups(model, loader, device, by_size=True)
        per_size[PRETTY.get(name, name)] = metrics.pop("by_group_size", {})
        results[PRETTY.get(name, name)] = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        provenance[PRETTY.get(name, name)] = {
            "checkpoint": str(ckpt),
            "created_at": blob.get("created_at"),
            "model_type": blob.get("model_type"),
        }
        LOGGER.info(
            "%-11s group_mse_paper=%.4f mse=%.4f rmse=%.4f mae=%.4f member_mae=%.4f worst=%.4f",
            PRETTY.get(name, name), metrics["group_mse_paper"], metrics["mse"],
            metrics["rmse"], metrics["mae"], metrics["member_mae"], metrics["worst_member_mae"],
        )

    if not results:
        LOGGER.error("nothing evaluated - no checkpoints found.")
        return 3

    metric_cols = [m for m in GROUP_METRICS if any(m in v for v in results.values())]
    frame = pd.DataFrame(
        [{"model": k, **{m: v.get(m) for m in metric_cols}, "n_groups": v.get("n_groups")}
         for k, v in results.items()]
    )

    csv_path = ensure_parent(args.csv or cfg.get_path("evaluate.metrics_csv", "outputs/metrics.csv"))
    frame.to_csv(csv_path, index=False)
    json_path = ensure_parent(args.json_path or cfg.get_path("evaluate.metrics_json", "outputs/metrics.json"))
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "split": args.split,
                "target": groups[args.split].target_name,
                "n_groups": len(groups[args.split]),
                "group_sizes": list(groups[args.split].sizes),
                "dataset": pipeline.data_meta(cfg, data),
                "seed": cfg.get("seed", 42),
                "results": results,
                "by_group_size": per_size,
                "checkpoints": provenance,
            },
            fh,
            indent=2,
        )
    LOGGER.info("metrics -> %s", csv_path)
    LOGGER.info("metrics -> %s", json_path)

    if not args.no_plots:
        plots_dir = args.plots_dir or cfg.get_path("evaluate.plots_dir", "outputs/plots")
        written = bar_per_metric(results, plots_dir)
        written.append(grouped_bar_all_metrics(results, Path(plots_dir) / "model_vs_metric.png"))
        by_size_plot = metric_by_group_size(per_size, "group_mse_paper", Path(plots_dir) / "metric_by_group_size.png")
        if by_size_plot:
            written.append(by_size_plot)
        LOGGER.info("plots -> %s", ", ".join(str(p) for p in written))

    print()
    print(frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
