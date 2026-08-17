#!/usr/bin/env python3
"""Training entry point.

Stages
------
``individual``  train the GMF / NCF rating-prediction backbones (MAE, Adam,
                lr 0.001, batch 64, early stopping);
``group``       train the group aggregation MLP on multi-hot group vectors with
                the backbone frozen -> GGMF / GNCF;
``all``         both, in order.

Examples
--------
    python train.py --stage all --model both
    python train.py --stage individual --model gmf
    python train.py --stage group --model ncf --target min
    python train.py --stage all --model both --quick
    python train.py --config configs/quick.yaml --stage all
    python train.py --stage all --model gmf --synthetic --set train_individual.epochs=1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from src import pipeline  # noqa: E402
from src.data.aggregation import TARGETS  # noqa: E402
from src.eval.evaluator import evaluate_groups, evaluate_individual  # noqa: E402
from src.eval.plots import training_curves  # noqa: E402
from src.models.checkpoint import load_backbone, save_checkpoint  # noqa: E402
from src.training.trainer import train_group, train_individual  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.device import device_report, get_device  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402
from src.utils.paths import ensure_dir, ensure_parent  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

LOGGER = get_logger("dgr")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train GMF/NCF and GGMF/GNCF on MovieLens 100K")
    ap.add_argument("--config", default="configs/default.yaml", help="YAML config path")
    ap.add_argument("--stage", choices=["individual", "group", "all"], default="all")
    ap.add_argument("--model", choices=["gmf", "ncf", "both"], default="both")
    ap.add_argument("--target", choices=list(TARGETS), default=None,
                    help="group target aggregation (overrides group.target)")
    ap.add_argument("--epochs", type=int, default=None, help="override epochs of the active stage(s)")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None, help="auto | cpu | cuda")
    ap.add_argument("--quick", action="store_true", help="tiny demo run (subsampled, 2 epochs)")
    ap.add_argument("--synthetic", action="store_true",
                    help="use the built-in synthetic dataset (no MovieLens download needed)")
    ap.add_argument("--tag", default=None, help="suffix added to checkpoint filenames")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--log-every", type=int, default=0)
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="key.sub=value", help="arbitrary config override (repeatable)")
    return ap


def apply_cli(cfg, args):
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
    for stage in ("train_individual", "train_group"):
        if args.epochs is not None:
            cfg.set_path(f"{stage}.epochs", args.epochs)
        if args.batch_size is not None:
            cfg.set_path(f"{stage}.batch_size", args.batch_size)
        if args.lr is not None:
            cfg.set_path(f"{stage}.lr", args.lr)
    return cfg


def run_individual(cfg, data, device, kinds, tag=None, plots=True, log_every=0) -> dict:
    loaders = pipeline.make_individual_loaders(cfg, data)
    tcfg = dict(cfg.get("train_individual", {}))
    report = {}
    for kind in kinds:
        LOGGER.info("=== individual stage: %s ===", kind.upper())
        model = pipeline.new_backbone(cfg, data, kind).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        LOGGER.info("%s parameters: %d", kind.upper(), n_params)
        result = train_individual(model, loaders, tcfg, device, log_every=log_every)
        test_metrics = evaluate_individual(model, loaders["test"], device)
        LOGGER.info("[%s] test metrics: %s", kind, {k: round(v, 4) for k, v in test_metrics.items()})
        ckpt = pipeline.individual_ckpt_path(cfg, kind, tag=tag)
        save_checkpoint(
            ckpt,
            model,
            model_type=kind,
            stage="individual",
            arch=pipeline.arch_dict(cfg, data),
            data_meta=pipeline.data_meta(cfg, data),
            train_meta={**tcfg, "seed": cfg.get("seed", 42), **result.summary()},
            metrics={"val": result.val_metrics, "test": test_metrics},
        )
        LOGGER.info("saved checkpoint -> %s", ckpt)
        if plots:
            training_curves(
                result.history,
                pipeline.outputs_dir(cfg) / "plots" / f"train_{kind}.png",
                title=f"individual {kind}",
            )
        report[kind] = {
            "checkpoint": str(ckpt),
            "params": n_params,
            "val": result.val_metrics,
            "test": test_metrics,
            "best_epoch": result.best_epoch,
            "epochs_run": result.epochs_run,
        }
    return report


def run_group(cfg, data, device, kinds, tag=None, plots=True, log_every=0) -> dict:
    groups = pipeline.make_group_data(cfg, data)
    for name, coll in groups.items():
        LOGGER.info(
            "group split %-5s: %d groups, sizes %s, target=%s",
            name, len(coll), sorted(set(coll.group_sizes.tolist())), coll.target_name,
        )
    loaders = pipeline.make_group_loaders(cfg, groups)
    tcfg = dict(cfg.get("train_group", {}))
    gcfg = dict(cfg.get("group", {}))
    report = {}
    for kind in kinds:
        gname = pipeline.GROUP_OF[kind]
        LOGGER.info("=== group stage: %s (backbone %s frozen=%s) ===",
                    gname.upper(), kind.upper(), gcfg.get("freeze_backbone", True))
        ckpt_individual = pipeline.individual_ckpt_path(cfg, kind, tag=tag)
        if tag and not ckpt_individual.exists():
            # Backbones are shared across tagged group runs (e.g. one group model
            # per group size), so fall back to the untagged individual checkpoint.
            shared = pipeline.individual_ckpt_path(cfg, kind, tag=None)
            if shared.exists():
                LOGGER.info("no %s; using shared backbone %s",
                            ckpt_individual.name, shared.name)
                ckpt_individual = shared
        if not ckpt_individual.exists():
            raise FileNotFoundError(
                f"Individual checkpoint missing: {ckpt_individual}\n"
                f"Run first: python train.py --stage individual --model {kind}"
            )
        backbone, blob = load_backbone(ckpt_individual, device=device)
        LOGGER.info("loaded backbone %s (created %s)", ckpt_individual.name, blob.get("created_at"))
        model = pipeline.new_group_model(cfg, data, kind, backbone=backbone).to(device)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        LOGGER.info("%s trainable params: %d (frozen: %d)", gname.upper(), trainable, frozen)
        result = train_group(model, loaders, tcfg, device, log_every=log_every)
        test_metrics = evaluate_groups(model, loaders["test"], device, by_size=True)
        scalar_test = {k: v for k, v in test_metrics.items() if isinstance(v, (int, float))}
        LOGGER.info("[%s] test metrics: %s", gname, {k: round(v, 4) for k, v in scalar_test.items()})
        ckpt = pipeline.group_ckpt_path(cfg, kind, tag=tag)
        save_checkpoint(
            ckpt,
            model,
            model_type=gname,
            stage="group",
            arch=pipeline.arch_dict(cfg, data, group=True),
            data_meta=pipeline.data_meta(cfg, data),
            train_meta={
                **tcfg,
                "seed": cfg.get("seed", 42),
                "target": gcfg.get("target", "mean"),
                "group_sizes": list(gcfg.get("sizes", [])),
                "backbone_checkpoint": str(ckpt_individual),
                **result.summary(),
            },
            metrics={"val": result.val_metrics, "test": scalar_test},
            extra={"by_group_size": test_metrics.get("by_group_size", {})},
        )
        LOGGER.info("saved checkpoint -> %s", ckpt)
        if plots:
            training_curves(
                result.history,
                pipeline.outputs_dir(cfg) / "plots" / f"train_{gname}.png",
                title=f"group {gname}",
            )
        report[gname] = {
            "checkpoint": str(ckpt),
            "trainable_params": trainable,
            "val": result.val_metrics,
            "test": scalar_test,
            "best_epoch": result.best_epoch,
            "epochs_run": result.epochs_run,
        }
    return report


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = apply_cli(load_config(args.config, args.overrides), args)

    set_seed(int(cfg.get("seed", 42)))
    device = get_device(str(cfg.get("device", "auto")))
    LOGGER.info("device: %s | torch %s", device_report(device), torch.__version__)

    data = pipeline.prepare_data(cfg)
    LOGGER.info("data: %s", data.summary())

    kinds = pipeline.resolve_model_kinds(args.model)
    ensure_dir(pipeline.checkpoints_dir(cfg))
    ensure_dir(pipeline.outputs_dir(cfg))

    report = {"config": dict(cfg), "device": str(device), "data": data.summary(), "stages": {}}
    if args.stage in ("individual", "all"):
        report["stages"]["individual"] = run_individual(
            cfg, data, device, kinds, tag=args.tag,
            plots=not args.no_plots, log_every=args.log_every,
        )
    if args.stage in ("group", "all"):
        report["stages"]["group"] = run_group(
            cfg, data, device, kinds, tag=args.tag,
            plots=not args.no_plots, log_every=args.log_every,
        )

    out = ensure_parent(pipeline.outputs_dir(cfg) / "train_report.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    LOGGER.info("training report -> %s", out)
    LOGGER.info("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
