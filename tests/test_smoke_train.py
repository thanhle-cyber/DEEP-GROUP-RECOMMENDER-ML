"""End-to-end smoke tests on tiny synthetic data (seconds, CPU only).

Covers: individual training -> checkpointing -> group training with a frozen
backbone -> baseline + proposed evaluation -> CLI entry points -> GUI helpers.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src import pipeline
from src.eval.evaluator import evaluate_groups, evaluate_individual, predict_single_group
from src.models.baselines import build_baseline
from src.models.checkpoint import load_backbone, load_group_model, save_checkpoint
from src.training.trainer import train_group, train_individual
from src.utils.device import get_device

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def trained_backbone(tiny_config, tiny_data, tmp_path):
    device = get_device("cpu")
    loaders = pipeline.make_individual_loaders(tiny_config, tiny_data)
    model = pipeline.new_backbone(tiny_config, tiny_data, "gmf")
    result = train_individual(model, loaders, dict(tiny_config["train_individual"]), device)
    ckpt = tmp_path / "gmf.pt"
    save_checkpoint(
        ckpt, model, model_type="gmf", stage="individual",
        arch=pipeline.arch_dict(tiny_config, tiny_data),
        data_meta=pipeline.data_meta(tiny_config, tiny_data),
        train_meta=dict(tiny_config["train_individual"]),
        metrics={"val": result.val_metrics},
    )
    return model, ckpt, loaders, result


def test_individual_training_runs_and_metrics_are_finite(trained_backbone, tiny_config):
    model, ckpt, loaders, result = trained_backbone
    device = get_device("cpu")
    assert ckpt.exists()
    assert result.epochs_run >= 1
    metrics = evaluate_individual(model, loaders["test"], device)
    for key in ("mae", "mse", "rmse"):
        assert np.isfinite(metrics[key]) and metrics[key] >= 0.0


def test_group_stage_trains_only_the_aggregator(trained_backbone, tiny_config, tiny_data):
    device = get_device("cpu")
    _, ckpt, _, _ = trained_backbone
    backbone, _ = load_backbone(ckpt, device=device)
    frozen_before = backbone.user_embedding.weight.detach().clone()
    group_model = pipeline.new_group_model(tiny_config, tiny_data, "gmf", backbone=backbone)
    agg_before = group_model.aggregator.net[0].weight.detach().clone()

    groups = pipeline.make_group_data(tiny_config, tiny_data)
    loaders = pipeline.make_group_loaders(tiny_config, groups)
    result = train_group(group_model, loaders, dict(tiny_config["train_group"]), device)

    assert torch.equal(frozen_before, group_model.backbone.user_embedding.weight)
    assert not torch.equal(agg_before, group_model.aggregator.net[0].weight)
    assert np.isfinite(result.best_monitor)

    metrics = evaluate_groups(group_model, loaders["test"], device, by_size=True)
    for key in ("group_mse_paper", "mse", "rmse", "mae", "member_mae", "worst_member_mae"):
        assert np.isfinite(metrics[key]) and metrics[key] >= 0.0
    assert metrics["n_groups"] == len(groups["test"])
    assert metrics["by_group_size"]


def test_all_six_comparison_models_produce_predictions(trained_backbone, tiny_config, tiny_data):
    device = get_device("cpu")
    _, ckpt, _, _ = trained_backbone
    backbone, _ = load_backbone(ckpt, device=device)
    groups = pipeline.make_group_data(tiny_config, tiny_data)
    loaders = pipeline.make_group_loaders(tiny_config, groups)
    models = {
        "ipa_gmf": build_baseline("ipa", backbone),
        "mo_avg_gmf": build_baseline("mo_avg", backbone),
        "ggmf": pipeline.new_group_model(tiny_config, tiny_data, "gmf", backbone=backbone),
    }
    for name, model in models.items():
        metrics = evaluate_groups(model.to(device), loaders["test"], device)
        assert np.isfinite(metrics["group_mse_paper"]), name


def test_group_checkpoint_reload_gives_identical_predictions(tiny_config, tiny_data, tmp_path):
    device = get_device("cpu")
    model = pipeline.new_group_model(tiny_config, tiny_data, "ncf")
    arch = pipeline.arch_dict(tiny_config, tiny_data, group=True)
    ckpt = save_checkpoint(
        tmp_path / "gncf.pt", model, model_type="gncf", stage="group", arch=arch,
        data_meta=pipeline.data_meta(tiny_config, tiny_data),
        train_meta={"target": "mean"},
    )
    reloaded, blob = load_group_model(ckpt, device=device)
    members = [0, 3, 5]
    a = predict_single_group(model.eval(), members, [2, 4], tiny_data.n_users, device)
    b = predict_single_group(reloaded, members, [2, 4], tiny_data.n_users, device)
    assert np.allclose(a, b, atol=1e-6)
    assert blob["train"]["target"] == "mean"


def _run(argv: list[str], cwd: Path):
    return subprocess.run(
        [sys.executable, *argv], cwd=str(cwd), capture_output=True, text=True, timeout=1800
    )


@pytest.mark.slow
def test_cli_end_to_end_synthetic(tmp_path):
    """train.py -> evaluate.py -> predict_gui.py --headless, all synthetic."""
    common = [
        "--synthetic",
        "--set", "paths.checkpoints_dir=" + str(tmp_path / "ckpt"),
        "--set", "paths.outputs_dir=" + str(tmp_path / "out"),
        "--set", "data.synthetic_n_users=60",
        "--set", "data.synthetic_n_items=40",
        "--set", "data.synthetic_n_ratings=2500",
        "--set", "model.ncf_layers=[16,8]",
        "--set", "group.agg_layers=[16,8]",
        "--set", "group.sizes=[3]",
        "--set", "group.n_groups_train=200",
        "--set", "group.n_groups_val=60",
        "--set", "group.n_groups_test=60",
        "--set", "group.split_aware=false",
    ]
    train = _run(
        ["train.py", "--stage", "all", "--model", "both", "--epochs", "1",
         "--batch-size", "128", *common],
        ROOT,
    )
    assert train.returncode == 0, train.stderr[-3000:]
    ckpt_dir = tmp_path / "ckpt"
    for name in ("gmf.pt", "ncf.pt", "ggmf_mean.pt", "gncf_mean.pt"):
        assert (ckpt_dir / name).exists(), f"missing {name}\n{train.stdout[-2000:]}"

    ev = _run(
        ["evaluate.py", *common,
         "--csv", str(tmp_path / "out" / "metrics.csv"),
         "--json", str(tmp_path / "out" / "metrics.json"),
         "--plots-dir", str(tmp_path / "out" / "plots")],
        ROOT,
    )
    assert ev.returncode == 0, ev.stderr[-3000:]
    blob = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert set(blob["results"]) == {"IPA-GMF", "IPA-NCF", "MO-AVG-GMF", "MO-AVG-NCF", "GGMF", "GNCF"}
    for name, metrics in blob["results"].items():
        assert np.isfinite(metrics["group_mse_paper"]), name
    assert (tmp_path / "out" / "metrics.csv").exists()
    assert list((tmp_path / "out" / "plots").glob("*.png"))

    gui = _run(
        ["predict_gui.py", "--headless", "--users", "1,2,3", "--item", "5",
         "--checkpoint", str(ckpt_dir / "ggmf_mean.pt")],
        ROOT,
    )
    assert gui.returncode == 0, gui.stderr[-3000:]
    assert "GROUP PREDICTION" in gui.stdout

    gui_top = _run(
        ["predict_gui.py", "--headless", "--users", "1 2 3", "--top-n", "5",
         "--checkpoint", str(ckpt_dir / "gncf_mean.pt")],
        ROOT,
    )
    assert gui_top.returncode == 0, gui_top.stderr[-3000:]
    assert "Top-5" in gui_top.stdout

    gui_baseline = _run(
        ["predict_gui.py", "--headless", "--users", "1,2", "--item", "3",
         "--aggregation", "mo_avg", "--checkpoint", str(ckpt_dir / "gmf.pt")],
        ROOT,
    )
    assert gui_baseline.returncode == 0, gui_baseline.stderr[-3000:]
