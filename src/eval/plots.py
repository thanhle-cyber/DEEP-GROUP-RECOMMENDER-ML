"""Matplotlib comparison plots (headless-safe: Agg backend, no interactivity)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..utils.paths import ensure_dir  # noqa: E402

DEFAULT_METRICS = ("group_mse_paper", "mse", "rmse", "mae", "member_mae", "worst_member_mae")


def _models_and_values(results: Dict[str, Dict[str, float]], metric: str):
    models = [m for m in results if metric in results[m]]
    values = [float(results[m][metric]) for m in models]
    return models, values


def bar_per_metric(
    results: Dict[str, Dict[str, float]],
    out_dir: str | Path = "outputs/plots",
    metrics: Sequence[str] = DEFAULT_METRICS,
) -> list[Path]:
    """One bar chart per metric: model on the x-axis."""
    out = ensure_dir(out_dir)
    written: list[Path] = []
    for metric in metrics:
        models, values = _models_and_values(results, metric)
        if not models:
            continue
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        colors = ["#4C72B0" if not m.startswith("g") else "#C44E52" for m in models]
        bars = ax.bar(models, values, color=colors)
        ax.set_title(f"Group recommendation - {metric} (lower is better)")
        ax.set_ylabel(metric)
        ax.set_xlabel("model")
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, values):
            ax.annotate(
                f"{v:.4f}",
                (b.get_x() + b.get_width() / 2, b.get_height()),
                ha="center", va="bottom", fontsize=8,
            )
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        fig.tight_layout()
        path = out / f"metric_{metric}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        written.append(path)
    return written


def grouped_bar_all_metrics(
    results: Dict[str, Dict[str, float]],
    out_path: str | Path = "outputs/plots/model_vs_metric.png",
    metrics: Sequence[str] = DEFAULT_METRICS,
) -> Path:
    """Single grouped bar chart: metrics on the x-axis, one bar per model."""
    metrics = [m for m in metrics if any(m in v for v in results.values())]
    models = list(results)
    x = np.arange(len(metrics), dtype=float)
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(1.9 * len(metrics) + 3, 4.8))
    for i, model in enumerate(models):
        vals = [float(results[model].get(m, np.nan)) for m in metrics]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=model)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=15, ha="right")
    ax.set_ylabel("error (lower is better)")
    ax.set_title("Model x metric comparison - group recommendation")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=min(len(models), 3), fontsize=8)
    fig.tight_layout()
    from ..utils.paths import ensure_parent

    path = ensure_parent(out_path)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def metric_by_group_size(
    per_size: Dict[str, Dict[int, Dict[str, float]]],
    metric: str = "group_mse_paper",
    out_path: str | Path = "outputs/plots/metric_by_group_size.png",
) -> Path | None:
    """Line chart of one metric against the group size, one line per model."""
    from ..utils.paths import ensure_parent

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    plotted = False
    for model, sizes in per_size.items():
        if not sizes:
            continue
        xs = sorted(int(s) for s in sizes)
        ys = [float(sizes[s][metric]) for s in xs]
        ax.plot(xs, ys, marker="o", label=model)
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel("group size |G|")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} vs group size")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = ensure_parent(out_path)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def training_curves(
    history: Dict[str, list],
    out_path: str | Path = "outputs/plots/training_curve.png",
    title: str = "training",
) -> Path:
    from ..utils.paths import ensure_parent

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for key, values in history.items():
        if not values:
            continue
        ax.plot(range(1, len(values) + 1), values, marker="o", label=key)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss / metric")
    ax.set_title(f"Training curves - {title}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = ensure_parent(out_path)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
