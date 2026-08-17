#!/usr/bin/env python3
"""Tkinter GUI (standard library only) for group predictions.

Features
--------
* enter a list of **1-based MovieLens user ids** (comma/space separated);
* either predict a single **item id** or get the group's **Top-N** items;
* pick any checkpoint from ``checkpoints/`` (dropdown) or browse to a file;
  the metadata inside the checkpoint tells the GUI which architecture to build,
  so ``ggmf``, ``gncf``, ``gmf`` and ``ncf`` files all work. For an individual
  ``gmf``/``ncf`` checkpoint you additionally choose the aggregation strategy
  (``ipa`` or ``mo_avg``), which reproduces the baselines;
* shows the group prediction, each member's individual prediction and the
  min/max/mean/median/mode of those individual predictions.

Headless usage (no display / CI):

    python predict_gui.py --headless --users 1,2,3 --item 50
    python predict_gui.py --headless --users 1,2,3 --top-n 10 \
        --checkpoint checkpoints/ggmf_mean.pt

Run without arguments to open the window:

    python predict_gui.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from src.data.aggregation import TARGETS, aggregate  # noqa: E402
from src.eval.evaluator import predict_single_group, top_n_items_for_group  # noqa: E402
from src.models.backbones import RatingBackbone  # noqa: E402
from src.models.baselines import build_baseline  # noqa: E402
from src.models.checkpoint import describe, list_checkpoints, load_model  # noqa: E402
from src.utils.device import get_device  # noqa: E402
from src.utils.paths import resolve  # noqa: E402

AGGREGATION_CHOICES = ("ipa", "mo_avg")


# --------------------------------------------------------------------------- #
# Core (GUI-independent) logic
# --------------------------------------------------------------------------- #
def parse_user_ids(text: str) -> List[int]:
    """Parse '1, 2 3;4' into ``[1, 2, 3, 4]`` (1-based MovieLens ids)."""
    raw = text.replace(",", " ").replace(";", " ").replace("\n", " ").split()
    ids: List[int] = []
    for token in raw:
        try:
            value = int(token)
        except ValueError as exc:
            raise ValueError(f"'{token}' is not an integer user id") from exc
        if value < 1:
            raise ValueError(f"user ids are 1-based; got {value}")
        if value not in ids:
            ids.append(value)
    if not ids:
        raise ValueError("please provide at least one user id")
    return ids


def load_item_titles(raw_dir: str = "data/raw") -> dict[int, str]:
    """Best-effort read of ``u.item`` -> ``{item_id: title}`` (may be empty)."""
    root = resolve(raw_dir)
    candidates = list(root.rglob("u.item")) if root.exists() else []
    if not candidates:
        return {}
    titles: dict[int, str] = {}
    with open(candidates[0], "r", encoding="latin-1") as fh:
        for line in fh:
            parts = line.split("|")
            if len(parts) >= 2:
                try:
                    titles[int(parts[0])] = parts[1]
                except ValueError:
                    continue
    return titles


class GroupPredictor:
    """Wraps a checkpoint and exposes 1-based-id predictions."""

    def __init__(self, checkpoint: str | Path, device: str = "auto", aggregation: str = "ipa"):
        self.device = get_device(device)
        self.model, self.meta = load_model(checkpoint, device=self.device)
        self.model_type = str(self.meta.get("model_type"))
        self.checkpoint = str(resolve(checkpoint))
        self.n_users = int(self.meta["arch"]["n_users"])
        self.n_items = int(self.meta["arch"]["n_items"])
        self.is_individual = isinstance(self.model, RatingBackbone)
        self.aggregation = aggregation
        if self.is_individual:
            self.backbone = self.model
            self.group_model = build_baseline(aggregation, self.backbone).to(self.device)
        else:
            self.backbone = self.model.backbone
            self.group_model = self.model

    # -- id mapping (1-based MovieLens -> 0-based tensor) -------------------
    def user_indices(self, user_ids: Sequence[int]) -> List[int]:
        out = []
        for uid in user_ids:
            idx = int(uid) - 1
            if not 0 <= idx < self.n_users:
                raise ValueError(f"user id {uid} outside 1..{self.n_users}")
            out.append(idx)
        return out

    def item_index(self, item_id: int) -> int:
        idx = int(item_id) - 1
        if not 0 <= idx < self.n_items:
            raise ValueError(f"item id {item_id} outside 1..{self.n_items}")
        return idx

    # -- predictions --------------------------------------------------------
    def predict_item(self, user_ids: Sequence[int], item_id: int) -> float:
        members = self.user_indices(user_ids)
        value = predict_single_group(
            self.group_model, members, [self.item_index(item_id)], self.n_users, self.device
        )
        return float(value[0])

    @torch.no_grad()
    def individual_predictions(self, user_ids: Sequence[int], item_id: int) -> List[float]:
        members = self.user_indices(user_ids)
        item = torch.full((len(members),), self.item_index(item_id), dtype=torch.long, device=self.device)
        users = torch.tensor(members, dtype=torch.long, device=self.device)
        return [float(v) for v in self.backbone(users, item).detach().cpu().numpy()]

    def top_n(self, user_ids: Sequence[int], n: int = 10) -> List[tuple[int, float]]:
        members = self.user_indices(user_ids)
        ranked = top_n_items_for_group(
            self.group_model, members, self.n_users, self.n_items, top_n=n, device=self.device
        )
        return [(idx + 1, score) for idx, score in ranked]  # back to 1-based ids

    def describe(self) -> dict:
        return {
            "checkpoint": self.checkpoint,
            "model_type": self.model_type,
            "stage": self.meta.get("stage"),
            "aggregation": self.aggregation if self.is_individual else "learned MLP",
            "n_users": self.n_users,
            "n_items": self.n_items,
            "target": self.meta.get("train", {}).get("target"),
            "device": str(self.device),
        }


def report_text(pred: GroupPredictor, user_ids: Sequence[int], item_id: int | None, top_n: int | None,
                titles: dict[int, str] | None = None) -> str:
    titles = titles or {}
    lines = []
    info = pred.describe()
    lines.append(f"checkpoint : {Path(info['checkpoint']).name}")
    lines.append(f"model      : {info['model_type']} ({info['aggregation']})  device={info['device']}")
    lines.append(f"group      : users {list(user_ids)}  (0-based indices {pred.user_indices(user_ids)})")
    if item_id is not None:
        group_pred = pred.predict_item(user_ids, item_id)
        indiv = pred.individual_predictions(user_ids, item_id)
        title = titles.get(int(item_id), "")
        lines.append("")
        lines.append(f"item {item_id} {('- ' + title) if title else ''}")
        lines.append(f"  GROUP PREDICTION : {group_pred:.4f}")
        lines.append("  member predictions:")
        for uid, value in zip(user_ids, indiv):
            lines.append(f"    user {uid:>4} : {value:.4f}")
        lines.append("  aggregations of the member predictions:")
        for name in TARGETS:
            lines.append(f"    {name:<7}: {aggregate(indiv, name):.4f}")
    if top_n:
        ranked = pred.top_n(user_ids, top_n)
        lines.append("")
        lines.append(f"Top-{top_n} items for this group:")
        for rank, (iid, score) in enumerate(ranked, start=1):
            title = titles.get(int(iid), "")
            lines.append(f"  {rank:>2}. item {iid:>5}  score {score:.4f}  {title}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Tkinter GUI
# --------------------------------------------------------------------------- #
def run_gui(default_checkpoint: str | None = None, checkpoints_dir: str = "checkpoints",
            device: str = "auto") -> int:  # pragma: no cover - interactive
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    available = [c for c in list_checkpoints(checkpoints_dir) if "error" not in c]
    paths = [c["path"] for c in available]
    if default_checkpoint:
        default_path = str(resolve(default_checkpoint))
        if default_path not in paths:
            paths.insert(0, default_path)
    titles = load_item_titles()

    root = tk.Tk()
    root.title("Deep Group Recommender - GGMF / GNCF (MovieLens 100K)")
    root.geometry("880x640")

    state = {"predictor": None}

    frm = ttk.Frame(root, padding=10)
    frm.pack(fill="both", expand=True)

    # --- checkpoint row ---
    ttk.Label(frm, text="Checkpoint:").grid(row=0, column=0, sticky="w")
    ckpt_var = tk.StringVar(value=paths[0] if paths else "")
    ckpt_box = ttk.Combobox(frm, textvariable=ckpt_var, values=paths, width=78)
    ckpt_box.grid(row=0, column=1, columnspan=3, sticky="we", pady=2)

    def browse():
        chosen = filedialog.askopenfilename(
            title="Select a checkpoint", filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")]
        )
        if chosen:
            ckpt_var.set(chosen)

    ttk.Button(frm, text="Browse...", command=browse).grid(row=0, column=4, padx=4)

    ttk.Label(frm, text="Baseline aggregation\n(only for gmf/ncf checkpoints):").grid(
        row=1, column=0, sticky="w"
    )
    agg_var = tk.StringVar(value="ipa")
    ttk.Combobox(frm, textvariable=agg_var, values=list(AGGREGATION_CHOICES), width=12,
                 state="readonly").grid(row=1, column=1, sticky="w")

    info_var = tk.StringVar(value="no model loaded")
    ttk.Label(frm, textvariable=info_var, foreground="#334").grid(
        row=2, column=0, columnspan=5, sticky="w", pady=(2, 8)
    )

    # --- inputs ---
    ttk.Label(frm, text="User IDs (1-based, comma separated):").grid(row=3, column=0, sticky="w")
    users_var = tk.StringVar(value="1, 2, 3")
    ttk.Entry(frm, textvariable=users_var, width=50).grid(row=3, column=1, columnspan=2, sticky="we")

    mode_var = tk.StringVar(value="item")
    ttk.Radiobutton(frm, text="Single item", variable=mode_var, value="item").grid(row=4, column=0, sticky="w")
    item_var = tk.StringVar(value="50")
    ttk.Entry(frm, textvariable=item_var, width=12).grid(row=4, column=1, sticky="w")
    ttk.Radiobutton(frm, text="Top-N", variable=mode_var, value="topn").grid(row=5, column=0, sticky="w")
    topn_var = tk.StringVar(value="10")
    ttk.Entry(frm, textvariable=topn_var, width=12).grid(row=5, column=1, sticky="w")

    out = tk.Text(frm, height=24, wrap="none")
    out.grid(row=7, column=0, columnspan=5, sticky="nsew", pady=(10, 0))
    scroll = ttk.Scrollbar(frm, command=out.yview)
    scroll.grid(row=7, column=5, sticky="ns")
    out.configure(yscrollcommand=scroll.set)
    frm.rowconfigure(7, weight=1)
    frm.columnconfigure(1, weight=1)

    def load_model_action():
        path = ckpt_var.get().strip()
        if not path:
            messagebox.showerror("No checkpoint", "Choose a checkpoint file first.")
            return
        try:
            state["predictor"] = GroupPredictor(path, device=device, aggregation=agg_var.get())
            meta = describe(path)
            info_var.set(
                f"loaded {meta['model_type']} | users={meta['n_users']} items={meta['n_items']} "
                f"factors={meta['factors']} target={meta['target']} created={meta['created_at']}"
            )
        except Exception as exc:  # noqa: BLE001 - surface every load error in the GUI
            state["predictor"] = None
            info_var.set("load failed")
            messagebox.showerror("Load failed", str(exc))

    def predict_action():
        if state["predictor"] is None:
            load_model_action()
        pred = state["predictor"]
        if pred is None:
            return
        try:
            users = parse_user_ids(users_var.get())
            item_id = int(item_var.get()) if mode_var.get() == "item" else None
            top_n = int(topn_var.get()) if mode_var.get() == "topn" else None
            text = report_text(pred, users, item_id, top_n, titles)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Prediction failed", str(exc))
            return
        out.delete("1.0", "end")
        out.insert("1.0", text)

    ttk.Button(frm, text="Load model", command=load_model_action).grid(row=6, column=0, pady=8, sticky="w")
    ttk.Button(frm, text="Predict", command=predict_action).grid(row=6, column=1, pady=8, sticky="w")
    ttk.Button(frm, text="Quit", command=root.destroy).grid(row=6, column=2, pady=8, sticky="w")

    if paths:
        load_model_action()
    else:
        info_var.set("no checkpoints found - train a model first (python train.py --stage all)")
    root.mainloop()
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Group prediction GUI / CLI")
    ap.add_argument("--checkpoint", default=None, help="checkpoint path (default: first in checkpoints/)")
    ap.add_argument("--checkpoints-dir", default="checkpoints")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--aggregation", choices=list(AGGREGATION_CHOICES), default="ipa",
                    help="aggregation used when the checkpoint is an individual gmf/ncf model")
    ap.add_argument("--headless", action="store_true", help="print a prediction instead of opening the GUI")
    ap.add_argument("--users", default="1,2,3", help="comma separated 1-based user ids")
    ap.add_argument("--item", type=int, default=None, help="1-based item id")
    ap.add_argument("--top-n", type=int, default=None)
    ap.add_argument("--list-checkpoints", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_checkpoints:
        found = list_checkpoints(args.checkpoints_dir)
        if not found:
            print(f"No checkpoints in {resolve(args.checkpoints_dir)}")
            return 1
        for item in found:
            print(item)
        return 0

    if not args.headless:
        return run_gui(args.checkpoint, args.checkpoints_dir, args.device)

    checkpoint = args.checkpoint
    if checkpoint is None:
        found = [c for c in list_checkpoints(args.checkpoints_dir) if "error" not in c]
        if not found:
            print(f"No checkpoints in {resolve(args.checkpoints_dir)}; train a model first.", file=sys.stderr)
            return 2
        # Prefer a group model when available.
        group_first = sorted(found, key=lambda c: 0 if c["model_type"] in ("ggmf", "gncf") else 1)
        checkpoint = group_first[0]["path"]

    predictor = GroupPredictor(checkpoint, device=args.device, aggregation=args.aggregation)
    users = parse_user_ids(args.users)
    item = args.item
    top_n = args.top_n
    if item is None and top_n is None:
        item = 1
    print(report_text(predictor, users, item, top_n, load_item_titles()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
