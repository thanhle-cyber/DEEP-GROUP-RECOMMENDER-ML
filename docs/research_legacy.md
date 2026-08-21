# Deep Group Recommender — GGMF / GNCF on MovieLens 100K

PyTorch reproduction of **“Deep Neural Aggregation for Recommending Items to Group of Users”**
([arXiv:2307.09447v1](https://arxiv.org/abs/2307.09447v1), Dueñas-Lerín, Lara-Cabrera, Ortega, Bobadilla),
restricted to the **MovieLens 100K** dataset.

The paper's idea: instead of aggregating *individual predictions* (classic group
recommendation), represent the group `G` as a **multi-hot vector over all users**
and learn a **deep aggregation MLP** that projects it into the user latent space
of a *pre-trained, frozen* individual recommender. Two models follow from the two
backbones:

| model | backbone | group aggregation |
|---|---|---|
| **GGMF** | GMF (Generalised Matrix Factorisation) | learned MLP `943 → 64 → 32 → 16 → 8` (ReLU) |
| **GNCF** | NCF (Neural Collaborative Filtering) | learned MLP `943 → 64 → 32 → 16 → 8` (ReLU) |

Baselines implemented for comparison:

| baseline | how the group prediction is formed |
|---|---|
| **IPA-GMF / IPA-NCF** | mean of the members' *individual predictions*: \(\hat r_G = \frac{1}{|G|}\sum_{u\in G} f(u,i)\) |
| **MO-AVG-GMF / MO-AVG-NCF** | mean of the members' *user embeddings* (multi-hot average aggregation) fed to the same frozen backbone head |

---

## 1. Project layout

```
deep-group-recommender-ml100k/
├── configs/
│   ├── default.yaml          # paper setup (MAE, Adam lr=0.001, batch 64, early stopping)
│   └── quick.yaml            # tiny demo config (2 epochs, subsampled)
├── scripts/
│   └── download_data.py      # safe MovieLens 100K downloader (HTTPS + MD5 + safe unzip)
├── data/                     # created at runtime, never committed (see data/README.md)
│   ├── raw/                  # ml-100k/u.data, u.item, ...
│   └── processed/            # optional train/val/test CSV dumps
├── src/
│   ├── data/
│   │   ├── dataset.py        # loading, explicit ID mapping, random/temporal splits
│   │   ├── dataloader.py     # DataLoader factories (individual + group)
│   │   ├── groups.py         # synthetic group generation (item-anchored)
│   │   └── aggregation.py    # min / max / mean / median / mode targets
│   ├── models/
│   │   ├── backbones.py      # GMF, NCF (+ `forward_from_user_latent` contract)
│   │   ├── aggregator.py     # GroupAggregationMLP (multi-hot → user latent)
│   │   ├── group_models.py   # GGMF / GNCF (aggregator + frozen backbone)
│   │   ├── baselines.py      # IPA-*, MO-AVG-*
│   │   └── checkpoint.py     # save/load with full architecture metadata
│   ├── training/
│   │   ├── trainer.py        # individual + group training loops
│   │   └── early_stopping.py # patience + best-weight restore
│   ├── eval/
│   │   ├── metrics.py        # paper group MSE, MSE/RMSE/MAE, member & fairness metrics
│   │   ├── evaluator.py      # batched inference, single-group + Top-N helpers
│   │   └── plots.py          # comparison charts (Agg backend, headless safe)
│   ├── utils/                # config, paths, seeding, device, logging
│   └── pipeline.py           # glue shared by the CLIs
├── tests/                    # pytest unit tests + synthetic end-to-end smoke test
├── train.py                  # CLI: --stage individual|group|all  --model gmf|ncf|both
├── evaluate.py               # CLI: compares all 6 models → CSV + JSON + plots
├── compare_metrics.py        # alias of evaluate.py
├── predict_gui.py            # Tkinter GUI (+ --headless CLI mode)
├── requirements.txt
└── pytest.ini
```

Everything resolves paths from the **project root** (`src/utils/paths.py`), so
commands work from any working directory. No notebooks are involved.

---

## 2. Installation

### Linux / macOS

```bash
cd deep-group-recommender-ml100k
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU wheel (or see pytorch.org for CUDA)
pip install -r requirements.txt
# If `import tkinter` fails on Debian/Ubuntu:  sudo apt-get install python3-tk
```

### Windows (PowerShell)

```powershell
cd deep-group-recommender-ml100k
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
# Tkinter ships with the python.org installer (keep "tcl/tk and IDLE" checked).
```

GPU is used automatically when available (`device: auto` → CUDA → MPS → CPU);
force it with `--device cpu` / `--device cuda`.

---

## 3. Download the data

```bash
python scripts/download_data.py                 # -> data/raw/ml-100k/u.data
python scripts/download_data.py --force         # re-download
python scripts/download_data.py --no-verify     # skip MD5 (not recommended)
```

The downloader uses HTTPS, verifies the archive MD5
(`0e33842e24a9c977be4e0107933c0723`) and refuses zip members with absolute
paths, `..` components or symlinks. The dataset is **never committed**
(see `.gitignore` and `data/README.md`).

No network? Every entry point accepts `--synthetic`, which builds a
MovieLens-shaped low-rank rating matrix in memory.

---

## 4. Train

```bash
# Full paper setup (both backbones + both group models)
python train.py --stage all --model both

# Stages separately
python train.py --stage individual --model gmf
python train.py --stage individual --model ncf
python train.py --stage group      --model both

# Other target aggregations
python train.py --stage group --model both --target min
python train.py --stage group --model both --target median

# Fast demo (seconds, undertrained on purpose)
python train.py --config configs/quick.yaml --stage all --model both
python train.py --stage all --model both --quick
python train.py --stage all --model both --quick --synthetic

# Ad-hoc config overrides
python train.py --stage all --model gmf --set group.sizes=[2,3,4,5] --set train_group.epochs=50

# One aggregation MLP per group size (what the paper actually does, see §8 item 7)
python train.py --stage group --model both --set group.sizes=[3] --tag g3
python train.py --stage group --model both --set group.sizes=[4] --tag g4
```

A tagged group run reuses the shared, untagged backbone (`checkpoints/gmf.pt`,
`ncf.pt`) automatically, so backbones are trained once.

Artefacts:

* `checkpoints/gmf.pt`, `checkpoints/ncf.pt` — individual backbones
* `checkpoints/ggmf_<target>.pt`, `checkpoints/gncf_<target>.pt` — proposed models
* `outputs/train_report.json`, `outputs/plots/train_*.png`

Training details (from the paper, encoded in `configs/default.yaml`):

* loss **MAE** on the rating scale, optimiser **Adam**, **lr = 0.001**, **batch size 64**;
* **early stopping** on validation MAE (patience 5, best weights restored);
* group stage: the backbone is **frozen** (`requires_grad=False`, kept in `eval()`
  mode); only the aggregation MLP is optimised — `train.py` logs the trainable vs
  frozen parameter counts so this is visible.

### Group generation

For each group: pick an item, then sample `|G|` distinct users **who all rated
that item**. The group record stores `members`, `item`, `individual_ratings` and
the aggregated `target`. Sizes are configurable (`group.sizes`, any subset of
**2..10**; default `[3, 4, 5]`, quick mode `[3]`). With `group.split_aware: true`
(default) train/val/test groups are drawn from the corresponding *individual*
split, so no rating behind a test group was used to fit the backbone.
Targets: `min`, `max`, `mean` (default), `median`, `mode`.

---

## 5. Evaluate and compare metrics

```bash
python evaluate.py                        # all 6 models on the test group split
python compare_metrics.py                 # identical (alias)
python evaluate.py --models ggmf gncf ipa_ncf --split val
python evaluate.py --config configs/quick.yaml
python evaluate.py --target min --skip-missing
```

Outputs: `outputs/metrics.csv`, `outputs/metrics.json` (incl. per-group-size
breakdown and checkpoint provenance) and `outputs/plots/`:
`metric_<name>.png` (bar per model), `model_vs_metric.png` (grouped bars),
`metric_by_group_size.png` (error vs `|G|`).

When a model was trained per group size, evaluate each size with the matching
`--tag` and `--set group.sizes=[G]` (baselines automatically fall back to the
shared untagged backbone) — see §8 item 7 for a ready-made loop.

### Metric definitions

Two references are reported **separately** because they answer different questions.

**A. Paper-style group error — reference: every member rating.**

As in the paper (Sec. 4, p. 10–11), the error is averaged **over groups** of the
*per-group mean* member error, so every group contributes equally regardless of
`|G|`:

\[
\mathrm{MSE}_{\text{paper}}=\frac{1}{N_G}\sum_{g=1}^{N_G}\frac{1}{|G_g|}\sum_{u\in G_g}\bigl(\hat r_{G_g,i_g}-r_{u,i_g}\bigr)^2
\]

* `group_mse_paper` — the formula above (the metric the paper reports);
* `group_rmse_paper` — its square root;
* `member_mae` — same group-averaged mean with `|·|` instead of `(·)²`.

This is **not** the same as a mean over all `(group, member)` pairs when group
sizes are mixed (a pair-weighted mean would over-weight large groups); for a
single fixed `|G|` the two definitions coincide.

These metrics do not depend on the target aggregation, so runs with different
targets are comparable.

**B. Target-referenced error — reference: the aggregated group target.**

* `mse`, `rmse`, `mae` between the group prediction and the aggregation used for
  training. Useful for the "comparison between measures", but they *do* depend on
  the chosen aggregation function.

**C. Fairness / worst member.**

* `worst_member_mae` — mean over groups of `max_u |pred − r_u|` (most
  dissatisfied member; lower = fairer);
* `member_error_spread` — mean over groups of `max_u|e_u| − min_u|e_u|`;
* `member_error_std` — mean over groups of the standard deviation of `|e_u|`.

---

## 6. GUI (Tkinter, standard library only)

```bash
python predict_gui.py
```

* paste **1-based MovieLens user ids** (`1, 2, 3`);
* choose a single **item id** or ask for the group's **Top-N** items;
* pick a checkpoint from `checkpoints/` (dropdown) or browse to any `.pt`. The
  metadata inside the file rebuilds the right architecture, so `ggmf`, `gncf`,
  `gmf` and `ncf` checkpoints all load. For an individual `gmf`/`ncf`
  checkpoint you also pick the baseline aggregation (`ipa` or `mo_avg`);
* the output shows the group prediction, each member's individual prediction and
  the min/max/mean/median/mode of those individual predictions. Movie titles are
  shown when `data/raw/.../u.item` is present.

Headless / CI usage (no display needed):

```bash
python predict_gui.py --headless --users 1,2,3 --item 50
python predict_gui.py --headless --users "1 2 3" --top-n 10 --checkpoint checkpoints/gncf_mean.pt
python predict_gui.py --headless --users 1,2 --item 3 --aggregation mo_avg --checkpoint checkpoints/gmf.pt
python predict_gui.py --list-checkpoints
```

---

## 7. ID mapping and split protocol

External user/movie ids are mapped explicitly to contiguous **0-based** tensor
indices. MovieLens ids happen to be consecutive (`1..943`, `1..1682`), but the
same data layer also supports filtered/application datasets whose ids have gaps.

* `src/data/dataset.py` builds `user_id_to_index` and `item_id_to_index` from
  the source data;
* group records, `members` arrays and multi-hot vectors are **all 0-based**
  (padding uses `-1`);
* the GUI/CLI accept and print **1-based** ids and convert internally;
* `n_users = 943` in the config is exactly the multi-hot input dimension of the
  aggregation MLP.
* `save_processed(...)` writes `id_mappings.json` beside the processed splits,
  allowing serving code to reuse the training mapping.

`data.split_strategy` selects the rating protocol:

* `random` (default) preserves the seeded protocol used by the original
  GGMF/GNCF reproduction;
* `temporal` orders interactions by timestamp and reserves the newest ones for
  validation/test using one global boundary;
* `user_temporal` reserves each user's newest interactions and is the primary
  CineMatch ranking protocol. For example:

```bash
python train.py --stage all --model both --set data.split_strategy=user_temporal
```

---

## 8. Reproducibility

* one `seed` (default 42) drives the split, group sampling, weight init and
  shuffling (`src/utils/seed.py`); group splits use derived seeds
  (`seed + 1000·k`) so regenerating them in `evaluate.py` reproduces exactly the
  sets used in training;
* checkpoints store architecture, data metadata, hyper-parameters, metrics,
  creation time and versions — enough to rebuild a model without any config file;
* device auto-detection; everything runs on CPU.

### Known limitations vs. the paper

1. **Only MovieLens 100K.** The paper also uses three other datasets; the loader
   here is ML-100K specific (`u.data`).
2. **Split protocol.** The paper's exact rating split, number of generated groups
   and group-size distribution are not restated here; we use a seeded random
   **80/10/10** train/val/test split of the ratings (`data.val_ratio: 0.10`,
   `data.test_ratio: 0.10`, the remainder is training) and configurable group
   counts (`20000/2500/2500` by default). Absolute error values therefore need not
   match the published tables — relative comparisons between the six models under
   an identical protocol are what this repository reproduces.
3. **Initialisation deviations (documented, configurable).** Embeddings use
   `std = 0.1` and the regression head bias starts at the rating mid-point
   (`model.init_std`, `model.init_output_bias`). With `std = 0.01` the bilinear
   GMF head starts at ≈0 and MAE regression converges extremely slowly.
4. **Aggregation MLP output layer is linear** (`group.agg_final_activation:
   false`). Applying ReLU to the final layer as well would force non-negative
   latent factors and measurably hurt GGMF; hidden layers use ReLU as described.
5. **Baseline semantics.** IPA and MO-AVG are inference-only wrappers over the
   *same* frozen backbone (no separate group training), which the paper's
   description implies but does not spell out.
6. **Quick mode is a demo, not a result.** `configs/quick.yaml` / `--quick`
   subsample the ratings and run 2 epochs; in that regime GGMF/GNCF are
   undertrained and can look no better than IPA/MO-AVG. Use
   `configs/default.yaml` for meaningful comparisons.
7. **One aggregation MLP for several group sizes.** The paper trains a *separate*
   aggregation network per group size. The default config here mixes sizes
   `[3, 4, 5]` in a single model (one multi-hot input, one MLP), which is
   convenient but not what the paper measures, and the per-size numbers in
   `outputs/metrics.json` come from that shared model. To match the paper, train
   and evaluate one model per size, tagging the checkpoints:

   ```bash
   for G in 3 4 5; do
     python train.py --stage group --model both --set group.sizes=[$G] --tag g$G
     python evaluate.py --set group.sizes=[$G] --tag g$G \
       --csv outputs/metrics_g$G.csv --json outputs/metrics_g$G.json \
       --plots-dir outputs/plots_g$G
   done
   ```

   ```powershell
   foreach ($G in 3,4,5) {
     python train.py --stage group --model both --set "group.sizes=[$G]" --tag "g$G"
     python evaluate.py --set "group.sizes=[$G]" --tag "g$G" `
       --csv "outputs/metrics_g$G.csv" --json "outputs/metrics_g$G.json" `
       --plots-dir "outputs/plots_g$G"
   }
   ```

   The individual backbones (`checkpoints/gmf.pt`, `ncf.pt`) are shared and do
   not need retraining. No multi-checkpoint orchestration is built in — the loop
   above is the intended workflow.
8. **Item cold start.** Group generation only picks items with at least `|G|`
   raters in the split, so very sparse items never appear in group evaluation.

---

## 9. Tests

```bash
python -m pytest                 # everything (~15 s on CPU, synthetic data)
python -m pytest -m "not slow"   # unit tests only
python -m pytest -m slow         # end-to-end CLI smoke test (subprocess)
```

Coverage:

* `tests/test_aggregation.py` — min/max/mean/median/mode: known values, tie
  breaking, permutation invariance, bounds, error handling;
* `tests/test_groups.py` — every member really rated the item, size ranges 2..10,
  target consistency for all five aggregations, padding/mask, determinism,
  split-aware generation, JSON round-trip;
* `tests/test_models.py` — forward shapes for GMF/NCF/GGMF/GNCF/IPA/MO-AVG,
  latent-space contract, **backbone stays frozen** during group training,
  permutation invariance, checkpoint round-trip for all four model types;
* `tests/test_metrics.py` — closed-form checks of the paper group MSE, target
  metrics, member/fairness metrics, padding handling, per-size breakdown;
* `tests/test_dataset.py` — project layout, config/paper hyper-parameters,
  1-based→0-based mapping, split disjointness and reproducibility, loaders,
  real-ML100K cardinalities (skipped when the data is absent);
* `tests/test_gui_helpers.py` — user-id parsing, GUI predictor mapping, Top-N
  ordering, baseline mode from an individual checkpoint (no window is opened);
* `tests/test_smoke_train.py` — individual → group training with a frozen
  backbone, all six models evaluated, plus a subprocess run of
  `train.py → evaluate.py → predict_gui.py --headless` on synthetic data.

---

## 10. Citation

```bibtex
@article{duenaslerin2023deepgroup,
  title  = {Deep Neural Aggregation for Recommending Items to Group of Users},
  author = {Due{\~n}as-Ler{\'i}n, Jorge and Lara-Cabrera, Ra{\'u}l and Ortega, Fernando and Bobadilla, Jes{\'u}s},
  journal = {arXiv preprint arXiv:2307.09447},
  year   = {2023},
  url    = {https://arxiv.org/abs/2307.09447}
}
```

MovieLens data: F. M. Harper & J. A. Konstan, *The MovieLens Datasets: History
and Context*, ACM TiiS (2015), <https://grouplens.org/datasets/movielens/100k/>.
