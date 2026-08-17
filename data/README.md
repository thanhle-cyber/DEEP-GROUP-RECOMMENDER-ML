# `data/` — runtime data directory (nothing here is committed)

```
data/
├── raw/         # ml-100k/ as extracted from the official archive (u.data, u.item, ...)
├── processed/   # train/val/test CSVs + summary.json written by save_processed()
└── README.md
```

## Getting MovieLens 100K

```bash
python scripts/download_data.py            # -> data/raw/ml-100k/u.data
python scripts/download_data.py --force    # re-download
python scripts/download_data.py --no-verify  # skip the MD5 check (not recommended)
```

The script downloads `https://files.grouplens.org/datasets/movielens/ml-100k.zip`
over HTTPS, verifies the archive MD5 (`0e33842e24a9c977be4e0107933c0723`) and
extracts it with path-traversal / symlink protection.

If your network blocks GroupLens, download `ml-100k.zip` manually from
<https://grouplens.org/datasets/movielens/100k/> and unzip it so that
`data/raw/ml-100k/u.data` exists — the loader also accepts `data/raw/u.data`
or any nested location containing `u.data`.

## Format of `u.data`

Tab-separated, no header, 100,000 rows:

| column | meaning | range |
|---|---|---|
| 1 | user id | 1..943 (**1-based**) |
| 2 | item id | 1..1682 (**1-based**) |
| 3 | rating | 1..5 (integer) |
| 4 | timestamp | unix seconds |

The loader converts both ids to **0-based tensor indices** (`index = id - 1`).

## No download? Use synthetic data

Every entry point accepts `--synthetic`, which generates a MovieLens-shaped
low-rank rating table in memory. Used by the unit tests and the smoke test:

```bash
python train.py --stage all --model both --synthetic --quick
```

## Licence

MovieLens data is provided by GroupLens Research under their own terms of use
(<https://files.grouplens.org/datasets/movielens/ml-100k-README.txt>). It is
**not** redistributed in this repository.
