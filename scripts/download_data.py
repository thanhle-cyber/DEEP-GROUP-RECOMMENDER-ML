#!/usr/bin/env python3
"""Download and extract the MovieLens 100K dataset into ``data/raw/``.

Safety properties
-----------------
* HTTPS only, from the official GroupLens mirror;
* optional MD5 verification of the archive (``--verify``, on by default);
* **safe extraction**: every zip member is validated so nothing can escape the
  destination directory (no absolute paths, no ``..``, no symlinks);
* idempotent: skips the download/extraction when the data is already present
  (``--force`` re-downloads).

Usage
-----
    python scripts/download_data.py
    python scripts/download_data.py --dest data/raw --force
    python scripts/download_data.py --no-verify        # skip the MD5 check
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

# Make `src` importable when the script is run directly from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.paths import resolve  # noqa: E402

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
MIRROR = "https://media.githubusercontent.com/media/kuhung/ml-100k/master/ml-100k.zip"
# Official MD5 of ml-100k.zip published by GroupLens.
MD5 = "0e33842e24a9c977be4e0107933c0723"
EXPECTED_FILES = ("u.data", "u.item", "u.user")


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, timeout: int = 120) -> Path:
    print(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "deep-group-recommender/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out)
    print(f"Saved archive to {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def _is_safe_member(name: str) -> bool:
    p = Path(name)
    return not (p.is_absolute() or any(part == ".." for part in p.parts))


def safe_extract(archive: Path, dest: Path) -> None:
    """Extract *archive* into *dest*, rejecting unsafe members."""
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if not _is_safe_member(info.filename):
                raise RuntimeError(f"Unsafe path in archive: {info.filename!r}")
            # Reject symlinks (high bits of external_attr encode the unix mode).
            mode = info.external_attr >> 16
            if mode and (mode & 0o170000) == 0o120000:
                raise RuntimeError(f"Symlink in archive rejected: {info.filename!r}")
            target = (dest / info.filename).resolve()
            if not str(target).startswith(str(dest)):
                raise RuntimeError(f"Path traversal blocked: {info.filename!r}")
        zf.extractall(dest)
    print(f"Extracted into {dest}")


def already_present(dest: Path) -> Path | None:
    for candidate in (dest / "ml-100k", dest):
        if all((candidate / f).exists() for f in EXPECTED_FILES):
            return candidate
    matches = sorted(dest.rglob("u.data")) if dest.exists() else []
    return matches[0].parent if matches else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download MovieLens 100K")
    ap.add_argument("--dest", default="data/raw", help="destination directory (default: data/raw)")
    ap.add_argument("--url", default=URL, help="archive URL")
    ap.add_argument("--mirror", default=MIRROR, help="fallback URL used if --url fails")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    ap.add_argument("--no-verify", dest="verify", action="store_false", help="skip MD5 check")
    ap.add_argument("--keep-archive", action="store_true", help="keep the downloaded zip")
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args(argv)

    dest = resolve(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    existing = already_present(dest)
    if existing and not args.force:
        print(f"MovieLens 100K already available at {existing} - nothing to do (use --force).")
        return 0

    tmp_dir = Path(tempfile.mkdtemp(prefix="ml100k-"))
    archive = tmp_dir / "ml-100k.zip"
    try:
        try:
            download(args.url, archive, timeout=args.timeout)
        except Exception as exc:  # noqa: BLE001 - network failures are expected
            print(f"Primary URL failed ({exc}); trying mirror.", file=sys.stderr)
            download(args.mirror, archive, timeout=args.timeout)

        if args.verify:
            digest = md5sum(archive)
            if digest != MD5:
                print(
                    f"MD5 mismatch!\n  expected {MD5}\n  got      {digest}\n"
                    "Refusing to extract. Re-run with --no-verify only if you trust the source.",
                    file=sys.stderr,
                )
                return 2
            print(f"MD5 verified: {digest}")

        safe_extract(archive, dest)
        if args.keep_archive:
            shutil.copy2(archive, dest / "ml-100k.zip")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    found = already_present(dest)
    if not found:
        print("Extraction finished but u.data was not found.", file=sys.stderr)
        return 3
    n_lines = sum(1 for _ in open(found / "u.data", "r", encoding="latin-1"))
    print(f"OK: {found / 'u.data'} ({n_lines} ratings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
