"""Robust project-root / path resolution.

Every module in this project resolves paths through :func:`project_root` so the
code works no matter the current working directory (``python train.py``,
``python -m pytest`` from a parent folder, PyInstaller-style launches, ...).
"""

from __future__ import annotations

from pathlib import Path

_MARKERS = ("configs/default.yaml", "requirements.txt")


def project_root() -> Path:
    """Return the absolute path of the project root directory.

    The root is the directory containing ``configs/default.yaml``. We walk up
    from this file (``<root>/src/utils/paths.py`` -> ``<root>``) and validate the
    marker; if that fails we walk up from the current working directory.
    """
    here = Path(__file__).resolve()
    candidates = list(here.parents)
    candidates.append(Path.cwd().resolve())
    candidates.extend(Path.cwd().resolve().parents)
    for cand in candidates:
        if any((cand / m).exists() for m in _MARKERS):
            return cand
    # Fallback: <root>/src/utils/paths.py -> parents[2]
    return here.parents[2]


def resolve(path: str | Path) -> Path:
    """Resolve *path* against the project root unless it is already absolute."""
    p = Path(path)
    return p if p.is_absolute() else (project_root() / p)


def ensure_dir(path: str | Path) -> Path:
    """Create the directory (and parents) for *path* and return it."""
    p = resolve(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_parent(path: str | Path) -> Path:
    """Create the parent directory of a file *path* and return the file path."""
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
