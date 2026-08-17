#!/usr/bin/env python3
"""Alias for :mod:`evaluate` - "comparison between measures" entry point.

``python compare_metrics.py [same flags as evaluate.py]``

Kept as a separate file because the paper reproduction talks about *comparing
metrics across models*; the implementation lives in ``evaluate.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import build_parser, main  # noqa: E402,F401

if __name__ == "__main__":
    raise SystemExit(main())
