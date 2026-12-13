"""Rafiq pastoral API (M5).

The `vendor/` folder holds verbatim copies of the shared M1/M4 modules
(`arabic.py`, `emotions.py`). Putting it on sys.path keeps those files
unmodified while making them importable inside the Space container and tests.
"""
from __future__ import annotations

import sys
from pathlib import Path

__version__ = "0.5.0"

_VENDOR = Path(__file__).resolve().parent.parent / "vendor"
if _VENDOR.is_dir() and str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

