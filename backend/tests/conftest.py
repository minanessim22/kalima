"""Test bootstrap: make the backend package and the vendored M1/M4 modules importable."""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
for path in (BACKEND / "vendor", BACKEND):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
